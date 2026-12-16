//! `chemprop train` for single molecules: one replicate's models, trained
//! as chemprop and Lightning train them (`chemprop/cli/train.py`,
//! `models/model.py`, `schedulers.py`, torch's Adam and
//! `clip_grad_norm_`, Lightning's checkpoint and early stopping
//! callbacks).
//!
//! Per optimizer step: forward in training mode, the loss, its gradient,
//! optional clipping of the global gradient norm, an Adam step with the
//! learning rate of the Noam-like schedule, which advances per step. Per
//! epoch: the batches of a shuffle that continues from epoch to epoch (and
//! from one ensemble member to the next: chemprop's members share one
//! sampler), then validation in evaluation mode with the targets still
//! scaled. The best epoch by the tracked value is kept; its model is
//! written and gives the test predictions.

const std = @import("std");
const Allocator = std.mem.Allocator;
const featurize = @import("featurize.zig");
const net = @import("net.zig");
const loss_mod = @import("loss.zig");
const metrics_mod = @import("metrics.zig");
const Metric = metrics_mod.Metric;
const rng = @import("rng.zig");
const writer = @import("writer.zig");
const model_mod = @import("model.zig");
const tensor = @import("tensor.zig");
const Team = @import("team.zig").Team;
const profile = @import("profile.zig");
const gpu = @import("gpu.zig");
const gpu_train = @import("gpu_train.zig");
const gpu_model = @import("gpu_model.zig");

pub const Tracking = union(enum) {
    val_loss,
    metric: Metric,

    pub fn name(self: Tracking, buf: []u8) []const u8 {
        return switch (self) {
            .val_loss => "val_loss",
            .metric => |m| std.fmt.bufPrint(buf, "val/{s}", .{m.name()}) catch "val/?",
        };
    }
};

pub const Settings = struct {
    arch: net.Arch,
    epochs: usize = 50,
    warmup_epochs: usize = 2,
    init_lr: f64 = 1e-4,
    max_lr: f64 = 1e-3,
    final_lr: f64 = 1e-4,
    batch_size: usize = 64,
    /// Epochs without improvement before stopping (chemprop: the number of
    /// epochs when not given, which never stops).
    patience: ?usize = null,
    min_delta: f64 = 0,
    grad_clip: ?f64 = null,
    ensemble_size: usize = 1,
    metrics: []const Metric,
    tracking: Tracking = .val_loss,
    pytorch_seed: u64,
    data_seed: u32 = 0,
    task_weights: []const f32,
    /// The target column names written into the model.
    output_columns: []const []const u8,
    /// For testing: move every initial weight one ulp up or down (signs
    /// from this seed), to measure how far rounding-level differences
    /// carry a run.
    perturb_init: ?u64 = null,
    /// Optional foundation model whose encoder (and matching learned readout)
    /// weights initialize the trained model while FFN and BN start fresh.
    foundation: ?*const model_mod.Model = null,
};

/// Every row of the input, featurized.
pub const Dataset = struct {
    graphs: []const featurize.MolGraph,
    /// `n x t` targets as read (NaN for missing).
    y: []const f32,
    /// Row weights.
    w: []const f32,
    t: usize,
};

pub const Sets = struct {
    train: []const u32,
    val: []const u32,
    @"test": []const u32,
};

pub const EpochRow = struct {
    epoch: usize,
    /// Optimizer steps taken so far minus one (Lightning's `step` column).
    step: usize,
    train_loss: f64,
    val_loss: ?f64,
    metrics: []f64,
    lr: f64,
};

pub const ModelResult = struct {
    /// The written model (`best.pt`).
    file: []u8,
    best_epoch: usize,
    epochs: []EpochRow,
    stopped_early: bool,
    /// Test predictions as `model.zig` computes them from `file`:
    /// `n_test x outputSize`.
    test_preds: []f32,
    /// `test/<metric>` per metric (task means), and per task.
    test_scores: []f64,
    test_task_scores: [][]f64,
    trace: ?*Trace = null,
};

pub const Env = struct {
    gpa: Allocator,
    arena: Allocator,
    team: *Team,
    log: *std.Io.Writer,
    quiet: bool = false,
    /// Record a `Trace` of every model (for the comparisons with chemprop).
    trace: bool = false,
    /// `--profile`: time per phase.
    prof: ?*profile.Profile = null,
    /// `--accelerator mps`: train, validate and predict on the GPU (the
    /// fast track; the CPU builds the batches and computes the metrics).
    gpu: ?*gpu.Context = null,
    /// `ZPROP_MEMLOG` in the environment: memory after every epoch (the
    /// checks of long runs).
    memlog: bool = false,
};

/// What the comparison with chemprop's instrumented run looks at: the
/// initial weights, the batch order of every epoch, and the learning rate,
/// loss and target count of every optimizer step.
pub const Trace = struct {
    init_file: []u8 = &.{},
    orders: std.ArrayList([]u32) = .empty,
    lr: std.ArrayList(f64) = .empty,
    loss: std.ArrayList(f64) = .empty,
    count: std.ArrayList(usize) = .empty,
};

/// chemprop's learning rate at optimizer step `s` (0-based):
/// `build_NoamLike_LRSched` through `LambdaLR` (base `init_lr`).
pub fn learningRate(s: usize, warmup: usize, cooldown: usize, init_lr: f64, max_lr: f64, final_lr: f64) f64 {
    const step: f64 = @floatFromInt(s);
    if (s < warmup) {
        const factor = (max_lr - init_lr) / @as(f64, @floatFromInt(warmup));
        return init_lr * (step * factor / init_lr + 1);
    } else if (s < warmup + cooldown) {
        const cf = std.math.pow(f64, final_lr / max_lr, 1 / @as(f64, @floatFromInt(cooldown)));
        return init_lr * ((max_lr * std.math.pow(f64, cf, @as(f64, @floatFromInt(s - warmup)))) / init_lr);
    }
    return init_lr * (final_lr / init_lr);
}

/// torch's single-tensor Adam (betas 0.9 and 0.999, eps 1e-8, no weight
/// decay), step `k` (1-based) on every parameter, in float32 with torch's
/// order of operations: `m = lerp(m, g, 1 - beta1)` (a fused
/// multiply-add), `v = v * beta2 + (1 - beta2) * g * g`,
/// `p += -lr / bc1 * m / (sqrt(v) / sqrt(bc2) + eps)`.
pub fn adamStep(params: []f32, grad: []const f32, m: []f32, v: []f32, k: u64, lr: f64) void {
    const c = AdamConsts.at(k, lr);
    c.apply(params, grad, m, v);
}

/// `adamStep` on the team, in fixed chunks (each element is independent).
pub fn adamStepTeam(team: *Team, params: []f32, grad: []const f32, m: []f32, v: []f32, k: u64, lr: f64) void {
    const Ctx = struct {
        c: AdamConsts,
        p: []f32,
        g: []const f32,
        m: []f32,
        v: []f32,
        fn body(x: @This(), lo: usize, hi: usize) void {
            x.c.apply(x.p[lo..hi], x.g[lo..hi], x.m[lo..hi], x.v[lo..hi]);
        }
    };
    team.ranges(params.len, 1 << 15, Ctx{ .c = AdamConsts.at(k, lr), .p = params, .g = grad, .m = m, .v = v }, Ctx.body);
}

const AdamConsts = struct {
    w1: f32,
    b2: f32,
    w2: f32,
    step_size: f32,
    bc2_sqrt: f32,

    fn at(k: u64, lr: f64) AdamConsts {
        const beta1: f64 = 0.9;
        const beta2: f64 = 0.999;
        const kf: f64 = @floatFromInt(k);
        const bc1 = 1 - std.math.pow(f64, beta1, kf);
        const bc2 = 1 - std.math.pow(f64, beta2, kf);
        return .{
            .w1 = @floatCast(1 - beta1),
            .b2 = @floatCast(beta2),
            .w2 = @floatCast(1 - beta2),
            .step_size = @floatCast(-(lr / bc1)),
            .bc2_sqrt = @floatCast(std.math.sqrt(bc2)),
        };
    }

    fn apply(c: AdamConsts, params: []f32, grad: []const f32, m: []f32, v: []f32) void {
        const eps: f32 = 1e-8;
        for (params, grad, m, v) |*p, g, *mm, *vv| {
            mm.* = @mulAdd(f32, c.w1, g - mm.*, mm.*);
            vv.* = vv.* * c.b2;
            vv.* = vv.* + c.w2 * g * g;
            const denom = @sqrt(vv.*) / c.bc2_sqrt + eps;
            p.* = p.* + c.step_size * mm.* / denom;
        }
    }
};

/// `clip_grad_norm_` (L2 over every gradient): scales the gradients by
/// `min(1, clip / (norm + 1e-6))`. Returns the norm.
pub fn clipGradients(grad: []f32, clip: f64) f64 {
    var s: f64 = 0;
    for (grad) |g| s += @as(f64, g) * g;
    const norm = @sqrt(s);
    const coef = @min(1.0, clip / (norm + 1e-6));
    const c: f32 = @floatCast(coef);
    for (grad) |*g| g.* *= c;
    return norm;
}

/// A batch: the stacked graphs, their index lists, targets and weights.
const Batcher = struct {
    bg: featurize.BatchGraph,
    index: net.GraphIndex = .{},
    y: std.ArrayList(f32) = .empty,
    w: std.ArrayList(f32) = .empty,

    fn init(d_v: usize, d_e: usize) Batcher {
        return .{ .bg = .init(d_v, d_e) };
    }

    fn deinit(self: *Batcher, gpa: Allocator) void {
        self.bg.deinit(gpa);
        self.index.deinit(gpa);
        self.y.deinit(gpa);
        self.w.deinit(gpa);
    }

    /// Rows `rows` of `data`, targets from `y` (`n x t`, indexed by the
    /// same row numbers).
    fn fill(self: *Batcher, gpa: Allocator, data: *const Dataset, rows: []const u32, y: []const f32) !net.Graph {
        self.bg.clear();
        self.y.clearRetainingCapacity();
        self.w.clearRetainingCapacity();
        for (rows) |r| {
            try self.bg.append(gpa, &data.graphs[r]);
            try self.y.appendSlice(gpa, y[r * data.t ..][0..data.t]);
            try self.w.append(gpa, data.w[r]);
        }
        try self.index.build(gpa, self.bg.n_mols, self.bg.batch.items, self.bg.src.items, self.bg.dst.items);
        return self.index.graph(self.bg.n_mols, self.bg.V.items, self.bg.E.items, self.bg.src.items, self.bg.dst.items, self.bg.rev.items);
    }
};

/// Target scaling of regression (scikit-learn's `StandardScaler` on the
/// training rows, in f64): mean and population standard deviation per
/// task; 1 for a (nearly) constant task.
pub const Scaler = struct {
    mean: []f64,
    scale: []f64,

    pub fn fit(gpa: Allocator, data: *const Dataset, rows: []const u32) !Scaler {
        const t = data.t;
        const mean = try gpa.alloc(f64, t);
        errdefer gpa.free(mean);
        const scale = try gpa.alloc(f64, t);
        for (0..t) |k| {
            var n: f64 = 0;
            var s: f64 = 0;
            for (rows) |r| {
                const v = data.y[r * t + k];
                if (std.math.isNan(v)) continue;
                n += 1;
                s += v;
            }
            const mu = s / n;
            // `_incremental_mean_and_var`: corrected two-pass variance.
            var sq: f64 = 0;
            var corr: f64 = 0;
            for (rows) |r| {
                const v = data.y[r * t + k];
                if (std.math.isNan(v)) continue;
                const d = @as(f64, v) - mu;
                sq += d * d;
                corr += d;
            }
            const variance = (sq - corr * corr / n) / n;
            mean[k] = mu;
            // `_is_constant_feature`.
            const eps = std.math.floatEps(f64);
            const bound = n * eps * variance + (n * mu * eps) * (n * mu * eps);
            scale[k] = if (variance <= bound) 1 else @sqrt(variance);
        }
        return .{ .mean = mean, .scale = scale };
    }

    /// `(y - mean) / scale` in f64, then f32 (missing stays NaN).
    pub fn apply(self: Scaler, y: []f32, t: usize) void {
        for (y, 0..) |*v, i| {
            if (std.math.isNan(v.*)) continue;
            const k = i % t;
            v.* = @floatCast((@as(f64, v.*) - self.mean[k]) / self.scale[k]);
        }
    }
};

/// Copies encoder and matching learned readout weights from `fm` into `params`.
/// FFN and batch-norm parameters remain freshly initialized.
pub fn copyFoundationWeights(a: net.Arch, l: net.Layout, params: []f32, fm: *const model_mod.Model) void {
    const copyVn = struct {
        fn f(p: []f32, vn: model_mod.VnBlock, nw: usize, w1: usize, b1: usize, w2: usize, b2: usize, te: usize) void {
            @memcpy(p[nw..][0..vn.norm.weight.len], vn.norm.weight);
            @memcpy(p[w1..][0..vn.mlp1.weight.len], vn.mlp1.weight);
            if (vn.mlp1.bias) |b| @memcpy(p[b1..][0..b.len], b);
            @memcpy(p[w2..][0..vn.mlp2.weight.len], vn.mlp2.weight);
            if (vn.mlp2.bias) |b| @memcpy(p[b2..][0..b.len], b);
            @memcpy(p[te..][0..vn.to_edge.weight.len], vn.to_edge.weight);
        }
    }.f;
    const copyLn = struct {
        fn f(p: []f32, ln: tensor.LayerNorm, w_off: usize, b_off: usize) void {
            @memcpy(p[w_off..][0..ln.weight.len], ln.weight);
            @memcpy(p[b_off..][0..ln.bias.len], ln.bias);
        }
    }.f;
    const copyLin = struct {
        fn f(p: []f32, lin: tensor.Linear, w_off: usize, b_off: ?usize) void {
            @memcpy(p[w_off..][0..lin.weight.len], lin.weight);
            if (b_off) |bo| if (lin.bias) |b| @memcpy(p[bo..][0..b.len], b);
        }
    }.f;

    @memcpy(params[l.w_i..][0..fm.W_i.weight.len], fm.W_i.weight);
    if (l.b_i) |o| if (fm.W_i.bias) |b| @memcpy(params[o..][0..b.len], b);
    if (!a.isModern()) {
        @memcpy(params[l.w_h..][0..fm.W_h.weight.len], fm.W_h.weight);
        if (l.b_h) |o| if (fm.W_h.bias) |b| @memcpy(params[o..][0..b.len], b);
    } else {
        for (fm.modern_hops, 0..) |mh, s| {
            @memcpy(params[l.hop_norm_w[s]..][0..mh.norm.weight.len], mh.norm.weight);
            @memcpy(params[l.hop_wh[s]..][0..mh.W_h.weight.len], mh.W_h.weight);
            if (mh.W_h.bias) |b| @memcpy(params[l.hop_bh[s]..][0..b.len], b);
            @memcpy(params[l.hop_w0[s]..][0..mh.W_0.weight.len], mh.W_0.weight);
            if (a.usesVn()) {
                copyVn(params, mh.vn.?, l.vn_norms_w[s], l.vn_mlps_w1[s], l.vn_mlps_b1[s], l.vn_mlps_w2[s], l.vn_mlps_b2[s], l.vn_to_edges[s]);
            }
        }
    }
    if (l.hop_logits) |o| if (fm.hop_logits) |hl| @memcpy(params[o..][0..hl.len], hl);
    if (a.mp_type == .vn_dmpnn) {
        if (l.vn_init) |o| if (fm.vn_init) |vi| @memcpy(params[o..][0..vi.len], vi);
        copyVn(params, fm.vn_shared.?, l.vn_norm_w.?, l.vn_mlp_w1.?, l.vn_mlp_b1.?, l.vn_mlp_w2.?, l.vn_mlp_b2.?, l.vn_to_edge.?);
    } else if (a.isModern() and a.usesVn()) {
        if (l.vn_init) |o| if (fm.vn_init) |vi| @memcpy(params[o..][0..vi.len], vi);
    }
    if (l.out_norm_w) |o| if (fm.out_norm) |on| @memcpy(params[o..][0..on.weight.len], on.weight);
    @memcpy(params[l.w_o..][0..fm.W_o.weight.len], fm.W_o.weight);
    if (fm.W_o.bias) |b| @memcpy(params[l.b_o..][0..b.len], b);
    if (l.prelu) |o| if (fm.tau == .prelu and fm.tau.prelu.len == 1) {
        params[o] = fm.tau.prelu[0];
    };
    if (a.aggregation.isLearned() and std.mem.eql(u8, @tagName(a.aggregation), @tagName(fm.agg))) {
        switch (fm.agg) {
            .mean_sum, .pna_sum => |proj| copyLin(params, proj, l.agg_proj_w.?, l.agg_proj_b),
            .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced => |pr| {
                const nm = pr.norms.?;
                copyLn(params, nm.ln_mean, l.agg_ln_mean_w.?, l.agg_ln_mean_b.?);
                copyLn(params, nm.ln_max, l.agg_ln_max_w.?, l.agg_ln_max_b.?);
                copyLn(params, nm.ln_std, l.agg_ln_std_w.?, l.agg_ln_std_b.?);
                if (nm.ln_sum) |ls| copyLn(params, ls, l.agg_ln_sum_w.?, l.agg_ln_sum_b.?);
                copyLin(params, pr.proj, l.agg_proj_w.?, l.agg_proj_b);
            },
            .gated_attn_sum => |ga| {
                copyLin(params, ga.gate_w1, l.agg_gate_w1.?, l.agg_gate_b1);
                copyLin(params, ga.gate_w2, l.agg_gate_w2.?, l.agg_gate_b2);
                copyLin(params, ga.val_proj, l.agg_val_w.?, l.agg_val_b);
                copyLin(params, ga.proj, l.agg_proj_w.?, l.agg_proj_b);
            },
            .gem_sum => |gm| {
                @memcpy(params[l.agg_p_logit.?..][0..gm.p_logit.len], gm.p_logit);
                copyLin(params, gm.proj, l.agg_proj_w.?, l.agg_proj_b);
            },
            .mean, .sum, .norm, .attentive => {},
        }
    }
}

/// Everything shared by the models of one replicate.
pub const Replicate = struct {
    env: Env,
    data: *const Dataset,
    sets: Sets,
    settings: *const Settings,
    index: usize,
    /// Targets as training and validation see them (scaled for
    /// regression), `n x t` by data row.
    y_scaled: []f32,
    scaler: ?Scaler,
    /// The shared train sampler (`SeededSampler`): numpy's default_rng
    /// over positions in the training set.
    sampler: rng.Pcg64,
    order: []u32,
    layout: net.Layout,

    pub fn init(env: Env, data: *const Dataset, sets: Sets, settings: *const Settings, index: usize) !Replicate {
        const gpa = env.arena;
        const y = try gpa.dupe(f32, data.y);
        var scaler: ?Scaler = null;
        if (settings.arch.task == .regression) {
            scaler = try Scaler.fit(gpa, data, sets.train);
            scaler.?.apply(y, data.t);
        }
        const order = try gpa.alloc(u32, sets.train.len);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        return .{
            .env = env,
            .data = data,
            .sets = sets,
            .settings = settings,
            .index = index,
            .y_scaled = y,
            .scaler = scaler,
            .sampler = rng.Pcg64.init(settings.data_seed),
            .order = order,
            .layout = try net.Layout.init(gpa, settings.arch),
        };
    }

    pub fn stepsPerEpoch(self: *const Replicate) usize {
        const n = self.sets.train.len;
        const b = self.settings.batch_size;
        // Batch norm: chemprop drops the last partial batch.
        return if (self.settings.arch.batch_norm) n / b else (n + b - 1) / b;
    }

    /// Trains ensemble member `j`.
    pub fn trainModel(self: *Replicate, j: usize) !ModelResult {
        const env = self.env;
        const gpa = env.gpa;
        const arena = env.arena;
        const s = self.settings;
        const a = s.arch;
        const l = self.layout;
        const seed = s.pytorch_seed +% j;
        const params = try gpa.alloc(f32, l.total);
        defer gpa.free(params);
        net.initParams(a, l, params, seed);
        if (s.foundation) |fm| copyFoundationWeights(a, l, params, fm);
        if (s.perturb_init) |ps| {
            var g = std.Random.DefaultPrng.init(ps +% j);
            const r = g.random();
            for (params) |*p| p.* = if (r.boolean()) std.math.nextAfter(f32, p.*, std.math.inf(f32)) else std.math.nextAfter(f32, p.*, -std.math.inf(f32));
        }
        const grad = try gpa.alloc(f32, l.total);
        defer gpa.free(grad);
        const m1 = try gpa.alloc(f32, l.total);
        defer gpa.free(m1);
        const m2 = try gpa.alloc(f32, l.total);
        defer gpa.free(m2);
        @memset(m1, 0);
        @memset(m2, 0);
        const best = try gpa.alloc(f32, l.total);
        defer gpa.free(best);
        @memcpy(best, params);
        const bn_mean = try gpa.alloc(f32, a.d_h);
        defer gpa.free(bn_mean);
        const bn_var = try gpa.alloc(f32, a.d_h);
        defer gpa.free(bn_var);
        @memset(bn_mean, 0);
        @memset(bn_var, 1);
        var bn: net.BnState(f32) = .{ .mean = bn_mean, .variance = bn_var };
        const best_bn_mean = try gpa.dupe(f32, bn_mean);
        defer gpa.free(best_bn_mean);
        const best_bn_var = try gpa.dupe(f32, bn_var);
        defer gpa.free(best_bn_var);
        var best_bn_batches: i64 = 0;

        var cache = try net.Cache(f32).init(gpa, a, env.team.count());
        defer cache.deinit();
        var batcher = Batcher.init(a.d_v, a.d_e);
        defer batcher.deinit(gpa);
        const the_net: net.Net(f32) = .{ .arch = a, .layout = l, .team = env.team, .prof = env.prof };
        // Validation is timed as a whole.
        const eval_net: net.Net(f32) = .{ .arch = a, .layout = l, .team = env.team };
        const kind = loss_mod.Kind.forTask(a.task);
        const d_out_buf = try gpa.alloc(f32, s.batch_size * a.nOut());
        defer gpa.free(d_out_buf);
        const dropout = rng.Dropout.init(seed ^ (@as(u64, self.index) << 48));

        const spe = self.stepsPerEpoch();
        const warmup = s.warmup_epochs * spe;
        const cooldown = (s.epochs - s.warmup_epochs) * spe;
        const patience = s.patience orelse s.epochs;
        const has_val = self.sets.val.len > 0;
        // The monitored value: val_loss or a val metric; train_loss
        // without a validation set.
        const higher = switch (s.tracking) {
            .val_loss => false,
            .metric => |m| has_val and m.higherIsBetter(),
        };
        var best_score: ?f32 = null;
        var es_best: f32 = if (higher) -std.math.inf(f32) else std.math.inf(f32);
        var wait: usize = 0;
        var best_epoch: usize = 0;
        var stopped_early = false;
        var rows: std.ArrayList(EpochRow) = .empty;
        var step: usize = 0;
        var warned_empty = false;
        const batch_rows = try gpa.alloc(u32, s.batch_size);
        defer gpa.free(batch_rows);

        // GPU: every buffer sized for the largest batch of the training and
        // validation molecules; the parameters live on the GPU and come
        // back to `params` after every epoch.
        var gt: ?gpu_train.Trainer = null;
        defer if (gt) |*t| t.deinit();
        const gpu_counts = try gpa.alloc(usize, if (env.gpu != null) spe else 0);
        defer gpa.free(gpu_counts);
        const gpu_lrs = try gpa.alloc(f64, if (env.gpu != null) spe else 0);
        defer gpa.free(gpu_lrs);
        if (env.gpu) |ctx| {
            const bounds = try self.gpuBounds();
            gt = try gpu_train.Trainer.init(ctx, gpa, a, l, bounds, spe, s.task_weights);
            try gt.?.setParams(params, bn_mean, bn_var);
            try gt.?.reserveEval(self.sets.val.len);
        }

        const memlog = env.memlog;
        var trace: ?*Trace = null;
        if (env.trace) {
            trace = try arena.create(Trace);
            trace.?.* = .{ .init_file = try self.writeModel(params, bn_mean, bn_var, 0) };
        }
        var epoch: usize = 0;
        while (epoch < s.epochs) : (epoch += 1) {
            rng.shuffle(&self.sampler, u32, self.order);
            if (trace) |tr| try tr.orders.append(arena, try arena.dupe(u32, self.order));
            var epoch_loss: loss_mod.Sum = .{};
            var lr: f64 = s.init_lr;
            for (0..spe) |b| {
                const lo = b * s.batch_size;
                const hi = @min(lo + s.batch_size, self.order.len);
                const br = batch_rows[0 .. hi - lo];
                for (br, self.order[lo..hi]) |*r, pos| r.* = self.sets.train[pos];
                if (gt) |*t| {
                    // The step on the GPU; this thread goes on to build the
                    // next batch while it runs.
                    const ctx = t.ctx;
                    const set = step % 2;
                    try ctx.waitSeq(t.inputs[set].last_use);
                    const t_batch = profile.start(env.prof);
                    const g = try batcher.fill(gpa, self.data, br, self.y_scaled);
                    var count: usize = 0;
                    for (batcher.y.items) |v| count += @intFromBool(!std.math.isNan(v));
                    profile.stop(env.prof, .batch, t_batch);
                    const t_copy = profile.start(env.prof);
                    try t.upload(set, g, batcher.y.items, batcher.w.items);
                    profile.stop(env.prof, .gpu_copy, t_copy);
                    if (count == 0 and !warned_empty) {
                        warned_empty = true;
                        env.log.print("zprop: a training batch has no target values; its gradient is taken as 0 (chemprop's loss would be NaN)\n", .{}) catch {};
                    }
                    lr = learningRate(step, warmup, cooldown, s.init_lr, s.max_lr, s.final_lr);
                    const t_enc = profile.start(env.prof);
                    try ctx.begin();
                    try t.forward(set, .train, if (a.dropout > 0) dropout.at(step, 0) else null);
                    t.loss(set, count, b);
                    try t.backward(set);
                    step += 1;
                    t.optimizer(step, lr, s.grad_clip);
                    try ctx.commit();
                    profile.stop(env.prof, .gpu_encode, t_enc);
                    t.inputs[set].last_use = ctx.lastSeq();
                    gpu_counts[b] = count;
                    gpu_lrs[b] = lr;
                    if (a.batch_norm) bn.batches += 1;
                    continue;
                }
                const t_batch = profile.start(env.prof);
                const g = try batcher.fill(gpa, self.data, br, self.y_scaled);
                profile.stop(env.prof, .batch, t_batch);
                const opt: net.Net(f32).Options = .{ .mode = .train, .dropout = if (a.dropout > 0) dropout.at(step, 0) else null };
                const out = try the_net.forward(params, &bn, g, &cache, opt);
                const d_out = d_out_buf[0 .. g.n_mols * a.nOut()];
                const t_loss = profile.start(env.prof);
                const ls = loss_mod.compute(f32, kind, out, batcher.y.items, batcher.w.items, s.task_weights, a.n_classes, d_out);
                profile.stop(env.prof, .loss, t_loss);
                if (ls.count == 0 and !warned_empty) {
                    warned_empty = true;
                    env.log.print("zprop: a training batch has no target values; its gradient is taken as 0 (chemprop's loss would be NaN)\n", .{}) catch {};
                }
                epoch_loss.add(ls);
                try the_net.backward(params, grad, g, &cache, d_out, opt);
                const t_opt = profile.start(env.prof);
                if (s.grad_clip) |c| _ = clipGradients(grad, c);
                lr = learningRate(step, warmup, cooldown, s.init_lr, s.max_lr, s.final_lr);
                step += 1;
                adamStepTeam(env.team, params, grad, m1, m2, step, lr);
                profile.stop(env.prof, .optimizer, t_opt);
                if (trace) |tr| {
                    try tr.lr.append(arena, lr);
                    try tr.loss.append(arena, ls.value());
                    try tr.count.append(arena, ls.count);
                }
            }
            if (gt) |*t| {
                // The step losses (GPU sums), once the epoch's steps have completed.
                const slots = try t.lossSlots(spe);
                for (slots, gpu_counts, gpu_lrs) |total, count, step_lr| {
                    const ls: loss_mod.Sum = .{ .total = total, .count = count };
                    epoch_loss.add(ls);
                    if (trace) |tr| {
                        try tr.lr.append(arena, step_lr);
                        try tr.loss.append(arena, ls.value());
                        try tr.count.append(arena, ls.count);
                    }
                }
            }
            const train_loss = epoch_loss.value();
            var row: EpochRow = .{
                .epoch = epoch,
                .step = step -| 1,
                .train_loss = train_loss,
                .val_loss = null,
                .metrics = try arena.alloc(f64, s.metrics.len),
                .lr = lr,
            };
            var monitored: f64 = train_loss;
            if (has_val) {
                const t_val = profile.start(env.prof);
                defer profile.stop(env.prof, .validation, t_val);
                const ev = if (gt) |*t|
                    try self.evaluateGpu(t, &batcher, self.sets.val, self.y_scaled, kind)
                else
                    try self.evaluate(&eval_net, params, &bn, &cache, &batcher, self.sets.val, self.y_scaled, kind);
                row.val_loss = ev.loss;
                for (s.metrics, row.metrics) |mt, *v| v.* = try metrics_mod.pooled(gpa, mt, ev.data(self.data.t, a));
                gpa.free(ev.preds);
                gpa.free(ev.targets);
                monitored = switch (s.tracking) {
                    .val_loss => ev.loss,
                    .metric => |mt| row.metrics[std.mem.indexOfScalar(Metric, s.metrics, mt).?],
                };
            } else @memset(row.metrics, std.math.nan(f64));
            try rows.append(arena, row);
            // Lightning compares float32 values; NaN counts as the worst.
            var cur: f32 = @floatCast(monitored);
            if (std.math.isNan(cur)) cur = if (higher) -std.math.inf(f32) else std.math.inf(f32);
            const better = if (best_score) |bs| (if (higher) cur > bs else cur < bs) else true;
            if (better) {
                best_score = cur;
                best_epoch = epoch;
                if (gt) |*t| {
                    try t.readParams(best, best_bn_mean, best_bn_var);
                } else {
                    @memcpy(best, params);
                    @memcpy(best_bn_mean, bn_mean);
                    @memcpy(best_bn_var, bn_var);
                }
                best_bn_batches = bn.batches;
            }
            if (!env.quiet) try self.logEpoch(j, row);
            if (memlog) {
                const gpu_bytes: usize = if (env.gpu) |ctx| ctx.dev.allocatedBytes() else 0;
                env.log.print("zprop: memory after epoch {d}: GPU allocated {d:.1} MB, process resident {d:.1} MB\n", .{ epoch, @as(f64, @floatFromInt(gpu_bytes)) / 1048576, @as(f64, @floatFromInt(gpu.residentBytes())) / 1048576 }) catch {};
            }
            // Early stopping (a non-finite value stops at once).
            const raw: f32 = @floatCast(monitored);
            if (!std.math.isFinite(raw)) {
                stopped_early = true;
                if (!env.quiet) try env.log.print("zprop: stopping: the monitored value is {d}\n", .{raw});
                break;
            }
            const md: f32 = @floatCast(s.min_delta);
            const improved = if (higher) raw - md > es_best else raw + md < es_best;
            if (improved) {
                es_best = raw;
                wait = 0;
            } else {
                wait += 1;
                if (wait >= patience) {
                    stopped_early = true;
                    if (!env.quiet) try env.log.print("zprop: early stopping after epoch {d}\n", .{epoch});
                    break;
                }
            }
        }

        // The training buffers are not needed any more (the test
        // predictions below run on buffers of their own).
        if (gt) |*t| {
            t.deinit();
            gt = null;
        }
        // The best model, written and read back: test predictions come
        // from the file as `zprop predict` computes them.
        const file = try self.writeModel(best, best_bn_mean, best_bn_var, best_bn_batches);
        var result: ModelResult = .{
            .file = file,
            .best_epoch = best_epoch,
            .epochs = rows.items,
            .stopped_early = stopped_early,
            .test_preds = &.{},
            .test_scores = try arena.alloc(f64, s.metrics.len),
            .test_task_scores = try arena.alloc([]f64, s.metrics.len),
            .trace = trace,
        };
        if (self.sets.@"test".len > 0) {
            const t_test = profile.start(env.prof);
            defer profile.stop(env.prof, .test_predictions, t_test);
            try self.testModel(&result);
        }
        return result;
    }

    const Eval = struct {
        loss: f64,
        /// `forward()` outputs as chemprop's metrics see them in
        /// validation: n x t (n x t x k for multiclass), probabilities for
        /// the classifiers, scaled values for regression.
        preds: []f64,
        targets: []f32,
        n: usize,

        fn data(self: Eval, t: usize, a: net.Arch) metrics_mod.Data {
            return .{ .preds = self.preds, .targets = self.targets, .n = self.n, .t = t, .k = if (a.task == .multiclass) a.n_classes else 1 };
        }
    };

    fn evaluate(self: *Replicate, the_net: *const net.Net(f32), params: []const f32, bn: *net.BnState(f32), cache: *net.Cache(f32), batcher: *Batcher, rows: []const u32, y: []const f32, kind: loss_mod.Kind) !Eval {
        const gpa = self.env.gpa;
        const a = self.settings.arch;
        const t = self.data.t;
        const width = a.nOut();
        const preds = try gpa.alloc(f64, rows.len * width);
        errdefer gpa.free(preds);
        const targets = try gpa.alloc(f32, rows.len * t);
        errdefer gpa.free(targets);
        var sum: loss_mod.Sum = .{};
        const bs = self.settings.batch_size;
        var lo: usize = 0;
        while (lo < rows.len) : (lo += bs) {
            const hi = @min(lo + bs, rows.len);
            const g = try batcher.fill(gpa, self.data, rows[lo..hi], y);
            const out = try the_net.forward(params, bn, g, cache, .{ .mode = .eval });
            sum.add(loss_mod.compute(f32, kind, out, batcher.y.items, batcher.w.items, self.settings.task_weights, a.n_classes, null));
            @memcpy(targets[lo * t .. hi * t], batcher.y.items);
            transformPreds(a, out, preds[lo * width .. hi * width]);
        }
        return .{ .loss = sum.value(), .preds = preds, .targets = targets, .n = rows.len };
    }

    /// `forward()` outputs as the validation metrics see them.
    fn transformPreds(a: net.Arch, out: []const f32, dst: []f64) void {
        switch (a.task) {
            .regression => for (dst, out) |*d, o| {
                d.* = o;
            },
            .classification => for (dst, out) |*d, o| {
                d.* = loss_mod.sigmoid(f32, o);
            },
            .multiclass => {
                const k = a.n_classes;
                var i: usize = 0;
                while (i < out.len) : (i += k) {
                    var buf: [64]f32 = undefined;
                    @memcpy(buf[0..k], out[i..][0..k]);
                    @import("tensor.zig").softmax(buf[0..k]);
                    for (dst[i..][0..k], buf[0..k]) |*d, v| d.* = v;
                }
            },
        }
    }

    /// The largest batch of the training and validation molecules.
    fn gpuBounds(self: *Replicate) !gpu_train.Bounds {
        const gpa = self.env.gpa;
        const n = self.sets.train.len + self.sets.val.len;
        const atoms = try gpa.alloc(usize, n);
        defer gpa.free(atoms);
        const edges = try gpa.alloc(usize, n);
        defer gpa.free(edges);
        for (self.sets.train, 0..) |r, i| {
            atoms[i] = self.data.graphs[r].n_atoms;
            edges[i] = self.data.graphs[r].n_edges;
        }
        for (self.sets.val, self.sets.train.len..) |r, i| {
            atoms[i] = self.data.graphs[r].n_atoms;
            edges[i] = self.data.graphs[r].n_edges;
        }
        return gpu_train.Bounds.of(gpa, atoms, edges, self.settings.batch_size);
    }

    /// `evaluate` on the GPU: the forward passes there, the losses and the
    /// transformed predictions here from the outputs.
    fn evaluateGpu(self: *Replicate, t: *gpu_train.Trainer, batcher: *Batcher, rows: []const u32, y: []const f32, kind: loss_mod.Kind) !Eval {
        const gpa = self.env.gpa;
        const a = self.settings.arch;
        const tt = self.data.t;
        const width = a.nOut();
        const bs = self.settings.batch_size;
        const ctx = t.ctx;
        var set: usize = 0;
        var lo: usize = 0;
        while (lo < rows.len) : (lo += bs) {
            const hi = @min(lo + bs, rows.len);
            try ctx.waitSeq(t.inputs[set].last_use);
            const g = try batcher.fill(gpa, self.data, rows[lo..hi], y);
            try t.upload(set, g, batcher.y.items, batcher.w.items);
            try ctx.begin();
            try t.forward(set, .eval, null);
            t.keepOutput(set, lo);
            try ctx.commit();
            t.inputs[set].last_use = ctx.lastSeq();
            set ^= 1;
        }
        try ctx.drain();
        const outs = try gpa.alloc(f32, rows.len * width);
        defer gpa.free(outs);
        try ctx.readBuf(f32, outs, t.eval_out.?, 0);
        const preds = try gpa.alloc(f64, rows.len * width);
        errdefer gpa.free(preds);
        const targets = try gpa.alloc(f32, rows.len * tt);
        errdefer gpa.free(targets);
        const wts = try gpa.alloc(f32, rows.len);
        defer gpa.free(wts);
        for (rows, 0..) |r, i| {
            @memcpy(targets[i * tt ..][0..tt], y[r * tt ..][0..tt]);
            wts[i] = self.data.w[r];
        }
        var sum: loss_mod.Sum = .{};
        lo = 0;
        while (lo < rows.len) : (lo += bs) {
            const hi = @min(lo + bs, rows.len);
            const out = outs[lo * width .. hi * width];
            sum.add(loss_mod.compute(f32, kind, out, targets[lo * tt .. hi * tt], wts[lo..hi], self.settings.task_weights, a.n_classes, null));
            transformPreds(a, out, preds[lo * width .. hi * width]);
        }
        return .{ .loss = sum.value(), .preds = preds, .targets = targets, .n = rows.len };
    }

    fn writeModel(self: *Replicate, params: []const f32, bn_mean: []const f32, bn_var: []const f32, bn_batches: i64) ![]u8 {
        const s = self.settings;
        const a = s.arch;
        const arena = self.env.arena;
        var out_mean: ?[]f32 = null;
        var out_scale: ?[]f32 = null;
        if (self.scaler) |sc| {
            out_mean = try arena.alloc(f32, self.data.t);
            out_scale = try arena.alloc(f32, self.data.t);
            for (out_mean.?, out_scale.?, sc.mean, sc.scale) |*m, *x, mu, sd| {
                m.* = @floatCast(mu);
                x.* = @floatCast(sd);
            }
        }
        return writer.write(arena, .{
            .arch = a,
            .layout = self.layout,
            .params = params,
            .bn_mean = if (a.batch_norm) bn_mean else null,
            .bn_var = if (a.batch_norm) bn_var else null,
            .bn_batches = bn_batches,
            .task_weights = s.task_weights,
            .out_mean = out_mean,
            .out_scale = out_scale,
            .output_columns = s.output_columns,
            .warmup_epochs = @intCast(s.warmup_epochs),
            .init_lr = s.init_lr,
            .max_lr = s.max_lr,
            .final_lr = s.final_lr,
        });
    }

    fn testModel(self: *Replicate, result: *ModelResult) !void {
        const env = self.env;
        const gpa = env.gpa;
        const arena = env.arena;
        const s = self.settings;
        var diag: model_mod.Diagnostic = .{};
        var m = model_mod.load(gpa, result.file, .{}, &diag) catch |err| {
            env.log.print("zprop: internal error: the written model does not load: {s} ({t})\n", .{ diag.message(), err }) catch {};
            return error.WrittenModelUnreadable;
        };
        defer m.deinit();
        const rows = self.sets.@"test";
        const width = m.outputSize();
        const preds = try arena.alloc(f32, rows.len * width);
        if (env.gpu) |ctx| {
            // As `zprop predict --accelerator mps` computes them.
            var gm = try gpu_model.Model.init(ctx, gpa, &m);
            defer gm.deinit();
            var runner = gpu_model.Runner.init(ctx, gpa, m.d_v, m.d_e);
            defer runner.deinit();
            const graphs = try gpa.alloc(?featurize.MolGraph, rows.len);
            defer gpa.free(graphs);
            for (graphs, rows) |*g, r| g.* = self.data.graphs[r];
            try runner.run(&gm, graphs, s.batch_size, null, width, preds);
        } else {
            var ws: model_mod.Workspace = .{};
            defer ws.deinit(gpa);
            var bg = featurize.BatchGraph.init(m.d_v, m.d_e);
            defer bg.deinit(gpa);
            var lo: usize = 0;
            while (lo < rows.len) : (lo += s.batch_size) {
                const hi = @min(lo + s.batch_size, rows.len);
                bg.clear();
                for (rows[lo..hi]) |r| try bg.append(gpa, &self.data.graphs[r]);
                try model_mod.predict(&m, gpa, &ws, &bg, preds[lo * width .. hi * width]);
            }
        }
        result.test_preds = preds;
        // Metrics on the raw targets, each task alone, then the mean.
        const t = self.data.t;
        const p64 = try gpa.alloc(f64, preds.len);
        defer gpa.free(p64);
        for (p64, preds) |*d, v| d.* = v;
        const targets = try gpa.alloc(f32, rows.len * t);
        defer gpa.free(targets);
        for (rows, 0..) |r, i| @memcpy(targets[i * t ..][0..t], self.data.y[r * t ..][0..t]);
        const data: metrics_mod.Data = .{ .preds = p64, .targets = targets, .n = rows.len, .t = t, .k = if (s.arch.task == .multiclass) s.arch.n_classes else 1 };
        for (s.metrics, result.test_scores, result.test_task_scores) |mt, *score, *per| {
            per.* = try arena.alloc(f64, t);
            var sum: f64 = 0;
            for (per.*, 0..) |*x, k| {
                x.* = try metrics_mod.task(gpa, mt, data, k);
                sum += x.*;
            }
            score.* = sum / @as(f64, @floatFromInt(t));
        }
    }

    fn logEpoch(self: *Replicate, j: usize, row: EpochRow) !void {
        const w = self.env.log;
        try w.print("zprop: ", .{});
        if (self.index > 0 or self.settings.ensemble_size > 1) try w.print("replicate {d} model {d} ", .{ self.index, j });
        try w.print("epoch {d}: train_loss {d:.6}", .{ row.epoch, row.train_loss });
        if (row.val_loss) |v| try w.print(" val_loss {d:.6}", .{v});
        for (self.settings.metrics, row.metrics) |m, v| {
            if (!std.math.isNan(v) or row.val_loss != null) try w.print(" val/{s} {d:.6}", .{ m.name(), v });
        }
        try w.print(" lr {e:.4}\n", .{row.lr});
        try w.flush();
    }
};

const testing = std.testing;

test "learning rate schedule" {
    // n_train 400, batch 64, 5 epochs: 7 steps per epoch, warmup 14,
    // cooldown 21 (chemprop's values from a traced run).
    const f = struct {
        fn lr(s: usize) f64 {
            return learningRate(s, 14, 21, 1e-4, 1e-3, 1e-4);
        }
    }.lr;
    try testing.expectApproxEqRel(@as(f64, 1e-4), f(0), 1e-12);
    try testing.expectApproxEqRel(@as(f64, 1.642857142857143e-4), f(1), 1e-12);
    try testing.expectApproxEqRel(@as(f64, 1e-3), f(14), 1e-12);
    try testing.expectApproxEqRel(@as(f64, 8.961505019466e-4), f(15), 1e-9);
    try testing.expectApproxEqRel(@as(f64, 1.115884e-4), f(34), 1e-6);
    try testing.expectApproxEqRel(@as(f64, 1e-4), f(35), 1e-12);
}

test "GPU validation (evaluateGpu, eval-mode batch norm) against the CPU's evaluate" {
    const gpa = testing.allocator;
    var diag: gpu.Diag = .{};
    const ctx = gpu.Context.init(gpa, &diag) catch |err| {
        if (gpu.isUnavailable(err)) return error.SkipZigTest;
        return err;
    };
    defer ctx.deinit();
    var threaded: std.Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const team = try Team.init(gpa, threaded.io(), 2);
    defer team.deinit();
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // Molecules with and without bonds; 23 rows, batches of 5 (a short
    // last batch).
    const smiles = [_][]const u8{ "CCO", "c1ccccc1O", "[Na+]", "C", "CC(=O)N[C@@H](C)C(=O)O", "C#N", "OB(O)c1ccc(F)cc1", "O", "CCCCCCCCCC", "c1ccc2ccccc2c1", "C1CC1", "[NH4+].[Cl-]", "CS(=O)(=O)N", "FC(F)(F)c1ccccc1", "N", "CCN(CC)CC", "O=C(O)c1ccccc1", "C=CC=C", "ClCCl", "c1ccncc1", "CC(C)(C)O", "S", "CC#CC" };
    var graphs: [smiles.len]featurize.MolGraph = undefined;
    for (&graphs, smiles) |*g, s| g.* = try featurize.fromSmiles(gpa, s, .v2, .{}, null);
    defer for (&graphs) |*g| g.deinit(gpa);
    var log_buf: [256]u8 = undefined;
    var log: std.Io.Writer = .fixed(&log_buf);
    var prng: std.Random.DefaultPrng = .init(4);
    const r = prng.random();
    const tasks = [_]net.Task{ .regression, .classification, .multiclass };
    for (tasks) |task| {
        const t: usize = 2;
        const n_classes: usize = if (task == .multiclass) 3 else 0;
        const y = try arena.alloc(f32, smiles.len * t);
        for (y, 0..) |*v, i| {
            v.* = switch (task) {
                .regression => @floatCast(r.floatNorm(f64)),
                .classification => if (r.boolean()) 1 else 0,
                .multiclass => @floatFromInt(r.uintLessThan(u32, 3)),
            };
            if (i % 7 == 3) v.* = std.math.nan(f32);
        }
        const w = try arena.alloc(f32, smiles.len);
        for (w) |*v| v.* = 0.5 + r.float(f32);
        const data: Dataset = .{ .graphs = &graphs, .y = y, .w = w, .t = t };
        const rows = try arena.alloc(u32, smiles.len);
        for (rows, 0..) |*x, i| x.* = @intCast(i);
        const metric = metrics_mod.Metric.default(task);
        const settings: Settings = .{
            .arch = .{ .d_v = 72, .d_e = 14, .d_h = 33, .depth = 3, .batch_norm = true, .ffn_hidden = &.{17}, .task = task, .n_tasks = t, .n_classes = n_classes },
            .batch_size = 5,
            .metrics = &.{metric},
            .pytorch_seed = 1,
            .task_weights = &.{ 1, 0.5 },
            .output_columns = &.{ "a", "b" },
        };
        var rep = try Replicate.init(.{ .gpa = gpa, .arena = arena, .team = team, .log = &log, .gpu = ctx }, &data, .{ .train = rows, .val = rows, .@"test" = &.{} }, &settings, 0);
        const a = settings.arch;
        const params = try arena.alloc(f32, rep.layout.total);
        net.initParams(a, rep.layout, params, 7);
        // Batch-norm statistics away from (0, 1), as after training, with
        // channels of small running variance as near-constant features give
        // (there batch norm's eps of 1e-5 matters: at a variance of 1e-6
        // dropping it changes the channel's scale by a factor of 3.3, at
        // 1e-3 by 0.5%).
        const mean = try arena.alloc(f32, a.d_h);
        const variance = try arena.alloc(f32, a.d_h);
        const small = [_]f32{ 1e-6, 1e-5, 1e-4, 1e-3, 0.9, 1.1, 10 };
        for (mean, variance, params[rep.layout.bn_w.?..][0..a.d_h], 0..) |*mm, *vv, *gm, j| {
            mm.* = r.float(f32) - 0.5;
            vv.* = small[j % small.len] * (0.9 + 0.2 * r.float(f32));
            gm.* = 0.5 + r.float(f32);
        }
        var bn: net.BnState(f32) = .{ .mean = mean, .variance = variance };
        var cache = try net.Cache(f32).init(gpa, a, team.count());
        defer cache.deinit();
        var batcher = Batcher.init(a.d_v, a.d_e);
        defer batcher.deinit(gpa);
        const the_net: net.Net(f32) = .{ .arch = a, .layout = rep.layout, .team = team };
        const kind = loss_mod.Kind.forTask(task);
        const ev_c = try rep.evaluate(&the_net, params, &bn, &cache, &batcher, rows, rep.y_scaled, kind);
        defer gpa.free(ev_c.preds);
        defer gpa.free(ev_c.targets);
        var tr = try gpu_train.Trainer.init(ctx, gpa, a, rep.layout, try rep.gpuBounds(), 1, settings.task_weights);
        defer tr.deinit();
        try tr.setParams(params, mean, variance);
        try tr.reserveEval(rows.len);
        const ev_g = try rep.evaluateGpu(&tr, &batcher, rows, rep.y_scaled, kind);
        defer gpa.free(ev_g.preds);
        defer gpa.free(ev_g.targets);
        // One forward pass in f32: the products and gathers are the CPU's
        // arithmetic, batch norm too; sigmoid, softmax and the losses'
        // exp/log are Metal's. A few ulps, so 1e-5 relative is ample and a
        // wrong pass is off by far more.
        try testing.expect(std.mem.eql(u8, std.mem.sliceAsBytes(ev_c.targets), std.mem.sliceAsBytes(ev_g.targets)));
        try testing.expect(@abs(ev_g.loss - ev_c.loss) <= 1e-5 * @abs(ev_c.loss));
        for (ev_c.preds, ev_g.preds) |c, g| try testing.expect(@abs(g - c) <= 1e-6 + 1e-5 * @abs(c));
        const m_c = try metrics_mod.pooled(gpa, metric, ev_c.data(t, a));
        const m_g = try metrics_mod.pooled(gpa, metric, ev_g.data(t, a));
        try testing.expect(@abs(m_g - m_c) <= 1e-5 * @max(1, @abs(m_c)));

        // The same weights and statistics written as a model file and read
        // back (`model.load` folds the running statistics, with eps, into a
        // scale and a shift): `model.predict` on the CPU and `gpu_model` on
        // the GPU against the training net's evaluation above (which applies
        // the statistics unfolded). The folding rounds differently from the
        // unfolded formula: a few ulps, so the same 1e-5 bound.
        const file = try rep.writeModel(params, mean, variance, 1);
        var mdiag: model_mod.Diagnostic = .{};
        var m = try model_mod.load(gpa, file, .{}, &mdiag);
        defer m.deinit();
        const width = m.outputSize();
        const want = try arena.alloc(f64, rows.len * width);
        for (want, ev_c.preds, 0..) |*w_, p, i| {
            // Regression: the model file unscales its outputs.
            w_.* = if (rep.scaler) |sc| p * sc.scale[i % t] + sc.mean[i % t] else p;
        }
        const cpu = try arena.alloc(f32, rows.len * width);
        {
            var ws: model_mod.Workspace = .{};
            defer ws.deinit(gpa);
            var bg = featurize.BatchGraph.init(m.d_v, m.d_e);
            defer bg.deinit(gpa);
            var lo: usize = 0;
            while (lo < rows.len) : (lo += 5) {
                const hi = @min(lo + 5, rows.len);
                bg.clear();
                for (rows[lo..hi]) |row| try bg.append(gpa, &graphs[row]);
                try model_mod.predict(&m, gpa, &ws, &bg, cpu[lo * width .. hi * width]);
            }
        }
        const opt_graphs = try arena.alloc(?featurize.MolGraph, rows.len);
        for (opt_graphs, rows) |*g, row| g.* = graphs[row];
        const on_gpu = try arena.alloc(f32, rows.len * width);
        {
            var gm = try gpu_model.Model.init(ctx, gpa, &m);
            defer gm.deinit();
            var runner = gpu_model.Runner.init(ctx, gpa, m.d_v, m.d_e);
            defer runner.deinit();
            try runner.run(&gm, opt_graphs, 5, null, width, on_gpu);
        }
        for (want, cpu, on_gpu) |w_, c, g| {
            try testing.expect(@abs(c - w_) <= 1e-6 + 1e-5 * @abs(w_));
            try testing.expect(@abs(g - w_) <= 1e-6 + 1e-5 * @abs(w_));
        }
    }
}
