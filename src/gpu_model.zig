//! Inference on the GPU: `model.zig`'s forward pass (`fingerprint`,
//! `runFfn`) as Metal kernels, for `predict`, `fingerprint` and the test
//! predictions of `train` with `--accelerator mps`. The predictor heads
//! (sigmoid, softmax, unscaling, ...) and the spectral activation run on
//! the CPU, on the FFN's output read back: they are a few operations per
//! molecule.
//!
//! Every matrix product runs without a split along k, so each value of a
//! molecule is computed from that molecule's rows alone, in a fixed order:
//! a molecule's prediction does not depend on the batch it is in or on the
//! batch size, and a run gives the same bits every time. The products,
//! gathers, aggregations and ReLU-type activations are the CPU's
//! arithmetic; exp, tanh and log (ELU, SELU, tanh, attentive aggregation)
//! are Metal's, so models using them differ from the CPU in the last bits.
//!
//! Batches are double-buffered: the CPU stacks and uploads batch k + 1
//! while the GPU runs batch k (see `gpu.zig` for the rules).

const std = @import("std");
const Allocator = std.mem.Allocator;
const gpu = @import("gpu.zig");
const gpu_train = @import("gpu_train.zig");
const model_mod = @import("model.zig");
const featurize = @import("featurize.zig");
const net = @import("net.zig");
const tensor = @import("tensor.zig");
const profile = @import("profile.zig");
const Buffer = gpu.Buffer;
const Mat = gpu.Mat;
const Enc = gpu_train.Enc;

const Act = struct {
    kind: gpu_train.ActKind,
    q: f32 = 0,
    /// One slope per column (PReLU with a vector of weights).
    cols: ?Buffer = null,
};

const VnGpu = struct {
    norm_w: Buffer,
    mlp1_w: Buffer,
    mlp1_b: ?Buffer,
    mlp2_w: Buffer,
    mlp2_b: ?Buffer,
    to_edge_w: Buffer,
    to_edge_b: ?Buffer,
};

const ModernHopGpu = struct {
    norm_w: Buffer,
    w_h: Buffer,
    b_h: ?Buffer,
    w_0: Buffer,
    b_0: ?Buffer,
    vn: ?VnGpu,
};

const LnGpu = struct {
    w: Buffer,
    b: Buffer,
};

/// A model's weights in GPU memory.
pub const Model = struct {
    m: *const model_mod.Model,
    w_i: Buffer,
    b_i: ?Buffer,
    w_h: ?Buffer = null,
    b_h: ?Buffer = null,
    w_o: Buffer,
    b_o: ?Buffer = null,
    hop_logits: ?Buffer = null,
    vn_init: ?Buffer = null,
    vn_shared: ?VnGpu = null,
    modern_hops: []ModernHopGpu = &.{},
    out_norm_w: ?Buffer = null,
    att_w: ?Buffer = null,
    att_b: ?Buffer = null,
    agg_ln_mean: ?LnGpu = null,
    agg_ln_max: ?LnGpu = null,
    agg_ln_std: ?LnGpu = null,
    agg_ln_sum: ?LnGpu = null,
    agg_proj_w: ?Buffer = null,
    agg_proj_b: ?Buffer = null,
    agg_gate_w1: ?Buffer = null,
    agg_gate_b1: ?Buffer = null,
    agg_gate_w2: ?Buffer = null,
    agg_gate_b2: ?Buffer = null,
    agg_val_w: ?Buffer = null,
    agg_val_b: ?Buffer = null,
    agg_p_logit: ?Buffer = null,
    bn_a: ?Buffer = null,
    bn_b: ?Buffer = null,
    ffn_w: []Buffer,
    ffn_b: []Buffer,
    tau: Act,
    ffn_act: Act,
    gpa: Allocator,

    pub fn init(ctx: *gpu.Context, gpa: Allocator, m: *const model_mod.Model) !Model {
        var list: std.ArrayList(Buffer) = .empty;
        defer list.deinit(gpa);
        errdefer for (list.items) |b| b.deinit();
        const up = struct {
            fn f(c: *gpu.Context, l: *std.ArrayList(Buffer), g: Allocator, data: []const f32) !Buffer {
                const b = try c.buffer(f32, @max(data.len, 1));
                l.append(g, b) catch {
                    b.deinit();
                    return error.OutOfMemory;
                };
                if (data.len > 0) try c.writeBuf(f32, b, 0, data);
                return b;
            }
            fn opt(c: *gpu.Context, l: *std.ArrayList(Buffer), g: Allocator, data: ?[]const f32) !?Buffer {
                return if (data) |d| try f(c, l, g, d) else null;
            }
            fn act(c: *gpu.Context, l: *std.ArrayList(Buffer), g: Allocator, a: tensor.Activation) !Act {
                return switch (a) {
                    .relu => .{ .kind = .relu },
                    .leaky_relu => |s| .{ .kind = .leaky, .q = s },
                    .prelu => |w| if (w.len == 1) .{ .kind = .leaky, .q = w[0] } else .{ .kind = .prelu_cols, .cols = try f(c, l, g, w) },
                    .tanh => .{ .kind = .tanh },
                    .elu => |al| .{ .kind = .elu, .q = al },
                    .selu => .{ .kind = .selu },
                    .silu => .{ .kind = .silu },
                    .gelu => .{ .kind = .gelu },
                };
            }
            fn uploadVn(c: *gpu.Context, l: *std.ArrayList(Buffer), g: Allocator, vn: model_mod.VnBlock) !VnGpu {
                return .{
                    .norm_w = try f(c, l, g, vn.norm.weight),
                    .mlp1_w = try f(c, l, g, vn.mlp1.weight),
                    .mlp1_b = try opt(c, l, g, vn.mlp1.bias),
                    .mlp2_w = try f(c, l, g, vn.mlp2.weight),
                    .mlp2_b = try opt(c, l, g, vn.mlp2.bias),
                    .to_edge_w = try f(c, l, g, vn.to_edge.weight),
                    .to_edge_b = try opt(c, l, g, vn.to_edge.bias),
                };
            }
            fn uploadLn(c: *gpu.Context, l: *std.ArrayList(Buffer), g: Allocator, ln: tensor.LayerNorm) !LnGpu {
                return .{
                    .w = try f(c, l, g, ln.weight),
                    .b = try f(c, l, g, ln.bias),
                };
            }
        };
        var self: Model = .{
            .m = m,
            .w_i = undefined,
            .b_i = null,
            .w_o = undefined,
            .ffn_w = &.{},
            .ffn_b = &.{},
            .tau = .{ .kind = .relu },
            .ffn_act = .{ .kind = .relu },
            .gpa = gpa,
        };
        self.w_i = try up.f(ctx, &list, gpa, m.W_i.weight);
        self.b_i = try up.opt(ctx, &list, gpa, m.W_i.bias);
        if (m.W_h.weight.len > 0) self.w_h = try up.f(ctx, &list, gpa, m.W_h.weight);
        self.b_h = try up.opt(ctx, &list, gpa, m.W_h.bias);
        self.w_o = try up.f(ctx, &list, gpa, m.W_o.weight);
        self.b_o = try up.opt(ctx, &list, gpa, m.W_o.bias);
        self.hop_logits = try up.opt(ctx, &list, gpa, m.hop_logits);
        self.vn_init = try up.opt(ctx, &list, gpa, m.vn_init);
        if (m.vn_shared) |vn| self.vn_shared = try up.uploadVn(ctx, &list, gpa, vn);
        if (m.out_norm) |nm| self.out_norm_w = try up.f(ctx, &list, gpa, nm.weight);
        if (m.modern_hops.len > 0) {
            self.modern_hops = try gpa.alloc(ModernHopGpu, m.modern_hops.len);
            errdefer gpa.free(self.modern_hops);
            for (m.modern_hops, self.modern_hops) |mh, *out_mh| {
                out_mh.* = .{
                    .norm_w = try up.f(ctx, &list, gpa, mh.norm.weight),
                    .w_h = try up.f(ctx, &list, gpa, mh.W_h.weight),
                    .b_h = try up.opt(ctx, &list, gpa, mh.W_h.bias),
                    .w_0 = try up.f(ctx, &list, gpa, mh.W_0.weight),
                    .b_0 = try up.opt(ctx, &list, gpa, mh.W_0.bias),
                    .vn = if (mh.vn) |vn| try up.uploadVn(ctx, &list, gpa, vn) else null,
                };
            }
        }
        errdefer if (self.modern_hops.len > 0) gpa.free(self.modern_hops);
        switch (m.agg) {
            .attentive => |l| {
                self.att_w = try up.f(ctx, &list, gpa, l.weight);
                self.att_b = try up.f(ctx, &list, gpa, l.bias.?);
            },
            .mean_sum, .pna_sum => |l| {
                self.agg_proj_w = try up.f(ctx, &list, gpa, l.weight);
                self.agg_proj_b = try up.opt(ctx, &list, gpa, l.bias);
            },
            .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced => |pr| {
                const norms = pr.norms.?;
                self.agg_ln_mean = try up.uploadLn(ctx, &list, gpa, norms.ln_mean);
                self.agg_ln_max = try up.uploadLn(ctx, &list, gpa, norms.ln_max);
                self.agg_ln_std = try up.uploadLn(ctx, &list, gpa, norms.ln_std);
                if (norms.ln_sum) |lns| self.agg_ln_sum = try up.uploadLn(ctx, &list, gpa, lns);
                self.agg_proj_w = try up.f(ctx, &list, gpa, pr.proj.weight);
                self.agg_proj_b = try up.opt(ctx, &list, gpa, pr.proj.bias);
            },
            .gated_attn_sum => |ga| {
                self.agg_gate_w1 = try up.f(ctx, &list, gpa, ga.gate_w1.weight);
                self.agg_gate_b1 = try up.opt(ctx, &list, gpa, ga.gate_w1.bias);
                self.agg_gate_w2 = try up.f(ctx, &list, gpa, ga.gate_w2.weight);
                self.agg_gate_b2 = try up.opt(ctx, &list, gpa, ga.gate_w2.bias);
                self.agg_val_w = try up.f(ctx, &list, gpa, ga.val_proj.weight);
                self.agg_val_b = try up.opt(ctx, &list, gpa, ga.val_proj.bias);
                self.agg_proj_w = try up.f(ctx, &list, gpa, ga.proj.weight);
                self.agg_proj_b = try up.opt(ctx, &list, gpa, ga.proj.bias);
            },
            .gem_sum => |gm| {
                self.agg_p_logit = try up.f(ctx, &list, gpa, gm.p_logit);
                self.agg_proj_w = try up.f(ctx, &list, gpa, gm.proj.weight);
                self.agg_proj_b = try up.opt(ctx, &list, gpa, gm.proj.bias);
            },
            .mean, .sum, .norm => {},
        }
        if (m.bn) |bn| {
            self.bn_a = try up.f(ctx, &list, gpa, bn.alpha);
            self.bn_b = try up.f(ctx, &list, gpa, bn.beta);
        }
        self.tau = try up.act(ctx, &list, gpa, m.tau);
        self.ffn_act = try up.act(ctx, &list, gpa, m.ffn_act);
        self.ffn_w = try gpa.alloc(Buffer, m.ffn.len);
        errdefer gpa.free(self.ffn_w);
        self.ffn_b = try gpa.alloc(Buffer, m.ffn.len);
        errdefer gpa.free(self.ffn_b);
        for (m.ffn, self.ffn_w, self.ffn_b) |*l, *w, *b| {
            w.* = try up.f(ctx, &list, gpa, l.weight);
            b.* = try up.f(ctx, &list, gpa, l.bias.?);
        }
        list.clearRetainingCapacity();
        return self;
    }

    fn deinitVn(vn: VnGpu) void {
        vn.norm_w.deinit();
        vn.mlp1_w.deinit();
        if (vn.mlp1_b) |b| b.deinit();
        vn.mlp2_w.deinit();
        if (vn.mlp2_b) |b| b.deinit();
        vn.to_edge_w.deinit();
        if (vn.to_edge_b) |b| b.deinit();
    }

    pub fn deinit(self: *Model) void {
        self.w_i.deinit();
        self.w_o.deinit();
        inline for (.{
            "b_i",        "w_h",         "b_h",         "b_o",         "hop_logits",
            "vn_init",    "out_norm_w",  "att_w",       "att_b",       "agg_proj_w",
            "agg_proj_b", "agg_gate_w1", "agg_gate_b1", "agg_gate_w2", "agg_gate_b2",
            "agg_val_w",  "agg_val_b",   "agg_p_logit", "bn_a",        "bn_b",
        }) |f| if (@field(self, f)) |b| b.deinit();
        if (self.vn_shared) |vn| deinitVn(vn);
        for (self.modern_hops) |mh| {
            mh.norm_w.deinit();
            mh.w_h.deinit();
            if (mh.b_h) |b| b.deinit();
            mh.w_0.deinit();
            if (mh.b_0) |b| b.deinit();
            if (mh.vn) |vn| deinitVn(vn);
        }
        if (self.modern_hops.len > 0) self.gpa.free(self.modern_hops);
        inline for (.{ "agg_ln_mean", "agg_ln_max", "agg_ln_std", "agg_ln_sum" }) |f| {
            if (@field(self, f)) |ln| {
                ln.w.deinit();
                ln.b.deinit();
            }
        }
        if (self.tau.cols) |b| b.deinit();
        if (self.ffn_act.cols) |b| b.deinit();
        for (self.ffn_w) |b| b.deinit();
        for (self.ffn_b) |b| b.deinit();
        self.gpa.free(self.ffn_w);
        self.gpa.free(self.ffn_b);
    }
};

/// A buffer that grows; the old one is released once no work in flight
/// can use it (`Context.replaceBuffer`).
const Grow = struct {
    buf: ?Buffer = null,

    fn get(self: *Grow, ctx: *gpu.Context, comptime T: type, n: usize) !Buffer {
        const m = @max(n, 1);
        return ctx.replaceBuffer(&self.buf, T, m, m / 4);
    }

    fn deinit(self: *Grow) void {
        if (self.buf) |b| b.deinit();
        self.* = .{};
    }
};

fn align256(x: usize) usize {
    return std.mem.alignForward(usize, x, 256);
}

const InSet = struct {
    slab: Grow = .{},
    host_slab: ?gpu.HostBuffer = null,
    V: Buffer = undefined,
    E: Buffer = undefined,
    src: Buffer = undefined,
    rev: Buffer = undefined,
    in_start: Buffer = undefined,
    in_list: Buffer = undefined,
    mol_start: Buffer = undefined,
    batch: Buffer = undefined,
    edge_batch: Buffer = undefined,
    last_use: u64 = 0,

    fn hostBuf(self: *InSet, ctx: *gpu.Context, n: usize) !gpu.HostBuffer {
        if (self.host_slab) |h| {
            if (h.slice().len >= n) return h;
            h.deinit();
            self.host_slab = null;
        }
        const h = try ctx.hostBuffer(n + n / 4);
        self.host_slab = h;
        return h;
    }

    fn deinit(self: *InSet) void {
        self.slab.deinit();
        if (self.host_slab) |h| h.deinit();
        self.* = .{};
    }
};

/// Runs models over batches of molecules; holds the buffers between runs.
pub const Runner = struct {
    ctx: *gpu.Context,
    gpa: Allocator,
    sets: [2]InSet = .{ .{}, .{} },
    x: Grow = .{},
    h0: Grow = .{},
    h: Grow = .{},
    tmp: Grow = .{},
    m_atoms: Grow = .{},
    m: Grow = .{},
    vm: Grow = .{},
    hv: Grow = .{},
    logits: Grow = .{},
    hop_atoms: Grow = .{},
    hop_w: Grow = .{},
    m_jk: Grow = .{},
    vn_g: Grow = .{},
    vn_in: Grow = .{},
    vn_normed: Grow = .{},
    vn_rrms: Grow = .{},
    vn_mlp1: Grow = .{},
    vn_bc: Grow = .{},
    mod_normed: Grow = .{},
    mod_rrms: Grow = .{},
    mod_act: Grow = .{},
    out_normed: Grow = .{},
    out_rrms: Grow = .{},
    agg_sum: Grow = .{},
    agg_mean: Grow = .{},
    agg_max: Grow = .{},
    agg_sd: Grow = .{},
    agg_mn: Grow = .{},
    agg_mxn: Grow = .{},
    agg_sdn: Grow = .{},
    agg_lns_in: Grow = .{},
    agg_lns_out: Grow = .{},
    agg_tmp1: Grow = .{},
    agg_tmp2: Grow = .{},
    agg_feat: Grow = .{},
    agg_gate_act: Grow = .{},
    agg_scores: Grow = .{},
    agg_val: Grow = .{},
    agg_alpha: Grow = .{},
    agg_smax: Grow = .{},
    z: Grow = .{},
    f1: Grow = .{},
    f2: Grow = .{},
    out: Grow = .{},
    bg: [2]featurize.BatchGraph,
    index: net.GraphIndex = .{},
    host_out: std.ArrayList(f32) = .empty,
    prof: ?*profile.Profile = null,
    out_rows: usize = 0,

    pub fn init(ctx: *gpu.Context, gpa: Allocator, d_v: usize, d_e: usize) Runner {
        return .{ .ctx = ctx, .gpa = gpa, .bg = .{ .init(d_v, d_e), .init(d_v, d_e) } };
    }

    pub fn deinit(self: *Runner) void {
        self.ctx.abandon();
        self.ctx.drain() catch {};
        for (&self.sets) |*s| s.deinit();
        inline for (.{
            "x",            "h0",          "h",        "tmp",        "m_atoms",
            "m",            "vm",          "hv",       "logits",     "hop_atoms",
            "hop_w",        "m_jk",        "vn_g",     "vn_in",      "vn_normed",
            "vn_rrms",      "vn_mlp1",     "vn_bc",    "mod_normed", "mod_rrms",
            "mod_act",      "out_normed",  "out_rrms", "agg_sum",    "agg_mean",
            "agg_max",      "agg_sd",      "agg_mn",   "agg_mxn",    "agg_sdn",
            "agg_lns_in",   "agg_lns_out", "agg_tmp1", "agg_tmp2",   "agg_feat",
            "agg_gate_act", "agg_scores",  "agg_val",  "agg_alpha",  "agg_smax",
            "z",            "f1",          "f2",       "out",
        }) |f| @field(self, f).deinit();
        for (&self.bg) |*b| b.deinit(self.gpa);
        self.index.deinit(self.gpa);
        self.host_out.deinit(self.gpa);
    }

    /// Runs `gm` over the molecules of `graphs` (null: an invalid molecule,
    /// left out) in batches of `batch_size` consecutive rows: the
    /// predictions (`encode_index` null; `width` = outputSize) or the
    /// encodings `encode(encode_index)` (`width` = encodingSize), into
    /// `dest[i * width ..]` for every valid row `i`.
    pub fn run(self: *Runner, gm: *const Model, graphs: []const ?featurize.MolGraph, batch_size: usize, encode_index: ?i64, width: usize, dest: []f32) !void {
        const m = gm.m;
        const ctx = self.ctx;
        const blocks: usize = if (encode_index) |idx| @min(m.encodeStop(idx), m.ffn.len) else m.ffn.len;
        const gpu_width = if (blocks == 0) m.d_h else m.ffn[blocks - 1].out_features;
        var n_valid: usize = 0;
        for (graphs) |g| n_valid += @intFromBool(g != null);
        self.out_rows = n_valid;
        const out_buf = try self.out.get(ctx, f32, n_valid * gpu_width);
        // Batches.
        var row: usize = 0;
        var lo: usize = 0;
        var set: usize = 0;
        while (lo < graphs.len) : (lo += batch_size) {
            const hi = @min(lo + batch_size, graphs.len);
            try ctx.waitSeq(self.sets[set].last_use);
            const t0 = profile.start(self.prof);
            const bg = &self.bg[set];
            bg.clear();
            for (graphs[lo..hi]) |*mg| if (mg.*) |*x| try bg.append(self.gpa, x);
            profile.stop(self.prof, .batch, t0);
            if (bg.n_mols == 0) continue;
            try self.encodeBatch(gm, set, bg, blocks, out_buf, row);
            row += bg.n_mols;
            set ^= 1;
        }
        try ctx.drain();
        // Heads and the spectral activation, on the CPU.
        const t1 = profile.start(self.prof);
        defer profile.stop(self.prof, .gpu_copy, t1);
        try self.host_out.resize(self.gpa, n_valid * gpu_width);
        try ctx.readBuf(f32, self.host_out.items, out_buf, 0);
        const y = self.host_out.items;
        if (encode_index) |idx| {
            const stop = m.encodeStop(idx);
            if (stop > m.ffn.len) model_mod.spectralActivation(m, y);
            std.debug.assert(width == gpu_width);
        }
        var k: usize = 0;
        for (graphs, 0..) |g, i| {
            if (g == null) continue;
            const src = y[k * gpu_width ..][0..gpu_width];
            const dst = dest[i * width ..][0..width];
            if (encode_index != null) {
                @memcpy(dst, src);
            } else {
                // `applyHead` reads one row; a spectral model's `ffn` ends in
                // its activation, applied before the head's own (twice, as
                // chemprop does).
                if (m.predictor == .spectral) model_mod.spectralActivation(m, src);
                model_mod.applyHead(m, tensor.Matrix.init(src, 1, gpu_width), dst);
            }
            k += 1;
        }
    }

    fn encodeBatch(self: *Runner, gm: *const Model, set: usize, bg: *featurize.BatchGraph, blocks: usize, out_buf: Buffer, row: usize) !void {
        const ctx = self.ctx;
        const m = gm.m;
        const gpa = self.gpa;
        const t0 = profile.start(self.prof);
        // Feature scaling on the CPU (`GraphTransform`), as model.zig does.
        if (m.V_scale) |s| scaleColumns(bg.V.items, m.d_v, s);
        if (m.E_scale) |s| scaleColumns(bg.E.items, m.d_e, s);
        const na = bg.numAtoms();
        const ne = bg.numEdges();
        const nm = bg.n_mols;
        const is_modern = m.mp_type == .modern_dmpnn or m.mp_type == .modern_novn;
        const uses_jk = m.mp_type == .jk_dmpnn or is_modern;
        const hw = if (m.W_h.in_features > 0) m.W_h.in_features else m.d_h;
        const wo_in = m.W_o.in_features;
        const agg_mult = aggFeatMult(m.agg);
        var widest_w: usize = m.d_h;
        for (m.ffn) |l| widest_w = @max(widest_w, @max(l.in_features, l.out_features));
        var checks: [5]gpu.ArraySize = .{
            .{ .name = "the edge states of a batch (edges x width)", .factors = &.{ ne, @max(m.d_h, m.W_i.in_features, hw) } },
            .{ .name = "the atom states of a batch (atoms x out width)", .factors = &.{ na, @max(m.d_v + m.d_h, wo_in) } },
            .{ .name = "the molecule states of a batch (molecules x width)", .factors = &.{ nm, @max(widest_w, agg_mult * m.d_h) } },
            .{ .name = "the outputs of a chunk", .factors = &.{ self.out_rows, widest_w } },
            undefined,
        };
        var n_chk: usize = 4;
        if (uses_jk) {
            checks[4] = .{ .name = "the JK hop states of a batch (depth x atoms x d_h)", .factors = &.{ m.depth, na, m.d_h } };
            n_chk = 5;
        }
        try gpu.checkIndexable(&ctx.diag, checks[0..n_chk], "-b/--batch-size");
        try self.index.build(gpa, nm, bg.batch.items, bg.src.items, bg.dst.items);
        const in = &self.sets[set];
        const v_bytes = std.mem.sliceAsBytes(bg.V.items);
        const e_bytes = std.mem.sliceAsBytes(bg.E.items);
        const src_bytes = std.mem.sliceAsBytes(bg.src.items);
        const rev_bytes = std.mem.sliceAsBytes(bg.rev.items);
        const in_start_bytes = std.mem.sliceAsBytes(self.index.in_start.items);
        const in_list_bytes = std.mem.sliceAsBytes(self.index.in_list.items);
        const mol_start_bytes = std.mem.sliceAsBytes(self.index.mol_start.items);
        const batch_bytes = std.mem.sliceAsBytes(self.index.batch.items);
        const edge_batch_bytes = std.mem.sliceAsBytes(self.index.edge_batch.items);
        const parts = [_]usize{
            v_bytes.len,         e_bytes.len,        src_bytes.len,
            rev_bytes.len,       in_start_bytes.len, in_list_bytes.len,
            mol_start_bytes.len, batch_bytes.len,    edge_batch_bytes.len,
        };
        var total_bytes: usize = 0;
        for (parts) |sz| total_bytes += align256(@max(sz, 16));
        const slab = try in.slab.get(ctx, u8, total_bytes);
        var off: usize = 0;
        const allocSub = struct {
            fn f(sb: Buffer, o: *usize, byte_len: usize) Buffer {
                const span = @max(byte_len, 16);
                const sub = sb.sub(o.*, span);
                o.* += align256(span);
                return sub;
            }
        }.f;
        const V = allocSub(slab, &off, v_bytes.len);
        const E = allocSub(slab, &off, e_bytes.len);
        const src = allocSub(slab, &off, src_bytes.len);
        const rev = allocSub(slab, &off, rev_bytes.len);
        const in_start = allocSub(slab, &off, in_start_bytes.len);
        const in_list = allocSub(slab, &off, in_list_bytes.len);
        const mol_start = allocSub(slab, &off, mol_start_bytes.len);
        const batch_buf = allocSub(slab, &off, batch_bytes.len);
        const edge_batch = allocSub(slab, &off, edge_batch_bytes.len);
        in.V = V;
        in.E = E;
        in.src = src;
        in.rev = rev;
        in.in_start = in_start;
        in.in_list = in_list;
        in.mol_start = mol_start;
        in.batch = batch_buf;
        in.edge_batch = edge_batch;
        if (ctx.dev.needsStaging()) {
            const hs = try in.hostBuf(ctx, total_bytes);
            const dst_slice = hs.slice();
            var c_off: usize = 0;
            for ([_][]const u8{ v_bytes, e_bytes, src_bytes, rev_bytes, in_start_bytes, in_list_bytes, mol_start_bytes, batch_bytes, edge_batch_bytes }) |s| {
                if (s.len > 0) @memcpy(dst_slice[c_off .. c_off + s.len], s);
                c_off += align256(@max(s.len, 16));
            }
            try ctx.writeBufAsync(u8, slab, 0, dst_slice[0..total_bytes]);
            try ctx.markUploadReady();
        } else {
            try ctx.writeBufAsync(u8, V, 0, v_bytes);
            try ctx.writeBufAsync(u8, E, 0, e_bytes);
            try ctx.writeBufAsync(u8, src, 0, src_bytes);
            try ctx.writeBufAsync(u8, rev, 0, rev_bytes);
            try ctx.writeBufAsync(u8, in_start, 0, in_start_bytes);
            try ctx.writeBufAsync(u8, in_list, 0, in_list_bytes);
            try ctx.writeBufAsync(u8, mol_start, 0, mol_start_bytes);
            try ctx.writeBufAsync(u8, batch_buf, 0, batch_bytes);
            try ctx.writeBufAsync(u8, edge_batch, 0, edge_batch_bytes);
            try ctx.syncUploads();
        }
        profile.stop(self.prof, .gpu_copy, t0);

        const t1 = profile.start(self.prof);
        defer profile.stop(self.prof, .gpu_encode, t1);
        const dh = m.d_h;
        const d_v = m.d_v;
        const d_e = m.d_e;
        const bond = m.message_passing == .bond;
        const xw = m.W_i.in_features;
        const uses_vn = m.mp_type == .vn_dmpnn or m.mp_type == .modern_dmpnn;
        // Buffers for this batch.
        const x = try self.x.get(ctx, f32, ne * xw);
        const h0 = try self.h0.get(ctx, f32, ne * dh);
        const h = try self.h.get(ctx, f32, ne * dh);
        const tmp = try self.tmp.get(ctx, f32, ne * dh);
        const ma = try self.m_atoms.get(ctx, f32, na * @max(hw, dh));
        const mbuf = try self.m.get(ctx, f32, ne * hw);
        const vm = try self.vm.get(ctx, f32, @max(na * @max(d_v + dh, wo_in), ne * (dh + d_e)));
        const hv = try self.hv.get(ctx, f32, na * dh);
        const z = try self.z.get(ctx, f32, nm * dh);
        var widest: usize = dh;
        for (m.ffn) |l| widest = @max(widest, l.out_features);
        const f1 = try self.f1.get(ctx, f32, nm * widest);
        const f2 = try self.f2.get(ctx, f32, nm * widest);
        const logits = try self.logits.get(ctx, f32, if (m.agg == .attentive) na else 1);

        const hop_atoms = try self.hop_atoms.get(ctx, f32, if (uses_jk) m.depth * na * dh else 1);
        const hop_w = try self.hop_w.get(ctx, f32, if (uses_jk) m.depth * dh else 1);
        const m_jk = try self.m_jk.get(ctx, f32, if (uses_jk) na * dh else 1);
        const vn_g = try self.vn_g.get(ctx, f32, if (uses_vn) nm * dh else 1);
        const vn_in = try self.vn_in.get(ctx, f32, if (uses_vn) nm * dh else 1);
        const vn_normed = try self.vn_normed.get(ctx, f32, if (uses_vn) nm * dh else 1);
        const vn_rrms = try self.vn_rrms.get(ctx, f32, if (uses_vn) nm else 1);
        const vn_mlp1 = try self.vn_mlp1.get(ctx, f32, if (uses_vn) nm * dh else 1);
        const vn_bc = try self.vn_bc.get(ctx, f32, if (uses_vn) nm * dh else 1);
        const mod_normed = try self.mod_normed.get(ctx, f32, if (is_modern) ne * dh else 1);
        const mod_rrms = try self.mod_rrms.get(ctx, f32, if (is_modern) ne else 1);
        const mod_act = try self.mod_act.get(ctx, f32, if (is_modern) ne * dh else 1);
        const out_normed = try self.out_normed.get(ctx, f32, if (is_modern) na * wo_in else 1);
        const out_rrms = try self.out_rrms.get(ctx, f32, if (is_modern) na else 1);

        const is_learned_agg = agg_mult > 1;
        const need_pna_stats = switch (m.agg) {
            .pna_sum, .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced => true,
            else => false,
        };
        const has_pna_ln = switch (m.agg) {
            .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced => true,
            else => false,
        };
        const agg_sum = try self.agg_sum.get(ctx, f32, if (is_learned_agg) nm * dh else 1);
        const agg_mean = try self.agg_mean.get(ctx, f32, if (is_learned_agg) nm * dh else 1);
        const agg_max = try self.agg_max.get(ctx, f32, if (need_pna_stats or m.agg == .gem_sum) nm * dh else 1);
        const agg_sd = try self.agg_sd.get(ctx, f32, if (need_pna_stats or m.agg == .gem_sum) nm * dh else 1);
        const agg_mn = try self.agg_mn.get(ctx, f32, if (has_pna_ln) nm * dh else 1);
        const agg_mxn = try self.agg_mxn.get(ctx, f32, if (has_pna_ln) nm * dh else 1);
        const agg_sdn = try self.agg_sdn.get(ctx, f32, if (has_pna_ln) nm * dh else 1);
        const agg_lns_in = try self.agg_lns_in.get(ctx, f32, if (m.agg == .pna_dual_balanced) nm * dh else 1);
        const agg_lns_out = try self.agg_lns_out.get(ctx, f32, if (m.agg == .pna_dual_balanced) nm * dh else 1);
        const agg_tmp1 = try self.agg_tmp1.get(ctx, f32, if (has_pna_ln) nm else 1);
        const agg_tmp2 = try self.agg_tmp2.get(ctx, f32, if (has_pna_ln) nm else 1);
        const agg_feat = try self.agg_feat.get(ctx, f32, if (is_learned_agg) nm * agg_mult * dh else 1);
        const agg_gate_act = try self.agg_gate_act.get(ctx, f32, if (m.agg == .gated_attn_sum) na * (dh / 2) else 1);
        const agg_scores = try self.agg_scores.get(ctx, f32, if (m.agg == .gated_attn_sum) na * 4 else 1);
        const agg_val = try self.agg_val.get(ctx, f32, if (m.agg == .gated_attn_sum) na * dh else 1);
        const agg_alpha = try self.agg_alpha.get(ctx, f32, if (m.agg == .gated_attn_sum) na * 4 else 1);
        const agg_smax = try self.agg_smax.get(ctx, f32, if (m.agg == .gated_attn_sum) nm * 4 else 1);

        try ctx.begin();
        const e: Enc = .{ .ctx = ctx };
        e.buildX(x, V, E, src, ne, d_v, if (bond) d_e else 0, na);
        // H_0 = W_i x; H = tau(H_0) in the product's epilogue.
        try ctx.gemmAct(.of(h0, 0, ne, dh), .of(x, 0, ne, xw), .transposeOf(gm.w_i, 0, dh, xw), if (gm.b_i != null) .bias else .zero, if (gm.b_i) |b| .{ .buf = b } else null, false, epilogue(gm.tau, h, null, ne * dh, dh, true));
        switch (m.mp_type) {
            .dmpnn => {
                for (1..m.depth) |_| {
                    if (m.undirected) {
                        e.undirected(tmp, h, rev, ne, dh);
                        e.copy(h, 0, tmp, 0, ne * dh);
                    }
                    if (bond) {
                        e.gatherSum(ma, h, ne, in_start, in_list, ne, na, dh);
                        e.edgeDiff(mbuf, ma, src, h, rev, ne, dh, na);
                    } else {
                        e.concat(vm, h, E, ne, dh, d_e);
                        e.gatherSum(ma, vm, ne, in_start, in_list, ne, na, hw);
                        e.gatherRows(mbuf, ma, na, src, ne, hw);
                    }
                    // H = tau(H_0 + W_h M) in the product's epilogue.
                    try ctx.gemmAct(.of(tmp, 0, ne, dh), .of(mbuf, 0, ne, hw), .transposeOf(gm.w_h.?, 0, dh, hw), if (gm.b_h != null) .bias else .zero, if (gm.b_h) |b| .{ .buf = b } else null, false, epilogue(gm.tau, h, h0, ne * dh, dh, false));
                }
                e.gatherSum(ma, h, ne, in_start, in_list, ne, na, dh);
                e.concat(vm, V, ma, na, d_v, dh);
                // H_v = tau(W_o [V | M_v]), the activation in the epilogue (in place).
                try ctx.gemmAct(.of(hv, 0, na, dh), .of(vm, 0, na, d_v + dh), .transposeOf(gm.w_o, 0, dh, d_v + dh), if (gm.b_o != null) .bias else .zero, if (gm.b_o) |b| .{ .buf = b } else null, false, epilogue(gm.tau, hv, null, na * dh, dh, false));
            },
            .jk_dmpnn => {
                e.gatherSum(hop_atoms.sub(0, @max(na * dh * 4, 1)), h, ne, in_start, in_list, ne, na, dh);
                for (1..m.depth) |t| {
                    const prev_hat = hop_atoms.sub((t - 1) * na * dh * 4, @max(na * dh * 4, 1));
                    e.edgeDiff(mbuf, prev_hat, src, h, rev, ne, dh, na);
                    try ctx.gemmAct(.of(tmp, 0, ne, dh), .of(mbuf, 0, ne, hw), .transposeOf(gm.w_h.?, 0, dh, hw), if (gm.b_h != null) .bias else .zero, if (gm.b_h) |b| .{ .buf = b } else null, false, epilogue(gm.tau, h, h0, ne * dh, dh, false));
                    e.gatherSum(hop_atoms.sub(t * na * dh * 4, @max(na * dh * 4, 1)), h, ne, in_start, in_list, ne, na, dh);
                }
                e.hopSoftmaxFwd(hop_w, gm.hop_logits.?, 0, m.depth, dh);
                e.jkCombineFwd(m_jk, hop_atoms, hop_w, na, dh, m.depth);
                const hat0 = hop_atoms.sub(0, @max(na * dh * 4, 1));
                e.concatMpOut(vm, V, hat0, m_jk, null, in.batch, na, d_v, dh, true, false, nm);
                try ctx.gemmSplit(.of(hv, 0, na, dh), .of(vm, 0, na, wo_in), .transposeOf(gm.w_o, 0, dh, wo_in), if (gm.b_o != null) .bias else .zero, if (gm.b_o) |b| .{ .buf = b } else null, false);
            },
            .vn_dmpnn => {
                for (0..nm) |mi| e.copy(vn_g, mi * dh, gm.vn_init.?, 0, dh);
                for (1..m.depth) |_| {
                    e.gatherSum(ma, h, ne, in_start, in_list, ne, na, dh);
                    e.edgeDiff(mbuf, ma, src, h, rev, ne, dh, na);
                    try runVnStep(ctx, e, gm.tau, gm.vn_shared.?, vn_g, ma, mol_start, nm, na, dh, vn_in, vn_normed, vn_rrms, vn_mlp1, vn_bc);
                    try ctx.gemmSplit(.of(tmp, 0, ne, dh), .of(mbuf, 0, ne, hw), .transposeOf(gm.w_h.?, 0, dh, hw), if (gm.b_h != null) .bias else .zero, if (gm.b_h) |b| .{ .buf = b } else null, false);
                    e.scatterAddIdx(tmp, vn_bc, in.edge_batch, ne, dh, nm);
                    act(e, gm.tau, h, tmp, h0, ne * dh, dh);
                }
                e.gatherSum(ma, h, ne, in_start, in_list, ne, na, dh);
                e.concatMpOut(vm, V, ma, null, vn_g, in.batch, na, d_v, dh, false, true, nm);
                try ctx.gemmSplit(.of(hv, 0, na, dh), .of(vm, 0, na, wo_in), .transposeOf(gm.w_o, 0, dh, wo_in), if (gm.b_o != null) .bias else .zero, if (gm.b_o) |b| .{ .buf = b } else null, false);
            },
            .modern_dmpnn, .modern_novn => {
                if (uses_vn) {
                    for (0..nm) |mi| e.copy(vn_g, mi * dh, gm.vn_init.?, 0, dh);
                }
                e.gatherSum(hop_atoms.sub(0, @max(na * dh * 4, 1)), h, ne, in_start, in_list, ne, na, dh);
                for (gm.modern_hops, 0..) |mh, step| {
                    const mv = hop_atoms.sub(step * na * dh * 4, @max(na * dh * 4, 1));
                    e.edgeDiff(mbuf, mv, src, h, rev, ne, dh, na);
                    e.rmsNormFwd(mod_normed, mod_rrms, mbuf, mh.norm_w, 0, ne, dh);
                    act(e, gm.tau, mod_act, mod_normed, null, ne * dh, dh);
                    try ctx.gemmSplit(.of(tmp, 0, ne, dh), .of(mod_act, 0, ne, dh), .transposeOf(mh.w_h, 0, dh, dh), if (mh.b_h != null) .bias else .zero, if (mh.b_h) |b| .{ .buf = b } else null, false);
                    try ctx.gemmSplit(.of(tmp, 0, ne, dh), .of(h0, 0, ne, dh), .transposeOf(mh.w_0, 0, dh, dh), .accumulate, null, false);
                    if (mh.vn) |vn_b| {
                        try runVnStep(ctx, e, gm.tau, vn_b, vn_g, mv, mol_start, nm, na, dh, vn_in, vn_normed, vn_rrms, vn_mlp1, vn_bc);
                        e.scatterAddIdx(tmp, vn_bc, in.edge_batch, ne, dh, nm);
                    }
                    act(e, gm.tau, mod_act, tmp, null, ne * dh, dh);
                    e.addVec(h, mod_act, null, ne * dh, true);
                    e.gatherSum(hop_atoms.sub((step + 1) * na * dh * 4, @max(na * dh * 4, 1)), h, ne, in_start, in_list, ne, na, dh);
                }
                e.hopSoftmaxFwd(hop_w, gm.hop_logits.?, 0, m.depth, dh);
                e.jkCombineFwd(m_jk, hop_atoms, hop_w, na, dh, m.depth);
                const hat0 = hop_atoms.sub(0, @max(na * dh * 4, 1));
                e.concatMpOut(vm, V, hat0, m_jk, if (uses_vn) vn_g else null, in.batch, na, d_v, dh, true, uses_vn, nm);
                e.rmsNormFwd(out_normed, out_rrms, vm, gm.out_norm_w.?, 0, na, wo_in);
                try ctx.gemmSplit(.of(hv, 0, na, dh), .of(out_normed, 0, na, wo_in), .transposeOf(gm.w_o, 0, dh, wo_in), if (gm.b_o != null) .bias else .zero, if (gm.b_o) |b| .{ .buf = b } else null, false);
            },
        }
        switch (m.agg) {
            .mean => e.aggregate(z, hv, mol_start, nm, na, dh, 0, 0),
            .sum => e.aggregate(z, hv, mol_start, nm, na, dh, 1, 0),
            .norm => |c| e.aggregate(z, hv, mol_start, nm, na, dh, 2, c),
            .attentive => {
                try ctx.gemmSplit(.of(logits, 0, na, 1), .of(hv, 0, na, dh), .transposeOf(gm.att_w.?, 0, 1, dh), .bias, .{ .buf = gm.att_b.? }, false);
                ctx.setBuf(logits, 0, 0);
                ctx.setVal(extern struct { n: u32, v: f32 }{ .n = @intCast(na), .v = 0 }, 1);
                ctx.dispatch1(.attentive_weights, na);
                ctx.setBuf(z, 0, 0);
                ctx.setBuf(hv, 0, 1);
                ctx.setBuf(logits, 0, 2);
                ctx.setBuf(mol_start, 0, 3);
                ctx.setVal(extern struct { n_mols: u32, w: u32, kind: u32, norm: f32, n_atoms: u32 }{ .n_mols = @intCast(nm), .w = @intCast(dh), .kind = 0, .norm = 0, .n_atoms = @intCast(na) }, 4);
                e.rows2(.attentive_sum, dh, nm);
            },
            .mean_sum, .pna_sum, .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced, .gated_attn_sum, .gem_sum => {
                e.pnaStatsFwd(agg_sum, agg_mean, agg_max, agg_sd, hv, mol_start, nm, dh, need_pna_stats);
                switch (m.agg) {
                    .mean_sum, .pna_sum => {
                        e.pnaPackFwd(agg_feat, agg_mean, agg_sum, agg_max, agg_sd, agg_sum, mol_start, nm, dh, pnaKindArg(m.agg));
                    },
                    .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced => {
                        const lnm = gm.agg_ln_mean.?;
                        const lnx = gm.agg_ln_max.?;
                        const lns = gm.agg_ln_std.?;
                        e.layerNormFwd(agg_mn, agg_tmp1, agg_tmp2, agg_mean, lnm.w, 0, lnm.b, 0, nm, dh);
                        e.layerNormFwd(agg_mxn, agg_tmp1, agg_tmp2, agg_max, lnx.w, 0, lnx.b, 0, nm, dh);
                        e.layerNormFwd(agg_sdn, agg_tmp1, agg_tmp2, agg_sd, lns.w, 0, lns.b, 0, nm, dh);
                        if (m.agg == .pna_dual_balanced) {
                            const lnsum = gm.agg_ln_sum.?;
                            e.pnaAsinhFwd(agg_lns_in, agg_sum, nm * dh);
                            e.layerNormFwd(agg_lns_out, agg_tmp1, agg_tmp2, agg_lns_in, lnsum.w, 0, lnsum.b, 0, nm, dh);
                        }
                        e.pnaPackFwd(agg_feat, agg_mn, agg_sum, agg_mxn, agg_sdn, agg_lns_out, mol_start, nm, dh, pnaKindArg(m.agg));
                    },
                    .gated_attn_sum => {
                        const d_mid = dh / 2;
                        const silu_act: Act = .{ .kind = .silu };
                        try ctx.gemmAct(.of(agg_gate_act, 0, na, d_mid), .of(hv, 0, na, dh), .transposeOf(gm.agg_gate_w1.?, 0, d_mid, dh), if (gm.agg_gate_b1 != null) .bias else .zero, if (gm.agg_gate_b1) |b| .{ .buf = b } else null, false, epilogue(silu_act, agg_gate_act, null, na * d_mid, d_mid, false));
                        try ctx.gemmSplit(.of(agg_scores, 0, na, 4), .of(agg_gate_act, 0, na, d_mid), .transposeOf(gm.agg_gate_w2.?, 0, 4, d_mid), if (gm.agg_gate_b2 != null) .bias else .zero, if (gm.agg_gate_b2) |b| .{ .buf = b } else null, false);
                        try ctx.gemmSplit(.of(agg_val, 0, na, dh), .of(hv, 0, na, dh), .transposeOf(gm.agg_val_w.?, 0, dh, dh), if (gm.agg_val_b != null) .bias else .zero, if (gm.agg_val_b) |b| .{ .buf = b } else null, false);
                        e.gatedAttnPoolFwd(agg_feat, agg_alpha, agg_smax, agg_scores, agg_val, hv, agg_sum, mol_start, nm, na, dh);
                    },
                    .gem_sum => {
                        e.gemPoolFwd(agg_feat, agg_mean, agg_max, agg_sd, hv, agg_sum, gm.agg_p_logit.?, 0, mol_start, nm, dh);
                    },
                    else => unreachable,
                }
                const proj_in = agg_mult * dh;
                try ctx.gemmSplit(.of(z, 0, nm, dh), .of(agg_feat, 0, nm, proj_in), .transposeOf(gm.agg_proj_w.?, 0, dh, proj_in), if (gm.agg_proj_b != null) .bias else .zero, if (gm.agg_proj_b) |b| .{ .buf = b } else null, false);
            },
        }
        if (gm.bn_a) |ba| {
            ctx.setBuf(z, 0, 0);
            ctx.setBuf(z, 0, 1);
            ctx.setBuf(ba, 0, 2);
            ctx.setBuf(gm.bn_b.?, 0, 3);
            ctx.setBuf(ba, 0, 4);
            ctx.setVal(extern struct { n: u32, w: u32, g: u32, b: u32, folded: u32 }{ .n = @intCast(nm), .w = @intCast(dh), .g = 0, .b = 0, .folded = 1 }, 5);
            e.rows2(.bn_eval, dh, nm);
        }
        var cur = z;
        var cur_w = dh;
        for (m.ffn[0..blocks], 0..) |*l, k| {
            const o = if (k % 2 == 0) f1 else f2;
            const c: Mat = .of(o, 0, nm, l.out_features);
            const in_m: Mat = .of(cur, 0, nm, l.in_features);
            const wt: Mat = .transposeOf(gm.ffn_w[k], 0, l.out_features, l.in_features);
            if (k + 1 < blocks) {
                // The next block's activation, in place, in the epilogue.
                try ctx.gemmAct(c, in_m, wt, .bias, .{ .buf = gm.ffn_b[k] }, false, epilogue(gm.ffn_act, o, null, nm * l.out_features, l.out_features, false));
            } else {
                try ctx.gemmSplit(c, in_m, wt, .bias, .{ .buf = gm.ffn_b[k] }, false);
            }
            cur = o;
            cur_w = l.out_features;
        }
        e.copy(out_buf, row * cur_w, cur, 0, nm * cur_w);
        try ctx.commit();
        self.sets[set].last_use = ctx.lastSeq();
    }
};

fn aggFeatMult(agg: model_mod.Aggregation) usize {
    return switch (agg) {
        .mean_sum, .gated_attn_sum, .gem_sum => 2,
        .pna_sum, .pna_log => 4,
        .pna_dual, .pna_dual_smooth, .pna_dual_balanced => 5,
        .mean, .sum, .norm, .attentive => 1,
    };
}

fn pnaKindArg(agg: model_mod.Aggregation) u32 {
    return switch (agg) {
        .mean_sum => 0,
        .pna_sum => 1,
        .pna_log => 2,
        .pna_dual => 3,
        .pna_dual_smooth => 4,
        .pna_dual_balanced => 5,
        else => unreachable,
    };
}

fn runVnStep(
    ctx: *gpu.Context,
    e: Enc,
    tau: Act,
    vn: VnGpu,
    g_vn: Buffer,
    mv: Buffer,
    mol_start: Buffer,
    nm: usize,
    na: usize,
    dh: usize,
    vn_in: Buffer,
    vn_normed: Buffer,
    vn_rrms: Buffer,
    vn_mlp1: Buffer,
    vn_bc: Buffer,
) !void {
    e.aggregate(vn_in, mv, mol_start, nm, na, dh, 0, 0);
    e.addVec(vn_in, g_vn, null, nm * dh, true);
    e.rmsNormFwd(vn_normed, vn_rrms, vn_in, vn.norm_w, 0, nm, dh);
    try ctx.gemmAct(.of(vn_mlp1, 0, nm, dh), .of(vn_normed, 0, nm, dh), .transposeOf(vn.mlp1_w, 0, dh, dh), if (vn.mlp1_b != null) .bias else .zero, if (vn.mlp1_b) |b| .{ .buf = b } else null, false, epilogue(tau, vn_mlp1, null, nm * dh, dh, false));
    try ctx.gemmSplit(.of(vn_bc, 0, nm, dh), .of(vn_mlp1, 0, nm, dh), .transposeOf(vn.mlp2_w, 0, dh, dh), if (vn.mlp2_b != null) .bias else .zero, if (vn.mlp2_b) |b| .{ .buf = b } else null, false);
    e.addVec(g_vn, vn_bc, null, nm * dh, true);
    try ctx.gemmSplit(.of(vn_bc, 0, nm, dh), .of(g_vn, 0, nm, dh), .transposeOf(vn.to_edge_w, 0, dh, dh), if (vn.to_edge_b != null) .bias else .zero, if (vn.to_edge_b) |b| .{ .buf = b } else null, false);
}

/// The activation `a` as a product's epilogue into `out` (with the residual
/// `res`; `keep_pre`: the product's own output kept in C).
fn epilogue(a: Act, out: Buffer, res: ?Buffer, n: usize, cols: usize, keep_pre: bool) gpu.Epilogue {
    return .{ .out = out, .res = res, .q_buf = a.cols, .params = .{
        .n = @intCast(n),
        .kind = @backingInt(a.kind),
        .q = a.q,
        .q_from_buf = 0,
        .q_index = 0,
        .cols = @intCast(@max(cols, 1)),
        .has_res = @intFromBool(res != null),
        .has_drop = 0,
        .rate = 0,
        .key_lo = 0,
        .key_hi = 0,
        .write_x = @intFromBool(keep_pre),
    } };
}

fn act(e: Enc, a: Act, out: Buffer, x: Buffer, res: ?Buffer, n: usize, cols: usize) void {
    e.act(out, x, res, null, a.cols, .{
        .n = @intCast(n),
        .kind = @backingInt(a.kind),
        .q = a.q,
        .q_from_buf = 0,
        .q_index = 0,
        .cols = @intCast(@max(cols, 1)),
        .has_res = @intFromBool(res != null),
        .has_drop = 0,
        .rate = 0,
        .key_lo = 0,
        .key_hi = 0,
    });
}

fn scaleColumns(data: []f32, cols: usize, s: model_mod.FeatureScale) void {
    var i: usize = 0;
    while (i < data.len) : (i += cols) {
        for (data[i..][0..cols], s.mean, s.scale) |*v, mn, sc| v.* = (v.* - mn) / sc;
    }
}
