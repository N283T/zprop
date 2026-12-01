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

/// A model's weights in GPU memory.
pub const Model = struct {
    m: *const model_mod.Model,
    w_i: Buffer,
    b_i: ?Buffer,
    w_h: Buffer,
    b_h: ?Buffer,
    w_o: Buffer,
    b_o: Buffer,
    att_w: ?Buffer = null,
    att_b: ?Buffer = null,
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
                const b = try c.buffer(f32, data.len);
                l.append(g, b) catch {
                    b.deinit();
                    return error.OutOfMemory;
                };
                @memcpy(b.slice(f32)[0..data.len], data);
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
                };
            }
        };
        var self: Model = undefined;
        self.m = m;
        self.gpa = gpa;
        self.w_i = try up.f(ctx, &list, gpa, m.W_i.weight);
        self.b_i = try up.opt(ctx, &list, gpa, m.W_i.bias);
        self.w_h = try up.f(ctx, &list, gpa, m.W_h.weight);
        self.b_h = try up.opt(ctx, &list, gpa, m.W_h.bias);
        self.w_o = try up.f(ctx, &list, gpa, m.W_o.weight);
        self.b_o = try up.f(ctx, &list, gpa, m.W_o.bias.?);
        self.att_w = null;
        self.att_b = null;
        if (m.agg == .attentive) {
            self.att_w = try up.f(ctx, &list, gpa, m.agg.attentive.weight);
            self.att_b = try up.f(ctx, &list, gpa, m.agg.attentive.bias.?);
        }
        self.bn_a = null;
        self.bn_b = null;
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

    pub fn deinit(self: *Model) void {
        inline for (.{ "w_i", "w_h", "w_o", "b_o" }) |f| @field(self, f).deinit();
        inline for (.{ "b_i", "b_h", "att_w", "att_b", "bn_a", "bn_b" }) |f| if (@field(self, f)) |b| b.deinit();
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

const InSet = struct {
    V: Grow = .{},
    E: Grow = .{},
    src: Grow = .{},
    rev: Grow = .{},
    in_start: Grow = .{},
    in_list: Grow = .{},
    mol_start: Grow = .{},
    last_use: u64 = 0,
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
        for (&self.sets) |*s| inline for (.{ "V", "E", "src", "rev", "in_start", "in_list", "mol_start" }) |f| @field(s, f).deinit();
        inline for (.{ "x", "h0", "h", "tmp", "m_atoms", "m", "vm", "hv", "logits", "z", "f1", "f2", "out" }) |f| @field(self, f).deinit();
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
        const y = out_buf.slice(f32)[0 .. n_valid * gpu_width];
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
        var widest_w: usize = m.d_h;
        for (m.ffn) |l| widest_w = @max(widest_w, @max(l.in_features, l.out_features));
        try gpu.checkIndexable(&ctx.diag, &.{
            .{ .name = "the edge states of a batch (edges x width)", .factors = &.{ ne, @max(m.d_h, m.W_i.in_features, m.W_h.in_features) } },
            .{ .name = "the atom states of a batch (atoms x (d_v + d_h))", .factors = &.{ na, m.d_v + m.d_h } },
            .{ .name = "the molecule states of a batch (molecules x FFN width)", .factors = &.{ nm, widest_w } },
            .{ .name = "the outputs of a chunk", .factors = &.{ self.out_rows, widest_w } },
        }, "-b/--batch-size");
        try self.index.build(gpa, nm, bg.batch.items, bg.src.items, bg.dst.items);
        const in = &self.sets[set];
        const V = try in.V.get(ctx, f32, na * m.d_v);
        const E = try in.E.get(ctx, f32, ne * m.d_e);
        const src = try in.src.get(ctx, u32, ne);
        const rev = try in.rev.get(ctx, u32, ne);
        const in_start = try in.in_start.get(ctx, u32, na + 1);
        const in_list = try in.in_list.get(ctx, u32, ne);
        const mol_start = try in.mol_start.get(ctx, u32, nm + 1);
        @memcpy(V.slice(f32)[0..bg.V.items.len], bg.V.items);
        @memcpy(E.slice(f32)[0..bg.E.items.len], bg.E.items);
        @memcpy(src.slice(u32)[0..ne], bg.src.items);
        @memcpy(rev.slice(u32)[0..ne], bg.rev.items);
        @memcpy(in_start.slice(u32)[0 .. na + 1], self.index.in_start.items);
        @memcpy(in_list.slice(u32)[0..ne], self.index.in_list.items);
        @memcpy(mol_start.slice(u32)[0 .. nm + 1], self.index.mol_start.items);
        profile.stop(self.prof, .gpu_copy, t0);

        const t1 = profile.start(self.prof);
        defer profile.stop(self.prof, .gpu_encode, t1);
        const dh = m.d_h;
        const d_v = m.d_v;
        const d_e = m.d_e;
        const bond = m.message_passing == .bond;
        const xw = m.W_i.in_features;
        const hw = m.W_h.in_features;
        // Buffers for this batch.
        const x = try self.x.get(ctx, f32, ne * xw);
        const h0 = try self.h0.get(ctx, f32, ne * dh);
        const h = try self.h.get(ctx, f32, ne * dh);
        const tmp = try self.tmp.get(ctx, f32, ne * dh);
        const ma = try self.m_atoms.get(ctx, f32, na * @max(hw, dh));
        const mbuf = try self.m.get(ctx, f32, ne * hw);
        const vm = try self.vm.get(ctx, f32, @max(na * (d_v + dh), ne * (dh + d_e)));
        const hv = try self.hv.get(ctx, f32, na * dh);
        const z = try self.z.get(ctx, f32, nm * dh);
        var widest: usize = dh;
        for (m.ffn) |l| widest = @max(widest, l.out_features);
        const f1 = try self.f1.get(ctx, f32, nm * widest);
        const f2 = try self.f2.get(ctx, f32, nm * widest);
        const logits = try self.logits.get(ctx, f32, na);

        try ctx.begin();
        const e: Enc = .{ .ctx = ctx };
        e.buildX(x, V, E, src, ne, d_v, if (bond) d_e else 0, na);
        // H_0 = W_i x; H = tau(H_0) in the product's epilogue.
        try ctx.gemmAct(.of(h0, 0, ne, dh), .of(x, 0, ne, xw), .transposeOf(gm.w_i, 0, dh, xw), if (gm.b_i != null) .bias else .zero, if (gm.b_i) |b| .{ .buf = b } else null, false, epilogue(gm.tau, h, null, ne * dh, dh, true));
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
            try ctx.gemmAct(.of(tmp, 0, ne, dh), .of(mbuf, 0, ne, hw), .transposeOf(gm.w_h, 0, dh, hw), if (gm.b_h != null) .bias else .zero, if (gm.b_h) |b| .{ .buf = b } else null, false, epilogue(gm.tau, h, h0, ne * dh, dh, false));
        }
        e.gatherSum(ma, h, ne, in_start, in_list, ne, na, dh);
        e.concat(vm, V, ma, na, d_v, dh);
        // H_v = tau(W_o [V | M_v]), the activation in the epilogue (in place).
        try ctx.gemmAct(.of(hv, 0, na, dh), .of(vm, 0, na, d_v + dh), .transposeOf(gm.w_o, 0, dh, d_v + dh), .bias, .{ .buf = gm.b_o }, false, epilogue(gm.tau, hv, null, na * dh, dh, false));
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
