//! The GPU training passes against the CPU's (`zig build test`; skipped
//! without a Metal device).
//!
//! For each configuration (every activation, aggregation and task, message
//! bias, undirected, batch norm, dropout, row and task weights, missing
//! targets, multitask, multiclass, deep and wide models, degenerate
//! batches) the same parameters and batch go through three passes:
//!
//! - the CPU network in f64 (`net.Net(f64)`, the reference: its rounding
//!   is about 1e-16, nothing next to f32's),
//! - the CPU network in f32 (the exact track),
//! - the GPU (`gpu_train.Trainer`, f32),
//!
//! and every parameter tensor's gradient, the loss, the outputs and the
//! batch-norm running statistics are compared with the reference. The
//! measure is the relative error of a tensor, `||g - g64|| / ||g64||`
//! (and the largest element error relative to the tensor's largest
//! element). The GPU passes if its error is at most `factor` times the CPU
//! f32 error plus a floor: both compute in f32 and differ only in the
//! order of sums and in exp/tanh/log, so the GPU's error must be of the
//! same size as the CPU's own; a wrong gradient is wrong by O(1). The
//! floor (`floor_rel`) covers tensors whose CPU f32 error happens to be
//! tiny: a sum of n f32 terms in another order differs by up to about
//! sqrt(n) * 2^-24 relative to the terms' scale, ~1e-5 for n = 1e4 when
//! the terms cancel.
//!
//! `ZPROP_GPU_REPORT=1` prints every tensor's errors.

const std = @import("std");
const zp = @import("zprop");
const net = zp.net;
const gpu = zp.gpu;
const gpu_train = zp.gpu_train;
const loss_mod = zp.loss;
const rng = zp.rng;
const train = zp.train;
const Allocator = std.mem.Allocator;

const factor = 8.0;
const floor_rel = 2e-5;

/// A random batch: molecules of the given sizes (chains with ring closures
/// when long enough; size 1 has no bond), V2-like feature widths.
const Batch = struct {
    V: []f32,
    E: []f32,
    src: []u32,
    dst: []u32,
    rev: []u32,
    batch: []u32,
    y: []f32,
    w: []f32,
    index: net.GraphIndex = .{},
    n_mols: usize,

    fn init(gpa: Allocator, r: std.Random, sizes: []const usize, a: net.Arch, missing: f32, weighted: bool) !Batch {
        var V: std.ArrayList(f32) = .empty;
        var E: std.ArrayList(f32) = .empty;
        var src: std.ArrayList(u32) = .empty;
        var dst: std.ArrayList(u32) = .empty;
        var rev: std.ArrayList(u32) = .empty;
        var batch: std.ArrayList(u32) = .empty;
        var base: u32 = 0;
        for (sizes, 0..) |n, m| {
            for (0..n * a.d_v) |_| try V.append(gpa, if (r.float(f32) < 0.15) 1 else if (r.float(f32) < 0.05) r.float(f32) else 0);
            for (0..n) |_| try batch.append(gpa, @intCast(m));
            var bonds: std.ArrayList([2]u32) = .empty;
            defer bonds.deinit(gpa);
            for (1..n) |i| try bonds.append(gpa, .{ @intCast(i - 1), @intCast(i) });
            if (n >= 5) try bonds.append(gpa, .{ 0, @intCast(n - 1) });
            if (n >= 8) try bonds.append(gpa, .{ 2, @intCast(n - 3) });
            for (bonds.items) |b| {
                const e0: u32 = @intCast(src.items.len);
                try src.appendSlice(gpa, &.{ base + b[0], base + b[1] });
                try dst.appendSlice(gpa, &.{ base + b[1], base + b[0] });
                try rev.appendSlice(gpa, &.{ e0 + 1, e0 });
                for (0..2 * a.d_e) |_| try E.append(gpa, if (r.float(f32) < 0.3) 1 else 0);
            }
            base += @intCast(n);
        }
        const nm = sizes.len;
        const y = try gpa.alloc(f32, nm * a.n_tasks);
        for (y) |*v| {
            v.* = switch (a.task) {
                .regression => @floatCast(r.floatNorm(f64)),
                .classification => if (r.boolean()) 1 else 0,
                .multiclass => @floatFromInt(r.uintLessThan(u32, @intCast(a.n_classes))),
            };
            if (r.float(f32) < missing) v.* = std.math.nan(f32);
        }
        const w = try gpa.alloc(f32, nm);
        for (w) |*v| v.* = if (weighted) 0.25 + 2 * r.float(f32) else 1;
        var b: Batch = .{
            .V = try V.toOwnedSlice(gpa),
            .E = try E.toOwnedSlice(gpa),
            .src = try src.toOwnedSlice(gpa),
            .dst = try dst.toOwnedSlice(gpa),
            .rev = try rev.toOwnedSlice(gpa),
            .batch = try batch.toOwnedSlice(gpa),
            .y = y,
            .w = w,
            .n_mols = nm,
        };
        try b.index.build(gpa, nm, b.batch, b.src, b.dst);
        return b;
    }

    fn deinit(self: *Batch, gpa: Allocator) void {
        inline for (.{ "V", "E", "src", "dst", "rev", "batch", "y", "w" }) |f| gpa.free(@field(self, f));
        self.index.deinit(gpa);
    }

    fn graph(self: *const Batch) net.Graph {
        return self.index.graph(self.n_mols, self.V, self.E, self.src, self.dst, self.rev);
    }
};

const Case = struct {
    name: []const u8,
    arch: net.Arch,
    sizes: []const usize,
    missing: f32 = 0,
    weighted: bool = false,
    task_weights: bool = false,
};

const Stats = struct {
    worst_ratio: f64 = 0,
    worst_gpu: f64 = 0,
    count: usize = 0,
    gpu_errs: std.ArrayList(f64) = .empty,
    cpu_errs: std.ArrayList(f64) = .empty,
};

fn relErr(comptime T: type, x: []const T, ref: []const f64) struct { norm: f64, max: f64 } {
    var d: f64 = 0;
    var n: f64 = 0;
    var md: f64 = 0;
    var mr: f64 = 0;
    for (x, ref) |a, b| {
        const e = @as(f64, a) - b;
        d += e * e;
        n += b * b;
        md = @max(md, @abs(e));
        mr = @max(mr, @abs(b));
    }
    if (n == 0) return .{ .norm = @sqrt(d), .max = md };
    return .{ .norm = @sqrt(d / n), .max = md / mr };
}

fn runCase(gpa: Allocator, ctx: *gpu.Context, c: Case, seed: u64, stats: *Stats, report: bool) !void {
    const a = c.arch;
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    var b = try Batch.init(gpa, r, c.sizes, a, c.missing, c.weighted);
    defer b.deinit(gpa);
    const g = b.graph();
    var layout = try net.Layout.init(gpa, a);
    defer layout.deinit(gpa);
    const p32 = try gpa.alloc(f32, layout.total);
    defer gpa.free(p32);
    net.initParams(a, layout, p32, seed);
    if (layout.prelu) |o| p32[o] = 0.3;
    if (layout.bn_w) |o| for (p32[o..][0..a.d_h]) |*x| {
        x.* = 0.5 + r.float(f32);
    };
    if (layout.bn_b) |o| for (p32[o..][0..a.d_h]) |*x| {
        x.* = r.float(f32) - 0.5;
    };
    const p64 = try gpa.alloc(f64, layout.total);
    defer gpa.free(p64);
    for (p64, p32) |*d, s| d.* = s;
    const tw = try gpa.alloc(f32, a.n_tasks);
    defer gpa.free(tw);
    for (tw) |*x| x.* = if (c.task_weights) 0.5 + r.float(f32) else 1;
    const dropout: ?rng.Dropout = if (a.dropout > 0) rng.Dropout.init(seed).at(5, 0) else null;
    const kind = loss_mod.Kind.forTask(a.task);
    const n_out = b.n_mols * a.nOut();

    // f64 reference and f32 CPU.
    const g64 = try gpa.alloc(f64, layout.total);
    defer gpa.free(g64);
    var out64: []f64 = undefined;
    const bn64_mean = try gpa.alloc(f64, a.d_h);
    defer gpa.free(bn64_mean);
    const bn64_var = try gpa.alloc(f64, a.d_h);
    defer gpa.free(bn64_var);
    @memset(bn64_mean, 0);
    @memset(bn64_var, 1);
    var loss64: f64 = 0;
    {
        var cache = try net.Cache(f64).init(gpa, a, 1);
        defer cache.deinit();
        const n64: net.Net(f64) = .{ .arch = a, .layout = layout, .team = null };
        var bn: net.BnState(f64) = .{ .mean = bn64_mean, .variance = bn64_var };
        const o = try n64.forward(p64, &bn, g, &cache, .{ .mode = .train, .dropout = dropout });
        out64 = try gpa.dupe(f64, o);
        const d = try gpa.alloc(f64, n_out);
        defer gpa.free(d);
        loss64 = loss_mod.compute(f64, kind, o, b.y, b.w, tw, a.n_classes, d).value();
        try n64.backward(p64, g64, g, &cache, d, .{ .mode = .train, .dropout = dropout });
    }
    defer gpa.free(out64);
    const g32 = try gpa.alloc(f32, layout.total);
    defer gpa.free(g32);
    const out32 = try gpa.alloc(f32, n_out);
    defer gpa.free(out32);
    const bn32_mean = try gpa.alloc(f32, a.d_h);
    defer gpa.free(bn32_mean);
    const bn32_var = try gpa.alloc(f32, a.d_h);
    defer gpa.free(bn32_var);
    @memset(bn32_mean, 0);
    @memset(bn32_var, 1);
    var count: usize = 0;
    var loss32: f64 = 0;
    {
        var cache = try net.Cache(f32).init(gpa, a, 1);
        defer cache.deinit();
        const n32: net.Net(f32) = .{ .arch = a, .layout = layout, .team = null };
        var bn: net.BnState(f32) = .{ .mean = bn32_mean, .variance = bn32_var };
        const o = try n32.forward(p32, &bn, g, &cache, .{ .mode = .train, .dropout = dropout });
        @memcpy(out32, o);
        const d = try gpa.alloc(f32, n_out);
        defer gpa.free(d);
        const ls = loss_mod.compute(f32, kind, o, b.y, b.w, tw, a.n_classes, d);
        count = ls.count;
        loss32 = ls.value();
        try n32.backward(p32, g32, g, &cache, d, .{ .mode = .train, .dropout = dropout });
    }

    // GPU.
    const gg = try gpa.alloc(f32, layout.total);
    defer gpa.free(gg);
    const out_g = try gpa.alloc(f32, n_out);
    defer gpa.free(out_g);
    const bng_mean = try gpa.alloc(f32, a.d_h);
    defer gpa.free(bng_mean);
    const bng_var = try gpa.alloc(f32, a.d_h);
    defer gpa.free(bng_var);
    var loss_g: f64 = 0;
    {
        var atoms: [256]usize = undefined;
        var edges: [256]usize = undefined;
        for (c.sizes, 0..) |n, i| atoms[i] = n;
        @memset(edges[0..c.sizes.len], 0);
        for (b.src) |s| edges[b.batch[s]] += 1;
        const bounds = try gpu_train.Bounds.of(gpa, atoms[0..c.sizes.len], edges[0..c.sizes.len], c.sizes.len);
        var tr = try gpu_train.Trainer.init(ctx, gpa, a, layout, bounds, 1, tw);
        defer tr.deinit();
        const ones = try gpa.alloc(f32, a.d_h);
        defer gpa.free(ones);
        const zeros = try gpa.alloc(f32, a.d_h);
        defer gpa.free(zeros);
        @memset(ones, 1);
        @memset(zeros, 0);
        try tr.setParams(p32, zeros, ones);
        try tr.upload(0, g, b.y, b.w);
        try ctx.begin();
        try tr.forward(0, .train, dropout);
        tr.loss(0, count, 0);
        try tr.backward(0);
        try ctx.commit();
        try tr.readGrad(gg);
        try ctx.readBuf(f32, out_g, tr.out, 0);
        const pp = try gpa.alloc(f32, layout.total);
        defer gpa.free(pp);
        try tr.readParams(pp, bng_mean, bng_var);
        const slots = try tr.lossSlots(1);
        loss_g = if (count > 0) @as(f64, slots[0]) / @as(f64, @floatFromInt(count)) else std.math.nan(f64);
    }

    // Compare.
    const Tensor = struct { name: []const u8, off: usize, len: usize };
    var tensors: std.ArrayList(Tensor) = .empty;
    defer tensors.deinit(gpa);
    const l = layout;
    const dh = a.d_h;
    try tensors.append(gpa, .{ .name = "W_i", .off = l.w_i, .len = dh * (a.d_v + a.d_e) });
    if (l.b_i) |o| try tensors.append(gpa, .{ .name = "b_i", .off = o, .len = dh });
    if (!a.isModern()) {
        if (a.depth > 1) try tensors.append(gpa, .{ .name = "W_h", .off = l.w_h, .len = dh * dh });
        if (l.b_h) |o| if (a.depth > 1) try tensors.append(gpa, .{ .name = "b_h", .off = o, .len = dh });
    } else {
        for (0..l.hop_norm_w.len) |s| {
            try tensors.append(gpa, .{ .name = "hop_nw", .off = l.hop_norm_w[s], .len = dh });
            try tensors.append(gpa, .{ .name = "hop_wh", .off = l.hop_wh[s], .len = dh * dh });
            try tensors.append(gpa, .{ .name = "hop_bh", .off = l.hop_bh[s], .len = dh });
            try tensors.append(gpa, .{ .name = "hop_w0", .off = l.hop_w0[s], .len = dh * dh });
            if (a.usesVn()) {
                try tensors.append(gpa, .{ .name = "vns_nw", .off = l.vn_norms_w[s], .len = dh });
                try tensors.append(gpa, .{ .name = "vns_w1", .off = l.vn_mlps_w1[s], .len = dh * dh });
                try tensors.append(gpa, .{ .name = "vns_b1", .off = l.vn_mlps_b1[s], .len = dh });
                try tensors.append(gpa, .{ .name = "vns_w2", .off = l.vn_mlps_w2[s], .len = dh * dh });
                try tensors.append(gpa, .{ .name = "vns_b2", .off = l.vn_mlps_b2[s], .len = dh });
                try tensors.append(gpa, .{ .name = "vns_te", .off = l.vn_to_edges[s], .len = dh * dh });
            }
        }
    }
    if (l.hop_logits) |o| try tensors.append(gpa, .{ .name = "hop_lg", .off = o, .len = a.depth * dh });
    if (l.vn_init) |o| try tensors.append(gpa, .{ .name = "vn_init", .off = o, .len = dh });
    if (l.vn_norm_w) |o| try tensors.append(gpa, .{ .name = "vn_nw", .off = o, .len = dh });
    if (l.vn_mlp_w1) |o| try tensors.append(gpa, .{ .name = "vn_w1", .off = o, .len = dh * dh });
    if (l.vn_mlp_b1) |o| try tensors.append(gpa, .{ .name = "vn_b1", .off = o, .len = dh });
    if (l.vn_mlp_w2) |o| try tensors.append(gpa, .{ .name = "vn_w2", .off = o, .len = dh * dh });
    if (l.vn_mlp_b2) |o| try tensors.append(gpa, .{ .name = "vn_b2", .off = o, .len = dh });
    if (l.vn_to_edge) |o| try tensors.append(gpa, .{ .name = "vn_te", .off = o, .len = dh * dh });
    if (l.out_norm_w) |o| try tensors.append(gpa, .{ .name = "out_nw", .off = o, .len = a.mpOutIn() });
    try tensors.append(gpa, .{ .name = "W_o", .off = l.w_o, .len = dh * a.mpOutIn() });
    try tensors.append(gpa, .{ .name = "b_o", .off = l.b_o, .len = dh });
    if (l.agg_ln_mean_w) |o| try tensors.append(gpa, .{ .name = "lnm_w", .off = o, .len = dh });
    if (l.agg_ln_mean_b) |o| try tensors.append(gpa, .{ .name = "lnm_b", .off = o, .len = dh });
    if (l.agg_ln_max_w) |o| try tensors.append(gpa, .{ .name = "lnx_w", .off = o, .len = dh });
    if (l.agg_ln_max_b) |o| try tensors.append(gpa, .{ .name = "lnx_b", .off = o, .len = dh });
    if (l.agg_ln_std_w) |o| try tensors.append(gpa, .{ .name = "lns_w", .off = o, .len = dh });
    if (l.agg_ln_std_b) |o| try tensors.append(gpa, .{ .name = "lns_b", .off = o, .len = dh });
    if (l.agg_ln_sum_w) |o| try tensors.append(gpa, .{ .name = "lnsu_w", .off = o, .len = dh });
    if (l.agg_ln_sum_b) |o| try tensors.append(gpa, .{ .name = "lnsu_b", .off = o, .len = dh });
    if (l.agg_gate_w1) |o| try tensors.append(gpa, .{ .name = "ga_w1", .off = o, .len = (dh / 2) * dh });
    if (l.agg_gate_b1) |o| try tensors.append(gpa, .{ .name = "ga_b1", .off = o, .len = dh / 2 });
    if (l.agg_gate_w2) |o| try tensors.append(gpa, .{ .name = "ga_w2", .off = o, .len = 4 * (dh / 2) });
    if (l.agg_gate_b2) |o| try tensors.append(gpa, .{ .name = "ga_b2", .off = o, .len = 4 });
    if (l.agg_val_w) |o| try tensors.append(gpa, .{ .name = "ga_vw", .off = o, .len = dh * dh });
    if (l.agg_val_b) |o| try tensors.append(gpa, .{ .name = "ga_vb", .off = o, .len = dh });
    if (l.agg_p_logit) |o| try tensors.append(gpa, .{ .name = "gem_p", .off = o, .len = dh });
    if (l.agg_proj_w) |o| try tensors.append(gpa, .{ .name = "agg_pw", .off = o, .len = dh * a.aggregation.pnaFeatMult() * dh });
    if (l.agg_proj_b) |o| try tensors.append(gpa, .{ .name = "agg_pb", .off = o, .len = dh });
    if (l.prelu) |o| try tensors.append(gpa, .{ .name = "prelu", .off = o, .len = 1 });
    if (l.bn_w) |o| try tensors.append(gpa, .{ .name = "bn_w", .off = o, .len = dh });
    if (l.bn_b) |o| try tensors.append(gpa, .{ .name = "bn_b", .off = o, .len = dh });
    for (l.ffn_w, l.ffn_b, l.ffn_in, l.ffn_out) |wo, bo, in, out| {
        try tensors.append(gpa, .{ .name = "ffn_w", .off = wo, .len = in * out });
        try tensors.append(gpa, .{ .name = "ffn_b", .off = bo, .len = out });
    }
    // The gradients of W_h and b_h are zero at depth 1 on every side.
    if (a.depth == 1 and !a.isModern()) for (gg[l.w_h..][0 .. dh * dh]) |x| try std.testing.expectEqual(@as(f32, 0), x);

    // On targets without CPU FMA (e.g. baseline x86_64), CPU f32 GEMM uses
    // separate mul+add while CUDA uses __fmaf_rn. A 1-ULP difference in a
    // pre-activation can flip a single piecewise-linear activation kink
    // (ReLU/LeakyReLU/PReLU) relative to CPU f32, shifting one edge's
    // gradient by ~1e-4 while outputs and loss still match to ~1e-7.
    const case_floor: f64 = if (!zp.gemm.has_fma and switch (a.activation) {
        .relu, .leaky_relu, .prelu => true,
        else => false,
    }) 5e-4 else floor_rel;

    var failed = false;
    const Check = struct {
        fn one(name: []const u8, case: []const u8, eg: anytype, ec: anytype, floor: f64, st: *Stats, rep: bool, fail: *bool) void {
            const bound = factor * ec.norm + floor;
            const ok = eg.norm <= bound and std.math.isFinite(eg.norm);
            st.count += 1;
            st.worst_ratio = @max(st.worst_ratio, eg.norm / @max(ec.norm, 1e-12));
            st.worst_gpu = @max(st.worst_gpu, eg.norm);
            st.gpu_errs.append(std.testing.allocator, eg.norm) catch {};
            st.cpu_errs.append(std.testing.allocator, ec.norm) catch {};
            if (rep or !ok) std.debug.print("{s:<28} {s:<8} gpu {e:>9.2} (max {e:>9.2})  cpu-f32 {e:>9.2} (max {e:>9.2}){s}\n", .{ case, name, eg.norm, eg.max, ec.norm, ec.max, if (ok) "" else "  FAIL" });
            if (!ok) fail.* = true;
        }
    };
    for (tensors.items) |t| {
        const ref = g64[t.off..][0..t.len];
        Check.one(t.name, c.name, relErr(f32, gg[t.off..][0..t.len], ref), relErr(f32, g32[t.off..][0..t.len], ref), case_floor, stats, report, &failed);
    }
    Check.one("outputs", c.name, relErr(f32, out_g, out64), relErr(f32, out32, out64), floor_rel, stats, report, &failed);
    if (a.batch_norm) {
        Check.one("bn_mean", c.name, relErr(f32, bng_mean, bn64_mean), relErr(f32, bn32_mean, bn64_mean), floor_rel, stats, report, &failed);
        Check.one("bn_var", c.name, relErr(f32, bng_var, bn64_var), relErr(f32, bn32_var, bn64_var), floor_rel, stats, report, &failed);
    }
    if (count > 0) {
        const el = @abs(loss_g - loss64) / @abs(loss64);
        const cl = @abs(loss32 - loss64) / @abs(loss64);
        if (report or el > factor * cl + floor_rel) std.debug.print("{s:<28} loss     gpu {e:>9.2}  cpu-f32 {e:>9.2}\n", .{ c.name, el, cl });
        if (el > factor * cl + floor_rel) failed = true;
    } else {
        // No present target: the gradient is zero everywhere.
        for (gg) |x| try std.testing.expectEqual(@as(f32, 0), x);
    }
    if (failed) return error.GpuGradientMismatch;
}

const sizes_small = [_]usize{ 3, 6, 1, 5, 2, 9, 12 };
const sizes_one = [_]usize{7};
const sizes_single_atom = [_]usize{ 1, 1, 1 };
// A realistic batch: 64 molecules of 5 to 40 atoms (W_h's gradient is a
// product with k in the thousands, split along k on the GPU).
const sizes_64 = blk: {
    var s: [64]usize = undefined;
    for (&s, 0..) |*x, i| x.* = 5 + (i * 37) % 36;
    break :blk s;
};

fn cases(buf: []Case) []Case {
    const base: net.Arch = .{ .d_v = 72, .d_e = 14, .d_h = 32, .depth = 3, .ffn_hidden = &.{24}, .task = .regression, .n_tasks = 1 };
    var n: usize = 0;
    const add = struct {
        fn f(b: []Case, i: *usize, c: Case) void {
            b[i.*] = c;
            i.* += 1;
        }
    }.f;
    add(buf, &n, .{ .name = "default", .arch = base, .sizes = &sizes_small });
    var a = base;
    a.depth = 1;
    add(buf, &n, .{ .name = "depth 1", .arch = a, .sizes = &sizes_small });
    a = base;
    a.message_bias = true;
    a.undirected = true;
    a.depth = 4;
    add(buf, &n, .{ .name = "bias undirected depth 4", .arch = a, .sizes = &sizes_small });
    a = base;
    a.aggregation = .mean;
    a.ffn_hidden = &.{ 24, 16 };
    add(buf, &n, .{ .name = "mean, 2 hidden layers", .arch = a, .sizes = &sizes_small });
    a = base;
    a.aggregation = .sum;
    a.ffn_hidden = &.{};
    add(buf, &n, .{ .name = "sum, no hidden layer", .arch = a, .sizes = &sizes_small });
    a = base;
    a.batch_norm = true;
    add(buf, &n, .{ .name = "batch norm", .arch = a, .sizes = &sizes_small });
    a = base;
    a.dropout = 0.3;
    a.ffn_hidden = &.{ 24, 20 };
    add(buf, &n, .{ .name = "dropout 0.3", .arch = a, .sizes = &sizes_small });
    inline for (.{ net.Activation{ .leaky_relu = 0.01 }, net.Activation{ .elu = 1.0 }, net.Activation.tanh, net.Activation.prelu }, .{ "leakyrelu + dropout", "elu + dropout", "tanh + dropout", "prelu + dropout" }) |act, name| {
        a = base;
        a.activation = act;
        a.dropout = 0.2;
        a.ffn_hidden = &.{ 24, 20 };
        add(buf, &n, .{ .name = name, .arch = a, .sizes = &sizes_small });
    }
    a = base;
    a.activation = .prelu;
    a.batch_norm = true;
    a.message_bias = true;
    add(buf, &n, .{ .name = "prelu + bn + bias", .arch = a, .sizes = &sizes_small });
    a = base;
    a.task = .classification;
    a.n_tasks = 3;
    add(buf, &n, .{ .name = "classification, 3 tasks", .arch = a, .sizes = &sizes_small, .missing = 0.3, .weighted = true, .task_weights = true });
    a = base;
    a.task = .multiclass;
    a.n_tasks = 2;
    a.n_classes = 4;
    add(buf, &n, .{ .name = "multiclass 2 x 4", .arch = a, .sizes = &sizes_small, .missing = 0.2, .weighted = true });
    a = base;
    a.n_tasks = 4;
    add(buf, &n, .{ .name = "regression 4 tasks, weights", .arch = a, .sizes = &sizes_small, .missing = 0.4, .weighted = true, .task_weights = true });
    add(buf, &n, .{ .name = "all targets missing", .arch = base, .sizes = &sizes_small, .missing = 1.0 });
    add(buf, &n, .{ .name = "batch of one", .arch = base, .sizes = &sizes_one });
    add(buf, &n, .{ .name = "single atoms, no bonds", .arch = base, .sizes = &sizes_single_atom });
    a = base;
    a.batch_norm = true;
    add(buf, &n, .{ .name = "bn, single atoms", .arch = a, .sizes = &sizes_single_atom });
    a = base;
    a.d_h = 300;
    a.ffn_hidden = &.{300};
    add(buf, &n, .{ .name = "d_h 300, 64 molecules", .arch = a, .sizes = &sizes_64 });
    a.dropout = 0.1;
    a.batch_norm = true;
    a.undirected = true;
    a.message_bias = true;
    add(buf, &n, .{ .name = "d_h 300, all options", .arch = a, .sizes = &sizes_64, .missing = 0.1, .weighted = true });
    a = base;
    a.d_h = 600;
    a.depth = 5;
    a.ffn_hidden = &.{ 600, 600 };
    add(buf, &n, .{ .name = "d_h 600 depth 5", .arch = a, .sizes = &sizes_64 });
    // Modern backbones, activations, and learned readouts (d_h divisible by 4 for gated_attn_sum).
    const mod_base: net.Arch = .{ .d_v = 72, .d_e = 14, .d_h = 16, .depth = 3, .ffn_hidden = &.{16}, .task = .regression, .n_tasks = 1 };
    inline for (.{ net.MpType.jk_dmpnn, .vn_dmpnn, .modern_dmpnn, .modern_novn }, .{ "jk_dmpnn", "vn_dmpnn", "modern_dmpnn", "modern_novn" }) |mt, name| {
        a = mod_base;
        a.mp_type = mt;
        a.aggregation = .mean;
        add(buf, &n, .{ .name = name, .arch = a, .sizes = &sizes_small });
    }
    inline for (.{ net.Activation.silu, .gelu, net.Activation{ .leaky_relu = 0.1 } }, .{ "dmpnn silu", "dmpnn gelu", "dmpnn leaky 0.1" }) |act, name| {
        a = mod_base;
        a.activation = act;
        add(buf, &n, .{ .name = name, .arch = a, .sizes = &sizes_small });
    }
    inline for (.{ net.Activation.silu, .gelu }, .{ "modern silu", "modern gelu" }) |act, name| {
        a = mod_base;
        a.mp_type = .modern_dmpnn;
        a.activation = act;
        add(buf, &n, .{ .name = name, .arch = a, .sizes = &sizes_small });
    }
    inline for (.{
        net.Aggregation.mean_sum,
        .pna_sum,
        .pna_log,
        .pna_dual,
        .pna_dual_smooth,
        .pna_dual_balanced,
        .gated_attn_sum,
        .gem_sum,
    }, .{
        "agg mean_sum",
        "agg pna_sum",
        "agg pna_log",
        "agg pna_dual",
        "agg pna_dual_smooth",
        "agg pna_dual_balanced",
        "agg gated_attn_sum",
        "agg gem_sum",
    }) |agg, name| {
        a = mod_base;
        a.aggregation = agg;
        add(buf, &n, .{ .name = name, .arch = a, .sizes = &sizes_small });
    }
    a = mod_base;
    a.mp_type = .modern_dmpnn;
    a.aggregation = .pna_dual_balanced;
    a.activation = .silu;
    a.dropout = 0.2;
    add(buf, &n, .{ .name = "modern+pna_bal+silu+drop", .arch = a, .sizes = &sizes_small });
    a = mod_base;
    a.mp_type = .jk_dmpnn;
    a.aggregation = .pna_log;
    a.activation = .{ .leaky_relu = 0.1 };
    add(buf, &n, .{ .name = "jk+pna_log+leaky0.1", .arch = a, .sizes = &sizes_small });
    return buf[0..n];
}

test "GPU gradients, outputs and losses against the CPU's (f64 reference)" {
    const gpa = std.testing.allocator;
    var diag: gpu.Diag = .{};
    const ctx = gpu.Context.init(gpa, &diag) catch |err| {
        if (gpu.isUnavailable(err)) return error.SkipZigTest;
        std.debug.print("{s}\n", .{diag.message()});
        return err;
    };
    defer ctx.deinit();
    const report = gpu.enabled and std.c.getenv("ZPROP_GPU_REPORT") != null;
    var buf: [64]Case = undefined;
    var stats: Stats = .{};
    defer stats.gpu_errs.deinit(gpa);
    defer stats.cpu_errs.deinit(gpa);
    for (cases(&buf)) |c| {
        for ([_]u64{ 1, 2, 3 }) |seed| {
            runCase(gpa, ctx, c, seed, &stats, report) catch |err| {
                std.debug.print("case '{s}' seed {d}: {t} {s}\n", .{ c.name, seed, err, ctx.diag.message() });
                return err;
            };
        }
    }
    if (report) {
        std.mem.sortUnstable(f64, stats.gpu_errs.items, {}, std.sort.asc(f64));
        std.mem.sortUnstable(f64, stats.cpu_errs.items, {}, std.sort.asc(f64));
        const q = struct {
            fn at(xs: []const f64, p: f64) f64 {
                return xs[@min(xs.len - 1, @as(usize, @intFromFloat(p * @as(f64, @floatFromInt(xs.len)))))];
            }
        }.at;
        std.debug.print("{d} comparisons; relative error of a tensor, median / 90% / 99% / max:\n  gpu     {e:.2} {e:.2} {e:.2} {e:.2}\n  cpu f32 {e:.2} {e:.2} {e:.2} {e:.2}\n  largest gpu / cpu ratio {d:.2}\n", .{ stats.count, q(stats.gpu_errs.items, 0.5), q(stats.gpu_errs.items, 0.9), q(stats.gpu_errs.items, 0.99), stats.gpu_errs.items[stats.gpu_errs.items.len - 1], q(stats.cpu_errs.items, 0.5), q(stats.cpu_errs.items, 0.9), q(stats.cpu_errs.items, 0.99), stats.cpu_errs.items[stats.cpu_errs.items.len - 1], stats.worst_ratio });
    }
}

fn openGpu(gpa: Allocator) !*gpu.Context {
    var diag: gpu.Diag = .{};
    return gpu.Context.init(gpa, &diag) catch |err| {
        if (gpu.isUnavailable(err)) return error.SkipZigTest;
        std.debug.print("{s}\n", .{diag.message()});
        return err;
    };
}

/// Relative difference of two vectors (as `relErr`, against f32 values).
fn relDiff(a: []const f32, b: []const f32) f64 {
    var d: f64 = 0;
    var n: f64 = 0;
    for (a, b) |x, y| {
        d += (@as(f64, x) - y) * (@as(f64, x) - y);
        n += @as(f64, y) * y;
    }
    return @sqrt(d / @max(n, 1e-300));
}

test "GPU gradient clipping and Adam against the CPU, gradients from 1e-20 to 1e30 and non-finite" {
    const gpa = std.testing.allocator;
    const ctx = try openGpu(gpa);
    defer ctx.deinit();
    // About 115,000 parameters: several reduction chunks.
    const a: net.Arch = .{ .d_v = 72, .d_e = 14, .d_h = 200, .depth = 2, .ffn_hidden = &.{}, .task = .regression, .n_tasks = 1 };
    var layout = try net.Layout.init(gpa, a);
    defer layout.deinit(gpa);
    const n = layout.total;
    const bounds: gpu_train.Bounds = .{ .atoms = 4, .edges = 4, .mols = 2 };
    var tr = try gpu_train.Trainer.init(ctx, gpa, a, layout, bounds, 1, &.{1});
    defer tr.deinit();
    const bufs = try gpa.alloc(f32, 8 * n);
    defer gpa.free(bufs);
    const g = bufs[0..n];
    const p0 = bufs[n .. 2 * n];
    const m0 = bufs[2 * n .. 3 * n];
    const v0 = bufs[3 * n .. 4 * n];
    const p_cpu = bufs[4 * n .. 5 * n];
    const m_cpu = bufs[5 * n .. 6 * n];
    const v_cpu = bufs[6 * n .. 7 * n];
    const p_gpu = bufs[7 * n .. 8 * n];
    var prng: std.Random.DefaultPrng = .init(11);
    const r = prng.random();
    const zeros: [200]f32 = @splat(0);
    const ones: [200]f32 = @splat(1);
    for ([_]f64{ 1e-20, 1, 1e20, 1e30, std.math.inf(f64), std.math.nan(f64) }) |scale| {
        for (g, p0, m0, v0) |*x, *p, *mm, *vv| {
            x.* = @floatCast(r.floatNorm(f64) * (if (std.math.isFinite(scale)) scale else 1));
            p.* = r.float(f32) - 0.5;
            mm.* = (r.float(f32) - 0.5) * 1e-3;
            vv.* = r.float(f32) * 1e-6;
        }
        if (!std.math.isFinite(scale)) g[n / 3] = @floatCast(scale);
        // CPU: clipGradients (f64 norm), then adamStep.
        const gc = try gpa.dupe(f32, g);
        defer gpa.free(gc);
        const norm_cpu = train.clipGradients(gc, 1.0);
        @memcpy(p_cpu, p0);
        @memcpy(m_cpu, m0);
        @memcpy(v_cpu, v0);
        train.adamStep(p_cpu, gc, m_cpu, v_cpu, 3, 1e-3);
        // GPU: the norm alone, then the optimizer step.
        try tr.setParams(p0, &zeros, &ones);
        try ctx.writeBufAsync(f32, tr.m1, 0, m0);
        try ctx.writeBufAsync(f32, tr.m2, 0, v0);
        try ctx.writeBufAsync(f32, tr.grad, 0, g);
        try ctx.syncUploads();
        try ctx.begin();
        tr.optimizer(3, 1e-3, 1.0);
        try ctx.commit();
        try ctx.drain();
        var nb: [4]f32 = undefined;
        try ctx.readBuf(f32, &nb, tr.norm_sq, 0);
        const norm_gpu = @sqrt(@as(f64, nb[0])) * nb[3];
        if (scale == 1) {
            // Ordinary gradients: the same bits as the unscaled f32 sum of
            // squares (the scaling is by an exact power of two).
            const plain = (gpu_train.Enc{ .ctx = ctx });
            try ctx.begin();
            plain.sum(tr.loss_slots, 0, tr.grad, n, tr.sum_parts, true, false);
            try ctx.commit();
            try ctx.drain();
            const unscaled = (try tr.lossSlots(1))[0];
            try std.testing.expectEqual(@sqrt(unscaled), @sqrt(nb[0]) * nb[3]);
        }
        try ctx.readBuf(f32, p_gpu, tr.params, 0);
        if (std.math.isFinite(scale)) {
            // f32 sums of 115,000 squares in another order: about
            // sqrt(n) * 2^-24 ~ 2e-5 relative at worst; observed far less.
            const rel = @abs(norm_gpu - norm_cpu) / norm_cpu;
            if (gpu.enabled and std.c.getenv("ZPROP_GPU_REPORT") != null)
                std.debug.print("clipping, gradients ~{e}: norm rel diff {e:.2}, weights rel diff {e:.2}\n", .{ scale, rel, relDiff(p_gpu, p_cpu) });
            try std.testing.expect(rel < 1e-5);
            // The clipping coefficient then differs by the same; Adam's
            // step is a few f32 operations per element.
            try std.testing.expect(relDiff(p_gpu, p_cpu) < 1e-6);
        } else {
            // Non-finite gradient: the same NaN elements on both sides.
            try std.testing.expectEqual(std.math.isNan(norm_cpu), std.math.isNan(norm_gpu));
            for (p_gpu, p_cpu) |x, y| try std.testing.expectEqual(std.math.isNan(y), std.math.isNan(x));
        }
    }
}

/// `steps` training steps (forward, loss, backward, clipping, Adam) on the
/// CPU from `p` (f32, the exact track's arithmetic), each on its own batch.
/// Returns the loss of every step (NaN without targets) and leaves the
/// weights in `p`, the batch-norm state in `bn`.
fn cpuSteps(gpa: Allocator, a: net.Arch, layout: net.Layout, batches: []Batch, p: []f32, bn: *net.BnState(f32), tw: []const f32, clip: ?f64, losses: []f64) !void {
    var cache = try net.Cache(f32).init(gpa, a, 1);
    defer cache.deinit();
    const nn: net.Net(f32) = .{ .arch = a, .layout = layout, .team = null };
    const grad = try gpa.alloc(f32, layout.total);
    defer gpa.free(grad);
    const m = try gpa.alloc(f32, layout.total);
    defer gpa.free(m);
    const v = try gpa.alloc(f32, layout.total);
    defer gpa.free(v);
    @memset(m, 0);
    @memset(v, 0);
    const drop = rng.Dropout.init(99);
    for (batches, losses, 0..) |*b, *ls, k| {
        const g = b.graph();
        const opt: net.Net(f32).Options = .{ .mode = .train, .dropout = if (a.dropout > 0) drop.at(k, 0) else null };
        const out = try nn.forward(p, bn, g, &cache, opt);
        const d = try gpa.alloc(f32, out.len);
        defer gpa.free(d);
        const s = loss_mod.compute(f32, loss_mod.Kind.forTask(a.task), out, b.y, b.w, tw, a.n_classes, d);
        ls.* = s.value();
        try nn.backward(p, grad, g, &cache, d, opt);
        if (clip) |c| _ = train.clipGradients(grad, c);
        train.adamStep(p, grad, m, v, k + 1, 1e-3);
    }
}

fn gpuSteps(gpa: Allocator, ctx: *gpu.Context, a: net.Arch, layout: net.Layout, batches: []Batch, p: []f32, bn_mean: []f32, bn_var: []f32, tw: []const f32, clip: ?f64, losses: []f64) !void {
    var atoms: std.ArrayList(usize) = .empty;
    defer atoms.deinit(gpa);
    var edges: std.ArrayList(usize) = .empty;
    defer edges.deinit(gpa);
    var most: usize = 1;
    for (batches) |*b| {
        most = @max(most, b.n_mols);
        // A batch as one "molecule" of its totals: the bound of a batch.
        try atoms.append(gpa, b.batch.len);
        try edges.append(gpa, b.src.len);
    }
    const bounds: gpu_train.Bounds = .{ .atoms = @max(1, std.mem.max(usize, atoms.items)), .edges = @max(1, std.mem.max(usize, edges.items)), .mols = most };
    var tr = try gpu_train.Trainer.init(ctx, gpa, a, layout, bounds, batches.len, tw);
    defer tr.deinit();
    try tr.setParams(p, bn_mean, bn_var);
    try tr.resetOptimizer();
    const drop = rng.Dropout.init(99);
    for (batches, 0..) |*b, k| {
        try ctx.drain();
        try tr.upload(0, b.graph(), b.y, b.w);
        var count: usize = 0;
        for (b.y) |y| count += @intFromBool(!std.math.isNan(y));
        try ctx.begin();
        try tr.forward(0, .train, if (a.dropout > 0) drop.at(k, 0) else null);
        tr.loss(0, count, k);
        try tr.backward(0);
        tr.optimizer(k + 1, 1e-3, clip);
        try ctx.commit();
    }
    const slots = try tr.lossSlots(batches.len);
    for (batches, losses, slots) |*bt, *ls, slot| {
        var cnt: usize = 0;
        for (bt.y) |y| cnt += @intFromBool(!std.math.isNan(y));
        ls.* = if (cnt > 0) @as(f64, slot) / @as(f64, @floatFromInt(cnt)) else std.math.nan(f64);
    }
    try tr.readParams(p, bn_mean, bn_var);
}

test "GPU training steps (Adam, clipping, batch norm, a batch without targets) against the CPU" {
    const gpa = std.testing.allocator;
    const ctx = try openGpu(gpa);
    defer ctx.deinit();
    const report = gpu.enabled and std.c.getenv("ZPROP_GPU_REPORT") != null;
    const base: net.Arch = .{ .d_v = 72, .d_e = 14, .d_h = 48, .depth = 3, .ffn_hidden = &.{32}, .task = .regression, .n_tasks = 2 };
    var bn_arch = base;
    bn_arch.batch_norm = true;
    var drop_arch = base;
    drop_arch.dropout = 0.2;
    drop_arch.activation = .prelu;
    var cls_arch = base;
    cls_arch.task = .classification;
    cls_arch.undirected = true;
    cls_arch.message_bias = true;
    const Run = struct { name: []const u8, a: net.Arch, clip: ?f64 };
    const runs = [_]Run{
        .{ .name = "default, clip 1", .a = base, .clip = 1.0 },
        .{ .name = "batch norm, clip 0.05", .a = bn_arch, .clip = 0.05 },
        .{ .name = "dropout + prelu", .a = drop_arch, .clip = null },
        .{ .name = "classification, undirected, bias", .a = cls_arch, .clip = 0.5 },
    };
    const n_steps = 6;
    for (runs) |run| {
        const a = run.a;
        var prng: std.Random.DefaultPrng = .init(5);
        const r = prng.random();
        var batches: [n_steps]Batch = undefined;
        for (&batches, 0..) |*b, k| {
            // Step 3 has no target at all (gradient 0, the step still taken).
            b.* = try Batch.init(gpa, r, &sizes_small, a, if (k == 3) 1.0 else 0.2, true);
        }
        defer for (&batches) |*b| b.deinit(gpa);
        var layout = try net.Layout.init(gpa, a);
        defer layout.deinit(gpa);
        const tw = [_]f32{ 1, 0.5 };
        const init_p = try gpa.alloc(f32, layout.total);
        defer gpa.free(init_p);
        net.initParams(a, layout, init_p, 3);
        if (layout.prelu) |o| init_p[o] = 0.25;
        // CPU, CPU from a start one ulp away (the calibration), GPU.
        const pc = try gpa.dupe(f32, init_p);
        defer gpa.free(pc);
        const pu = try gpa.dupe(f32, init_p);
        defer gpa.free(pu);
        for (pu, 0..) |*x, i| x.* = if (i % 2 == 0) std.math.nextAfter(f32, x.*, std.math.inf(f32)) else std.math.nextAfter(f32, x.*, -std.math.inf(f32));
        const pg = try gpa.dupe(f32, init_p);
        defer gpa.free(pg);
        var means: [3][48]f32 = undefined;
        var vars: [3][48]f32 = undefined;
        for (&means, &vars) |*mm, *vv| {
            @memset(mm, 0);
            @memset(vv, 1);
        }
        var lc: [n_steps]f64 = undefined;
        var lu: [n_steps]f64 = undefined;
        var lg: [n_steps]f64 = undefined;
        var bnc: net.BnState(f32) = .{ .mean = &means[0], .variance = &vars[0] };
        var bnu: net.BnState(f32) = .{ .mean = &means[1], .variance = &vars[1] };
        try cpuSteps(gpa, a, layout, &batches, pc, &bnc, &tw, run.clip, &lc);
        try cpuSteps(gpa, a, layout, &batches, pu, &bnu, &tw, run.clip, &lu);
        try gpuSteps(gpa, ctx, a, layout, &batches, pg, &means[2], &vars[2], &tw, run.clip, &lg);
        // Losses, step by step: NaN exactly where there is no target.
        for (lc, lu, lg, 0..) |c, uu, g, k| {
            try std.testing.expectEqual(std.math.isNan(c), std.math.isNan(g));
            if (std.math.isNan(c)) continue;
            const dev_g = @abs(g - c) / @abs(c);
            const dev_u = @abs(uu - c) / @abs(c);
            if (report) std.debug.print("{s:<34} step {d} loss  gpu {e:>9.2}  one-ulp cpu {e:>9.2}\n", .{ run.name, k, dev_g, dev_u });
            try std.testing.expect(dev_g <= 8 * dev_u + 1e-6);
        }
        // Weights after the steps (relative to how far they moved).
        var dg: f64 = 0;
        var du: f64 = 0;
        var moved: f64 = 0;
        for (pc, pu, pg, init_p) |c, uu, g, s0| {
            dg = @max(dg, @abs(@as(f64, g) - c));
            du = @max(du, @abs(@as(f64, uu) - c));
            moved = @max(moved, @abs(@as(f64, c) - s0));
        }
        if (report) std.debug.print("{s:<34} weights   gpu {e:>9.2}  one-ulp cpu {e:>9.2}  (of the largest move {e:.2})\n", .{ run.name, dg / moved, du / moved, moved });
        try std.testing.expect(dg / moved <= 8 * (du / moved) + 1e-5);
        if (a.batch_norm) {
            try std.testing.expect(relDiff(&means[2], &means[0]) <= 8 * relDiff(&means[1], &means[0]) + 1e-6);
            try std.testing.expect(relDiff(&vars[2], &vars[0]) <= 8 * relDiff(&vars[1], &vars[0]) + 1e-6);
        }
    }
}

const model_mod = zp.model;
const tensor = zp.tensor;

const ModelSpec = struct {
    name: []const u8,
    mp: model_mod.MessagePassing = .bond,
    d_h: usize,
    depth: usize = 3,
    bias: bool = false,
    undirected: bool = false,
    tau: enum { relu, leaky, prelu_cols, elu, tanh, selu } = .relu,
    agg: enum { mean, sum, norm, attentive } = .norm,
    bn: bool = false,
    scale: bool = false,
    hidden: []const usize = &.{},
    head: model_mod.Predictor = .regression,
    n_tasks: usize = 2,
    n_classes: usize = 0,
    /// Every function the model uses is the CPU's arithmetic on the GPU too
    /// (no exp, tanh or log on the GPU): the outputs must be the same bits.
    exact: bool = false,
};

fn randomSlice(a: Allocator, r: std.Random, n: usize, scale: f32) ![]f32 {
    const x = try a.alloc(f32, n);
    for (x) |*v| v.* = (r.float(f32) - 0.5) * 2 * scale;
    return x;
}

fn makeModel(gpa: Allocator, r: std.Random, s: ModelSpec) !model_mod.Model {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const d_v: usize = 72;
    const d_e: usize = 14;
    const lin = struct {
        fn f(al: Allocator, rr: std.Random, in: usize, out: usize, bias: bool) !tensor.Linear {
            const sc = 1 / @sqrt(@as(f32, @floatFromInt(in)));
            return tensor.Linear.init(al, in, out, try randomSlice(al, rr, in * out, sc), if (bias) try randomSlice(al, rr, out, sc) else null);
        }
    }.f;
    const act = struct {
        fn f(al: Allocator, rr: std.Random, k: @TypeOf(s.tau), width: usize) !tensor.Activation {
            return switch (k) {
                .relu => .relu,
                .leaky => .{ .leaky_relu = 0.1 },
                .prelu_cols => .{ .prelu = try randomSlice(al, rr, width, 0.5) },
                .elu => .{ .elu = 0.7 },
                .tanh => .tanh,
                .selu => .selu,
            };
        }
    }.f;
    var m: model_mod.Model = undefined;
    m.atom_mode = .v2;
    m.message_passing = s.mp;
    m.mp_type = .dmpnn;
    m.is_encoder_only = false;
    m.hop_logits = null;
    m.vn_init = null;
    m.vn_shared = null;
    m.modern_hops = &.{};
    m.out_norm = null;
    m.d_v = d_v;
    m.d_e = d_e;
    m.d_h = s.d_h;
    m.depth = s.depth;
    m.undirected = s.undirected;
    m.tau = try act(a, r, s.tau, s.d_h);
    m.W_i = try lin(a, r, if (s.mp == .bond) d_v + d_e else d_v, s.d_h, s.bias);
    m.W_h = try lin(a, r, if (s.mp == .bond) s.d_h else s.d_h + d_e, s.d_h, s.bias);
    m.W_o = try lin(a, r, d_v + s.d_h, s.d_h, true);
    m.V_scale = null;
    m.E_scale = null;
    if (s.scale) {
        m.V_scale = .{ .mean = try randomSlice(a, r, d_v, 0.3), .scale = try randomSlice(a, r, d_v, 0.1) };
        for (m.V_scale.?.scale) |*x| x.* = 1 + x.*;
        m.E_scale = .{ .mean = try randomSlice(a, r, d_e, 0.3), .scale = try randomSlice(a, r, d_e, 0.1) };
        for (m.E_scale.?.scale) |*x| x.* = 1 + x.*;
    }
    m.agg = switch (s.agg) {
        .mean => .mean,
        .sum => .sum,
        .norm => .{ .norm = 37 },
        .attentive => .{ .attentive = try lin(a, r, s.d_h, 1, true) },
    };
    m.bn = null;
    if (s.bn) {
        const al = try randomSlice(a, r, s.d_h, 1);
        for (al) |*x| x.* += 1.5;
        m.bn = .{ .alpha = al, .beta = try randomSlice(a, r, s.d_h, 0.5) };
    }
    const per = s.head.valuesPerTask(s.n_classes);
    const ffn_per: usize = switch (s.head) {
        .regression, .classification, .spectral => 1,
        .mve, .quantile, .classification_dirichlet => 2,
        .evidential => 4,
        .multiclass, .multiclass_dirichlet => s.n_classes,
    };
    _ = per;
    const ffn = try a.alloc(tensor.Linear, s.hidden.len + 1);
    var in = s.d_h;
    for (ffn, 0..) |*l, k| {
        const out = if (k < s.hidden.len) s.hidden[k] else s.n_tasks * ffn_per;
        l.* = try lin(a, r, in, out, true);
        in = out;
    }
    m.ffn = ffn;
    m.ffn_act = try act(a, r, if (s.tau == .prelu_cols) .leaky else s.tau, 1);
    m.predictor = s.head;
    m.n_tasks = s.n_tasks;
    m.n_classes = s.n_classes;
    m.spectral_activation = .softplus;
    m.out_mean = null;
    m.out_scale = null;
    if (s.head == .regression or s.head == .mve) {
        m.out_mean = try randomSlice(a, r, s.n_tasks, 2);
        m.out_scale = try randomSlice(a, r, s.n_tasks, 1);
        for (m.out_scale.?) |*x| x.* = 1.5 + x.*;
    }
    m.output_columns = null;
    m.arena = arena;
    return m;
}

test "GPU inference (gpu_model) against model.zig: odd widths, atom message passing, attentive, batch norm, no bonds" {
    const gpa = std.testing.allocator;
    const ctx = try openGpu(gpa);
    defer ctx.deinit();
    const specs = [_]ModelSpec{
        .{ .name = "d_h 7, bias, relu, norm", .d_h = 7, .bias = true, .hidden = &.{5}, .exact = true },
        .{ .name = "d_h 1, undirected, leaky, sum, bn", .d_h = 1, .undirected = true, .tau = .leaky, .agg = .sum, .bn = true, .head = .classification, .exact = false },
        .{ .name = "atom mp, d_h 65, prelu per column, mean", .mp = .atom, .d_h = 65, .bias = true, .tau = .prelu_cols, .agg = .mean, .hidden = &.{ 65, 3 }, .head = .multiclass, .n_classes = 3 },
        .{ .name = "attentive, tanh, mve, scaling", .d_h = 7, .tau = .tanh, .agg = .attentive, .head = .mve, .scale = true },
        .{ .name = "d_h 65, selu, spectral, depth 1", .d_h = 65, .depth = 1, .tau = .selu, .head = .spectral, .n_tasks = 4 },
        .{ .name = "atom mp, undirected, elu, bn, evidential", .mp = .atom, .d_h = 7, .undirected = true, .tau = .elu, .bn = true, .head = .evidential },
        .{ .name = "d_h 65, relu, bn, regression", .d_h = 65, .bn = true, .hidden = &.{ 7, 1 }, .exact = true },
    };
    const smiles = [_][]const u8{ "CCO", "c1ccccc1O", "[Na+]", "C", "CC(=O)N[C@@H](C)C(=O)O", "C#N", "OB(O)c1ccc(F)cc1", "O", "CCCCCCCCCC", "c1ccc2ccccc2c1", "C1CC1", "[NH4+].[Cl-]" };
    var graphs: [smiles.len]?zp.featurize.MolGraph = undefined;
    for (&graphs, smiles) |*g, s| g.* = try zp.featurize.fromSmiles(gpa, s, .v2, .{}, null);
    defer for (&graphs) |*g| g.*.?.deinit(gpa);
    // A batch of molecules without bonds only.
    const no_bonds = [_]?zp.featurize.MolGraph{ graphs[2], graphs[3], graphs[7] };
    var prng: std.Random.DefaultPrng = .init(21);
    const r = prng.random();
    for (specs) |spec| {
        var m = try makeModel(gpa, r, spec);
        defer m.deinit();
        var gm = try zp.gpu_model.Model.init(ctx, gpa, &m);
        defer gm.deinit();
        var runner = zp.gpu_model.Runner.init(ctx, gpa, m.d_v, m.d_e);
        defer runner.deinit();
        for ([_][]const ?zp.featurize.MolGraph{ &graphs, &no_bonds }) |gs| {
            for ([_]?i64{ null, 0, 1, -1 }) |idx| {
                const width = if (idx) |i| m.encodingSize(i) else m.outputSize();
                const cpu = try gpa.alloc(f32, gs.len * width);
                defer gpa.free(cpu);
                const gpu_out = try gpa.alloc(f32, gs.len * width);
                defer gpa.free(gpu_out);
                // CPU in batches of 4, the GPU in batches of 3.
                var ws: model_mod.Workspace = .{};
                defer ws.deinit(gpa);
                var bg = zp.featurize.BatchGraph.init(m.d_v, m.d_e);
                defer bg.deinit(gpa);
                var lo: usize = 0;
                while (lo < gs.len) : (lo += 4) {
                    const hi = @min(lo + 4, gs.len);
                    bg.clear();
                    for (gs[lo..hi]) |*g| try bg.append(gpa, &g.*.?);
                    if (idx) |i| {
                        try model_mod.encode(&m, gpa, &ws, &bg, i, cpu[lo * width .. hi * width]);
                    } else {
                        try model_mod.predict(&m, gpa, &ws, &bg, cpu[lo * width .. hi * width]);
                    }
                }
                try runner.run(&gm, gs, 3, idx, width, gpu_out);
                for (cpu, gpu_out) |c, g| {
                    // Bit-exactness requires CPU FMA to match GPU FMA
                    // (gemm.zig uses separate mul+add on baseline x86_64).
                    if (spec.exact and zp.gemm.has_fma) {
                        try std.testing.expectEqual(c, g);
                    } else {
                        // Metal's exp, tanh and log against Zig's: a few
                        // ulps per call, a few calls deep.
                        if (!(@abs(g - c) <= 1e-5 + 1e-4 * @abs(c))) {
                            std.debug.print("{s} index {?d}: cpu {e} gpu {e}\n", .{ spec.name, idx, c, g });
                            return error.GpuInferenceMismatch;
                        }
                    }
                }
            }
        }
    }
}

test "GPU Tensor Core precisions (tf32, bf16) match f64 within tolerance and are deterministic" {
    const gpa = std.testing.allocator;
    const ctx = try openGpu(gpa);
    defer ctx.deinit();
    if (!ctx.dev.hasTensorCores()) return error.SkipZigTest;

    const sizes = [_]usize{ 12, 16, 20, 14, 18, 22, 10, 15 };
    const a: net.Arch = .{
        .task = .regression,
        .n_tasks = 1,
        .d_v = 72,
        .d_e = 14,
        .d_h = 128,
        .depth = 3,
        .message_bias = true,
        .batch_norm = true,
        .dropout = 0.1,
        .ffn_hidden = &.{128},
    };
    const seed: u64 = 42;
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    var b = try Batch.init(gpa, r, &sizes, a, 0, false);
    defer b.deinit(gpa);
    const g = b.graph();
    var layout = try net.Layout.init(gpa, a);
    defer layout.deinit(gpa);
    const p32 = try gpa.alloc(f32, layout.total);
    defer gpa.free(p32);
    net.initParams(a, layout, p32, seed);
    if (layout.bn_w) |o| for (p32[o..][0..a.d_h]) |*x| {
        x.* = 0.5 + r.float(f32);
    };
    if (layout.bn_b) |o| for (p32[o..][0..a.d_h]) |*x| {
        x.* = r.float(f32) - 0.5;
    };
    const p64 = try gpa.alloc(f64, layout.total);
    defer gpa.free(p64);
    for (p64, p32) |*d, s| d.* = s;
    const tw = [_]f32{1.0};
    const dropout = rng.Dropout.init(seed).at(5, 0);
    const n_out = b.n_mols * a.nOut();

    const g64 = try gpa.alloc(f64, layout.total);
    defer gpa.free(g64);
    const bn64_mean = try gpa.alloc(f64, a.d_h);
    defer gpa.free(bn64_mean);
    const bn64_var = try gpa.alloc(f64, a.d_h);
    defer gpa.free(bn64_var);
    @memset(bn64_mean, 0);
    @memset(bn64_var, 1);
    {
        var cache = try net.Cache(f64).init(gpa, a, 1);
        defer cache.deinit();
        const n64: net.Net(f64) = .{ .arch = a, .layout = layout, .team = null };
        var bn: net.BnState(f64) = .{ .mean = bn64_mean, .variance = bn64_var };
        const o = try n64.forward(p64, &bn, g, &cache, .{ .mode = .train, .dropout = dropout });
        const d = try gpa.alloc(f64, n_out);
        defer gpa.free(d);
        _ = loss_mod.compute(f64, .mse, o, b.y, b.w, &tw, 0, d);
        try n64.backward(p64, g64, g, &cache, d, .{ .mode = .train, .dropout = dropout });
    }

    var atoms: [sizes.len]usize = undefined;
    var edges: [sizes.len]usize = undefined;
    for (sizes, 0..) |n, i| atoms[i] = n;
    @memset(&edges, 0);
    for (b.src) |s| edges[b.batch[s]] += 1;
    const bounds = try gpu_train.Bounds.of(gpa, &atoms, &edges, sizes.len);
    var tr = try gpu_train.Trainer.init(ctx, gpa, a, layout, bounds, 1, &tw);
    defer tr.deinit();
    const ones = try gpa.alloc(f32, a.d_h);
    defer gpa.free(ones);
    const zeros = try gpa.alloc(f32, a.d_h);
    defer gpa.free(zeros);
    @memset(ones, 1);
    @memset(zeros, 0);
    const gg1 = try gpa.alloc(f32, layout.total);
    defer gpa.free(gg1);
    const gg2 = try gpa.alloc(f32, layout.total);
    defer gpa.free(gg2);

    for ([_]gpu.Precision{ .tf32, .bf16 }) |prec| {
        try ctx.setPrecision(prec);
        for ([_][]f32{ gg1, gg2 }) |gg| {
            try tr.setParams(p32, zeros, ones);
            try tr.upload(0, g, b.y, b.w);
            try ctx.begin();
            try tr.forward(0, .train, dropout);
            tr.loss(0, n_out, 0);
            try tr.backward(0);
            try ctx.commit();
            try tr.readGrad(gg);
        }
        try std.testing.expectEqualSlices(f32, gg1, gg2);
        for (gg1) |x| try std.testing.expect(std.math.isFinite(x));
        const err = relErr(f32, gg1, g64).norm;
        const limit: f64 = if (prec == .tf32) 5e-3 else 1.5e-1;
        if (err > limit) {
            std.debug.print("{t}: rel err {e:.2} > {e:.2}\n", .{ prec, err, limit });
            return error.GpuGradientMismatch;
        }
    }
    try ctx.setPrecision(.fp32);
}

test "GPU inference (gpu_model): modern backbones, learned readouts, silu/gelu, and real .pt checkpoints" {
    const gpa = std.testing.allocator;
    const ctx = try openGpu(gpa);
    defer ctx.deinit();
    const io = std.testing.io;

    const smiles = [_][]const u8{
        "CCO",
        "c1ccccc1O",
        "[Na+]",
        "C",
        "CC(=O)N[C@@H](C)C(=O)O",
        "C#N",
        "OB(O)c1ccc(F)cc1",
        "c1ccc2ccccc2c1",
    };
    var graphs: [smiles.len]?zp.featurize.MolGraph = undefined;
    for (&graphs, smiles) |*g, s| g.* = try zp.featurize.fromSmiles(gpa, s, .v2, .{}, null);
    defer for (&graphs) |*g| g.*.?.deinit(gpa);

    const SynthSpec = struct {
        name: []const u8,
        arch: net.Arch,
    };
    const specs = [_]SynthSpec{
        .{ .name = "jk+pna_log+leaky0.1", .arch = .{ .d_v = 72, .d_e = 14, .d_h = 16, .depth = 3, .mp_type = .jk_dmpnn, .activation = .{ .leaky_relu = 0.1 }, .aggregation = .pna_log, .ffn_hidden = &.{16}, .task = .regression, .n_tasks = 2 } },
        .{ .name = "vn+mean_sum+relu", .arch = .{ .d_v = 72, .d_e = 14, .d_h = 16, .depth = 3, .mp_type = .vn_dmpnn, .activation = .relu, .aggregation = .mean_sum, .ffn_hidden = &.{16}, .task = .regression, .n_tasks = 1 } },
        .{ .name = "modern+pna_dual_bal+silu", .arch = .{ .d_v = 72, .d_e = 14, .d_h = 16, .depth = 3, .mp_type = .modern_dmpnn, .activation = .silu, .aggregation = .pna_dual_balanced, .ffn_hidden = &.{16}, .task = .regression, .n_tasks = 1 } },
        .{ .name = "novn+gated_attn+gelu", .arch = .{ .d_v = 72, .d_e = 14, .d_h = 16, .depth = 3, .mp_type = .modern_novn, .activation = .gelu, .aggregation = .gated_attn_sum, .ffn_hidden = &.{16}, .task = .classification, .n_tasks = 2 } },
        .{ .name = "dmpnn+pna_sum+gelu", .arch = .{ .d_v = 72, .d_e = 14, .d_h = 16, .depth = 3, .mp_type = .dmpnn, .activation = .gelu, .aggregation = .pna_sum, .ffn_hidden = &.{16}, .task = .regression, .n_tasks = 1 } },
        .{ .name = "dmpnn+pna_dual+silu", .arch = .{ .d_v = 72, .d_e = 14, .d_h = 16, .depth = 3, .mp_type = .dmpnn, .activation = .silu, .aggregation = .pna_dual, .ffn_hidden = &.{16}, .task = .regression, .n_tasks = 1 } },
        .{ .name = "dmpnn+pna_smooth+tanh", .arch = .{ .d_v = 72, .d_e = 14, .d_h = 16, .depth = 3, .mp_type = .dmpnn, .activation = .tanh, .aggregation = .pna_dual_smooth, .ffn_hidden = &.{16}, .task = .regression, .n_tasks = 1 } },
        .{ .name = "dmpnn+gem+leaky0.1", .arch = .{ .d_v = 72, .d_e = 14, .d_h = 16, .depth = 3, .mp_type = .dmpnn, .activation = .{ .leaky_relu = 0.1 }, .aggregation = .gem_sum, .ffn_hidden = &.{16}, .task = .regression, .n_tasks = 1 } },
    };

    for (specs, 0..) |sp, si| {
        const a = sp.arch;
        var layout = try net.Layout.init(gpa, a);
        defer layout.deinit(gpa);
        const params = try gpa.alloc(f32, layout.total);
        defer gpa.free(params);
        net.initParams(a, layout, params, 100 + si);
        const bn_mean = try gpa.alloc(f32, a.d_h);
        defer gpa.free(bn_mean);
        const bn_var = try gpa.alloc(f32, a.d_h);
        defer gpa.free(bn_var);
        @memset(bn_mean, 0);
        @memset(bn_var, 1);
        const tw = try gpa.alloc(f32, a.n_tasks);
        defer gpa.free(tw);
        @memset(tw, 1);
        const cols = try gpa.alloc([]const u8, a.n_tasks);
        defer gpa.free(cols);
        @memset(cols, "y");
        const out_mean = try gpa.alloc(f32, a.n_tasks);
        defer gpa.free(out_mean);
        const out_scale = try gpa.alloc(f32, a.n_tasks);
        defer gpa.free(out_scale);
        @memset(out_mean, 0.25);
        @memset(out_scale, 1.5);
        const file_bytes = try zp.writer.write(gpa, .{
            .arch = a,
            .layout = layout,
            .params = params,
            .bn_mean = if (a.batch_norm) bn_mean else null,
            .bn_var = if (a.batch_norm) bn_var else null,
            .bn_batches = 2,
            .task_weights = tw,
            .out_mean = if (a.task == .regression) out_mean else null,
            .out_scale = if (a.task == .regression) out_scale else null,
            .output_columns = cols,
            .warmup_epochs = 2,
            .init_lr = 1e-4,
            .max_lr = 1e-3,
            .final_lr = 1e-4,
        });
        defer gpa.free(file_bytes);

        var diag: model_mod.Diagnostic = .{};
        var m = model_mod.load(gpa, file_bytes, .{ .atom_mode = .v2 }, &diag) catch |err| {
            std.debug.print("{s}: load failed: {s}\n", .{ sp.name, diag.message() });
            return err;
        };
        defer m.deinit();
        var gm = try zp.gpu_model.Model.init(ctx, gpa, &m);
        defer gm.deinit();
        var runner = zp.gpu_model.Runner.init(ctx, gpa, m.d_v, m.d_e);
        defer runner.deinit();

        for ([_]?i64{ null, 0 }) |idx| {
            const width = if (idx) |i| m.encodingSize(i) else m.outputSize();
            const cpu = try gpa.alloc(f32, graphs.len * width);
            defer gpa.free(cpu);
            const gpu1 = try gpa.alloc(f32, graphs.len * width);
            defer gpa.free(gpu1);
            const gpu3 = try gpa.alloc(f32, graphs.len * width);
            defer gpa.free(gpu3);
            const gpu_all = try gpa.alloc(f32, graphs.len * width);
            defer gpa.free(gpu_all);

            var ws: model_mod.Workspace = .{};
            defer ws.deinit(gpa);
            var bg = zp.featurize.BatchGraph.init(m.d_v, m.d_e);
            defer bg.deinit(gpa);
            for (&graphs) |*g| try bg.append(gpa, &g.*.?);
            if (idx) |i| {
                try model_mod.encode(&m, gpa, &ws, &bg, i, cpu);
            } else {
                try model_mod.predict(&m, gpa, &ws, &bg, cpu);
            }
            try runner.run(&gm, &graphs, 1, idx, width, gpu1);
            try runner.run(&gm, &graphs, 3, idx, width, gpu3);
            try runner.run(&gm, &graphs, graphs.len, idx, width, gpu_all);
            try std.testing.expectEqualSlices(f32, gpu1, gpu3);
            try std.testing.expectEqualSlices(f32, gpu1, gpu_all);
            for (cpu, gpu3) |c, g| {
                if (!(@abs(g - c) <= 1e-4 + 1e-4 * @abs(c))) {
                    std.debug.print("{s} idx={?d}: cpu {e} gpu {e}\n", .{ sp.name, idx, c, g });
                    return error.GpuInferenceMismatch;
                }
            }
        }
    }

    // Real checkpoints on disk (skip each individually if not present).
    const real_paths = [_][]const u8{
        "/home/nagaet/ghq/github.com/N283T/baby-chemeleon/runs/distill-omni-v3-jkpna512-s2026/export/mp.pt",
        "/home/nagaet/ghq/github.com/N283T/baby-chemeleon/runs/exp_niche_and_featcal/Curated5_TA_0.20/mp.pt",
        "/home/nagaet/ghq/github.com/N283T/baby-chemeleon/data/benchmarks/chemeleon_mp.pt",
    };
    for (real_paths) |path| {
        const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        defer gpa.free(bytes);
        var diag: model_mod.Diagnostic = .{};
        var m = model_mod.load(gpa, bytes, .{ .atom_mode = .v2 }, &diag) catch |err| {
            std.debug.print("{s}: load failed: {s}\n", .{ path, diag.message() });
            return err;
        };
        defer m.deinit();
        var gm = try zp.gpu_model.Model.init(ctx, gpa, &m);
        defer gm.deinit();
        var runner = zp.gpu_model.Runner.init(ctx, gpa, m.d_v, m.d_e);
        defer runner.deinit();

        const width = m.encodingSize(0);
        const cpu = try gpa.alloc(f32, graphs.len * width);
        defer gpa.free(cpu);
        const gpu1 = try gpa.alloc(f32, graphs.len * width);
        defer gpa.free(gpu1);
        const gpu4 = try gpa.alloc(f32, graphs.len * width);
        defer gpa.free(gpu4);
        var ws: model_mod.Workspace = .{};
        defer ws.deinit(gpa);
        var bg = zp.featurize.BatchGraph.init(m.d_v, m.d_e);
        defer bg.deinit(gpa);
        for (&graphs) |*g| try bg.append(gpa, &g.*.?);
        try model_mod.encode(&m, gpa, &ws, &bg, 0, cpu);
        try runner.run(&gm, &graphs, 1, 0, width, gpu1);
        try runner.run(&gm, &graphs, 4, 0, width, gpu4);
        try std.testing.expectEqualSlices(f32, gpu1, gpu4);
        for (cpu, gpu4) |c, g| {
            if (!(@abs(g - c) <= 1e-4 + 1e-4 * @abs(c))) {
                std.debug.print("real {s}: cpu {e} gpu {e}\n", .{ path, c, g });
                return error.GpuInferenceMismatch;
            }
        }
    }
}

test "GPU Tensor Core precisions (tf32, bf16) modern_dmpnn + pna_dual_balanced + silu" {
    const gpa = std.testing.allocator;
    const ctx = try openGpu(gpa);
    defer ctx.deinit();
    if (!ctx.dev.hasTensorCores()) return error.SkipZigTest;

    const sizes = [_]usize{ 8, 12, 10, 14 };
    const a: net.Arch = .{
        .task = .regression,
        .n_tasks = 1,
        .d_v = 72,
        .d_e = 14,
        .d_h = 64,
        .depth = 3,
        .mp_type = .modern_dmpnn,
        .activation = .silu,
        .aggregation = .pna_dual_balanced,
        .ffn_hidden = &.{64},
    };
    const seed: u64 = 77;
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    var b = try Batch.init(gpa, r, &sizes, a, 0, false);
    defer b.deinit(gpa);
    const g = b.graph();
    var layout = try net.Layout.init(gpa, a);
    defer layout.deinit(gpa);
    const p32 = try gpa.alloc(f32, layout.total);
    defer gpa.free(p32);
    net.initParams(a, layout, p32, seed);
    const p64 = try gpa.alloc(f64, layout.total);
    defer gpa.free(p64);
    for (p64, p32) |*d, s| d.* = s;
    const tw = [_]f32{1.0};
    const n_out = b.n_mols * a.nOut();

    const g64 = try gpa.alloc(f64, layout.total);
    defer gpa.free(g64);
    const bn64_mean = try gpa.alloc(f64, a.d_h);
    defer gpa.free(bn64_mean);
    const bn64_var = try gpa.alloc(f64, a.d_h);
    defer gpa.free(bn64_var);
    @memset(bn64_mean, 0);
    @memset(bn64_var, 1);
    {
        var cache = try net.Cache(f64).init(gpa, a, 1);
        defer cache.deinit();
        const n64: net.Net(f64) = .{ .arch = a, .layout = layout, .team = null };
        var bn: net.BnState(f64) = .{ .mean = bn64_mean, .variance = bn64_var };
        const o = try n64.forward(p64, &bn, g, &cache, .{ .mode = .train, .dropout = null });
        const d = try gpa.alloc(f64, n_out);
        defer gpa.free(d);
        _ = loss_mod.compute(f64, .mse, o, b.y, b.w, &tw, 0, d);
        try n64.backward(p64, g64, g, &cache, d, .{ .mode = .train, .dropout = null });
    }

    var atoms: [sizes.len]usize = undefined;
    var edges: [sizes.len]usize = undefined;
    for (sizes, 0..) |n, i| atoms[i] = n;
    @memset(&edges, 0);
    for (b.src) |s| edges[b.batch[s]] += 1;
    const bounds = try gpu_train.Bounds.of(gpa, &atoms, &edges, sizes.len);
    var tr = try gpu_train.Trainer.init(ctx, gpa, a, layout, bounds, 1, &tw);
    defer tr.deinit();
    const ones = try gpa.alloc(f32, a.d_h);
    defer gpa.free(ones);
    const zeros = try gpa.alloc(f32, a.d_h);
    defer gpa.free(zeros);
    @memset(ones, 1);
    @memset(zeros, 0);
    const gg1 = try gpa.alloc(f32, layout.total);
    defer gpa.free(gg1);
    const gg2 = try gpa.alloc(f32, layout.total);
    defer gpa.free(gg2);

    for ([_]gpu.Precision{ .tf32, .bf16 }) |prec| {
        try ctx.setPrecision(prec);
        for ([_][]f32{ gg1, gg2 }) |gg| {
            try tr.setParams(p32, zeros, ones);
            try tr.upload(0, g, b.y, b.w);
            try ctx.begin();
            try tr.forward(0, .train, null);
            tr.loss(0, n_out, 0);
            try tr.backward(0);
            try ctx.commit();
            try tr.readGrad(gg);
        }
        try std.testing.expectEqualSlices(f32, gg1, gg2);
        for (gg1) |x| try std.testing.expect(std.math.isFinite(x));
        const err = relErr(f32, gg1, g64).norm;
        const limit: f64 = if (prec == .tf32) 1e-2 else 2.5e-1;
        if (err > limit) {
            std.debug.print("modern {t}: rel err {e:.2} > {e:.2}\n", .{ prec, err, limit });
            return error.GpuGradientMismatch;
        }
    }
}
