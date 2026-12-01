//! Training on the GPU: `net.zig`'s forward and backward passes, the
//! losses of `loss.zig`, gradient clipping and Adam, as Metal kernels
//! (`shaders/`), encoded pass by pass in the same order as the CPU code so
//! that the two can be compared tensor by tensor (`tests/gpu.zig`).
//!
//! Every buffer is allocated once, for the largest batch the data can give
//! (`Bounds`): the sum of the largest molecules, so no batch of a shuffle
//! can exceed it and nothing is reallocated while work is in flight. A
//! batch too large for the device is refused before training starts.
//!
//! Inputs are double-buffered (`inputs[0]`, `inputs[1]`): the CPU builds
//! batch k + 1 into one set while the GPU runs step k from the other. The
//! caller waits until the step that last read a set has completed before
//! it uploads into that set again (`Context.waitSeq`). Parameters,
//! gradients, optimizer state and activations are only touched by the
//! GPU between `setParams` and `readParams` (both drain the queue first).
//!
//! What differs from the CPU (the fast track): reductions run in another
//! order (column sums in 16 lanes, the loss and the gradient norm in f32
//! partial sums, weight gradients with a long k split into partial
//! products), and exp/tanh/log are Metal's. Matrix products without a
//! split, gathers, aggregation and ReLU-type activations are the CPU's
//! arithmetic. Dropout masks are the CPU's (the same counter-based hash).

const std = @import("std");
const Allocator = std.mem.Allocator;
const gpu = @import("gpu.zig");
const metal = @import("metal.zig");
const net = @import("net.zig");
const rng = @import("rng.zig");
const loss_mod = @import("loss.zig");
const Buffer = gpu.Buffer;
const Mat = gpu.Mat;

/// The largest batch the buffers hold.
pub const Bounds = struct {
    atoms: usize,
    edges: usize,
    mols: usize,

    /// The largest batch of `batch_size` molecules drawn from `atoms` and
    /// `edges` (per molecule): the sums of the largest values.
    pub fn of(gpa: Allocator, atoms: []const usize, edges: []const usize, batch_size: usize) !Bounds {
        const b = @min(batch_size, atoms.len);
        return .{ .atoms = try sumLargest(gpa, atoms, b), .edges = try sumLargest(gpa, edges, b), .mols = @max(b, 1) };
    }

    fn sumLargest(gpa: Allocator, xs: []const usize, k: usize) !usize {
        const tmp = try gpa.dupe(usize, xs);
        defer gpa.free(tmp);
        std.mem.sortUnstable(usize, tmp, {}, std.sort.desc(usize));
        var s: usize = 0;
        for (tmp[0..k]) |x| s += x;
        return @max(s, 1);
    }
};

/// One batch's graph and targets in GPU memory.
const Inputs = struct {
    V: Buffer,
    E: Buffer,
    src: Buffer,
    dst: Buffer,
    rev: Buffer,
    batch: Buffer,
    mol_start: Buffer,
    in_start: Buffer,
    in_list: Buffer,
    out_start: Buffer,
    out_list: Buffer,
    y: Buffer,
    w: Buffer,
    n_atoms: usize = 0,
    n_edges: usize = 0,
    n_mols: usize = 0,
    /// The command buffer sequence number of the last step that reads this
    /// set (0: none).
    last_use: u64 = 0,

    fn deinit(self: *Inputs) void {
        inline for (@typeInfo(Inputs).@"struct".field_names) |f| {
            if (@FieldType(Inputs, f) == Buffer) @field(self, f).deinit();
        }
    }
};

/// Activation kinds of the shaders' `act_of`.
pub const ActKind = enum(u32) { relu = 0, leaky = 1, elu = 2, tanh = 3, selu = 4, prelu_cols = 5 };

pub const ActParams = gpu.ActParams;

const ActBwdParams = extern struct {
    n: u32,
    kind: u32,
    q: f32,
    q_from_buf: u32,
    q_index: u32,
    has_mask: u32,
    acc_mode: u32,
    prelu: u32,
    src_mode: u32 = 0,
    w: u32 = 1,
    n_idx: u32 = 1,
    n_rev: u32 = 1,
};

/// Where `actBwd`'s incoming gradient comes from (the kernel's `src_mode`):
/// the output buffer itself, or computed on the fly (fused) from other
/// buffers.
const Source = union(enum) {
    in_place,
    /// `s[idx e] - h2[rev e]`.
    edge_diff: struct { s: Buffer, idx: Buffer, h2: Buffer, rev: Buffer, n_idx: usize, n_rev: usize },
    /// `s[idx e]`.
    gather: struct { s: Buffer, idx: Buffer, n_idx: usize },
    /// `(s[e] + s[rev e]) / 2`.
    undirected: struct { s: Buffer, rev: Buffer, n_rev: usize },
};

const AccMode = enum(u32) { none = 0, add = 1, set = 2 };

const RowsW = extern struct { rows: u32, w: u32, n_src: u32 };
const BuildX = extern struct { ne: u32, dv: u32, de: u32, n_atoms: u32 };
const Concat = extern struct { rows: u32, wa: u32, wb: u32 };
const Undirected = extern struct { ne: u32, w: u32 };
const GatherSum = extern struct { rows: u32, w: u32, n_list: u32, n_src: u32 };
const EdgeDiff = extern struct { ne: u32, w: u32, n_atoms: u32 };
const Agg = extern struct { n_mols: u32, w: u32, kind: u32, norm: f32, n_atoms: u32 };
const ColSum = extern struct { rows: u32, w: u32, accumulate: u32 };
const SumParts = extern struct { n: u32, chunk: u32, out_index: u32, square: u32, accumulate: u32 };
const Bn = extern struct { n: u32, w: u32, gamma_off: u32, beta_off: u32 };
const BnEval = extern struct { n: u32, w: u32, gamma_off: u32, beta_off: u32, folded: u32 };
const LossParams = extern struct { n: u32, t: u32, k: u32, kind: u32, inv_n: f32, want_grad: u32 };
const AdamParams = extern struct { n: u32, w1: f32, b2: f32, w2: f32, step_size: f32, bc2_sqrt: f32, has_clip: u32, clip: f32 };
const N1 = extern struct { n: u32, value: f32 };

/// Elements per partial sum of the reductions (the CPU's `elem_grain`).
const sum_chunk = 16384;

fn u(x: usize) u32 {
    return @intCast(x);
}

/// Encoding helpers shared with `gpu_model.zig`.
pub const Enc = struct {
    ctx: *gpu.Context,

    pub fn fill(self: Enc, b: Buffer, off: usize, n: usize, value: f32) void {
        if (n == 0) return;
        self.ctx.setBuf(b, off * 4, 0);
        self.ctx.setVal(N1{ .n = u(n), .value = value }, 1);
        self.ctx.dispatch1(.fill, n);
    }

    pub fn copy(self: Enc, dst: Buffer, dst_off: usize, src: Buffer, src_off: usize, n: usize) void {
        if (n == 0) return;
        self.ctx.setBuf(dst, dst_off * 4, 0);
        self.ctx.setBuf(src, src_off * 4, 1);
        self.ctx.setVal(N1{ .n = u(n), .value = 0 }, 2);
        self.ctx.dispatch1(.copy, n);
    }

    pub fn rows2(self: Enc, k: gpu.Kernel, w: usize, rows: usize) void {
        self.ctx.dispatch2(k, w, rows, 32, 8);
    }

    pub fn gatherRows(self: Enc, out: Buffer, src: Buffer, n_src: usize, idx: Buffer, rows: usize, w: usize) void {
        self.ctx.setBuf(out, 0, 0);
        self.ctx.setBuf(src, 0, 1);
        self.ctx.setBuf(idx, 0, 2);
        self.ctx.setVal(RowsW{ .rows = u(rows), .w = u(w), .n_src = u(n_src) }, 3);
        self.rows2(.gather_rows, w, rows);
    }

    pub fn buildX(self: Enc, x: Buffer, V: Buffer, E: Buffer, src: Buffer, ne: usize, dv: usize, de: usize, na: usize) void {
        self.ctx.setBuf(x, 0, 0);
        self.ctx.setBuf(V, 0, 1);
        self.ctx.setBuf(E, 0, 2);
        self.ctx.setBuf(src, 0, 3);
        self.ctx.setVal(BuildX{ .ne = u(ne), .dv = u(dv), .de = u(de), .n_atoms = u(na) }, 4);
        self.rows2(.build_x, dv + de, ne);
    }

    pub fn concat(self: Enc, out: Buffer, a: Buffer, b: Buffer, rows: usize, wa: usize, wb: usize) void {
        self.ctx.setBuf(out, 0, 0);
        self.ctx.setBuf(a, 0, 1);
        self.ctx.setBuf(b, 0, 2);
        self.ctx.setVal(Concat{ .rows = u(rows), .wa = u(wa), .wb = u(wb) }, 3);
        self.rows2(.concat_rows, wa + wb, rows);
    }

    pub fn undirected(self: Enc, out: Buffer, h: Buffer, rev: Buffer, ne: usize, w: usize) void {
        self.ctx.setBuf(out, 0, 0);
        self.ctx.setBuf(h, 0, 1);
        self.ctx.setBuf(rev, 0, 2);
        self.ctx.setVal(Undirected{ .ne = u(ne), .w = u(w) }, 3);
        self.rows2(.undirected_avg, w, ne);
    }

    pub fn gatherSum(self: Enc, out: Buffer, h: Buffer, n_src: usize, start: Buffer, list: Buffer, n_list: usize, rows: usize, w: usize) void {
        self.ctx.setBuf(out, 0, 0);
        self.ctx.setBuf(h, 0, 1);
        self.ctx.setBuf(start, 0, 2);
        self.ctx.setBuf(list, 0, 3);
        self.ctx.setVal(GatherSum{ .rows = u(rows), .w = u(w), .n_list = u(n_list), .n_src = u(n_src) }, 4);
        self.rows2(.gather_sum, w, rows);
    }

    pub fn edgeDiff(self: Enc, out: Buffer, s: Buffer, idx: Buffer, h: Buffer, rev: Buffer, ne: usize, w: usize, na: usize) void {
        self.ctx.setBuf(out, 0, 0);
        self.ctx.setBuf(s, 0, 1);
        self.ctx.setBuf(idx, 0, 2);
        self.ctx.setBuf(h, 0, 3);
        self.ctx.setBuf(rev, 0, 4);
        self.ctx.setVal(EdgeDiff{ .ne = u(ne), .w = u(w), .n_atoms = u(@max(na, 1)) }, 5);
        self.rows2(.edge_diff, w, ne);
    }

    pub fn aggregate(self: Enc, out: Buffer, a: Buffer, mol_start: Buffer, nm: usize, na: usize, w: usize, kind: u32, norm: f32) void {
        self.ctx.setBuf(out, 0, 0);
        self.ctx.setBuf(a, 0, 1);
        self.ctx.setBuf(mol_start, 0, 2);
        self.ctx.setVal(Agg{ .n_mols = u(nm), .w = u(w), .kind = kind, .norm = norm, .n_atoms = u(na) }, 3);
        self.rows2(.aggregate_fwd, w, nm);
    }

    /// `out = drop(act(res + x))`, `x = res + x` when `res` is given.
    pub fn act(self: Enc, out: Buffer, x: Buffer, res: ?Buffer, mask: ?Buffer, q_buf: ?Buffer, p: ActParams) void {
        if (p.n == 0) return;
        self.ctx.setBuf(out, 0, 0);
        self.ctx.setBuf(x, 0, 1);
        self.ctx.setBuf(res orelse x, 0, 2);
        self.ctx.setBuf(mask orelse x, 0, 3);
        self.ctx.setBuf(q_buf orelse x, 0, 4);
        self.ctx.setVal(p, 5);
        self.ctx.dispatch1(.act_fwd, p.n);
    }

    pub fn colsum(self: Enc, out: Buffer, out_off: usize, m: Buffer, rows: usize, w: usize, accumulate: bool) void {
        if (w == 0) return;
        self.ctx.setBuf(out, out_off * 4, 0);
        self.ctx.setBuf(m, 0, 1);
        self.ctx.setVal(ColSum{ .rows = u(rows), .w = u(w), .accumulate = @intFromBool(accumulate) }, 2);
        const e = self.ctx.encoder();
        e.setPipeline(self.ctx.pipeline(.colsum));
        e.dispatchGroups(.{ .width = (w + 31) / 32 }, .{ .width = 32, .height = 16 });
        self.ctx.dispatched(.colsum);
    }

    /// `out[out_index] = sum of in[0..n]` (of squares when `square`), in
    /// fixed chunks through `parts` (`ceil(n / sum_chunk)` floats).
    pub fn sum(self: Enc, out: Buffer, out_index: usize, in: Buffer, n: usize, parts: Buffer, square: bool, accumulate: bool) void {
        const groups = @max(1, (n + sum_chunk - 1) / sum_chunk);
        self.sumGroups(parts, 0, in, n, sum_chunk, groups, square, false);
        self.sumGroups(out, out_index, parts, groups, groups, 1, false, accumulate);
    }

    /// The gradient norm of `in` (n values) into `norm` (4 floats): [1]
    /// the largest |x|, [2] and [3] its power-of-two scale and unscale,
    /// [0] the sum of the squares of the scaled values (`norm = sqrt([0]) *
    /// [3]`); see `norm_scale` in the shaders.
    pub fn normSquared(self: Enc, norm: Buffer, in: Buffer, n: usize, parts: Buffer) void {
        const groups = @max(1, (n + sum_chunk - 1) / sum_chunk);
        self.reduce(.max_abs_partials, parts, 0, in, n, sum_chunk, groups, 0, false, null);
        self.reduce(.max_abs_partials, norm, 1, parts, groups, groups, 1, 0, false, null);
        self.ctx.setBuf(norm, 0, 0);
        self.ctx.dispatch1(.norm_scale, 1);
        self.reduce(.sum_partials, parts, 0, in, n, sum_chunk, groups, 2, false, norm);
        self.reduce(.sum_partials, norm, 0, parts, groups, groups, 1, 0, false, null);
    }

    fn sumGroups(self: Enc, out: Buffer, out_index: usize, in: Buffer, n: usize, chunk: usize, groups: usize, square: bool, accumulate: bool) void {
        self.reduce(.sum_partials, out, out_index, in, n, chunk, groups, @intFromBool(square), accumulate, null);
    }

    fn reduce(self: Enc, k: gpu.Kernel, out: Buffer, out_index: usize, in: Buffer, n: usize, chunk: usize, groups: usize, square: u32, accumulate: bool, scale: ?Buffer) void {
        self.ctx.setBuf(out, 0, 0);
        self.ctx.setBuf(in, 0, 1);
        self.ctx.setVal(SumParts{ .n = u(n), .chunk = u(@max(chunk, 1)), .out_index = u(out_index), .square = square, .accumulate = @intFromBool(accumulate) }, 2);
        if (k == .sum_partials) self.ctx.setBuf(scale orelse in, 0, 3);
        const e = self.ctx.encoder();
        e.setPipeline(self.ctx.pipeline(k));
        e.dispatchGroups(.{ .width = groups }, .{ .width = 256 });
        self.ctx.dispatched(k);
    }
};

pub fn actKind(a: net.Activation) ActKind {
    return switch (a) {
        .relu => .relu,
        .leaky_relu, .prelu => .leaky,
        .elu => .elu,
        .tanh => .tanh,
    };
}

pub const Trainer = struct {
    ctx: *gpu.Context,
    gpa: Allocator,
    arch: net.Arch,
    layout: net.Layout,
    bounds: Bounds,
    params: Buffer,
    grad: Buffer,
    m1: Buffer,
    m2: Buffer,
    bn_mean: Buffer,
    bn_var: Buffer,
    task_w: Buffer,
    inputs: [2]Inputs,
    // forward
    x: Buffer,
    h0: Buffer,
    h_in: []Buffer,
    msg: []Buffer,
    z: []Buffer,
    h: []Buffer,
    drop_h: []Buffer,
    s_atoms: Buffer,
    cm: Buffer,
    a_pre: Buffer,
    a_out: Buffer,
    drop_a: Buffer,
    g: Buffer,
    bn_xhat: Buffer,
    bn_inv: Buffer,
    gn: Buffer,
    f_in: []Buffer,
    f_pre: []Buffer,
    drop_f: []Buffer,
    out: Buffer,
    // backward
    d_a: Buffer,
    d_b: Buffer,
    d_atoms: Buffer,
    d_h0: Buffer,
    d_e1: Buffer,
    d_e2: Buffer,
    d_mv: Buffer,
    parts: Buffer,
    sum_parts: Buffer,
    prelu_slots: Buffer,
    loss_parts: Buffer,
    /// Per step of an epoch: the loss total of the step.
    loss_slots: Buffer,
    norm_sq: Buffer,
    /// Validation outputs (n_val x nOut).
    eval_out: ?Buffer = null,

    const Self = @This();

    /// Allocates everything for batches up to `bounds` and `steps` loss
    /// slots per epoch. Refuses (with a message in `ctx.diag`) a model or
    /// batch too large for the device.
    pub fn init(ctx: *gpu.Context, gpa: Allocator, arch: net.Arch, layout: net.Layout, bounds: Bounds, steps: usize, task_weights: []const f32) !Self {
        const a = arch;
        const ne = bounds.edges;
        const na = bounds.atoms;
        const nm = bounds.mols;
        const dh = a.d_h;
        // Refuse early, with the total, what cannot fit.
        var widest_ffn: usize = dh;
        for (a.ffn_hidden) |w| widest_ffn = @max(widest_ffn, w);
        widest_ffn = @max(widest_ffn, a.nOut());
        // Every array (and so every count passed to a kernel) within 32-bit
        // indices.
        try gpu.checkIndexable(&ctx.diag, &.{
            .{ .name = "the edge states (edges x d_h)", .factors = &.{ ne, @max(dh, a.d_v + a.d_e) } },
            .{ .name = "the atom states (atoms x (d_v + d_h))", .factors = &.{ na, a.d_v + dh } },
            .{ .name = "the molecule states (molecules x FFN width)", .factors = &.{ nm, @max(widest_ffn, a.n_tasks) } },
            .{ .name = "the parameters", .factors = &.{layout.total} },
        }, "--batch-size (or --message-hidden-dim)");
        const per_depth_bufs: usize = 2 + @as(usize, @intFromBool(a.undirected)) + @as(usize, @intFromBool(a.dropout > 0)) + @as(usize, @intFromBool(a.activation != .relu));
        const per_edge = (a.d_v + a.d_e) + dh * (6 + per_depth_bufs * a.depth);
        const per_atom = (a.d_v + dh) + dh * 6;
        const per_mol = widest_ffn * (4 + 3 * (a.ffn_hidden.len + 1)) + a.n_tasks * 4;
        const total_bytes = 4 * (ne * per_edge + na * per_atom + nm * per_mol + 4 * layout.total);
        if (total_bytes > ctx.dev.working_set) {
            ctx.diag.set("the GPU buffers for batches of up to {d} atoms and {d} bonds (d_h {d}, depth {d}) need about {d} MB, more than the {d} MB the GPU recommends for one process; use a smaller batch size", .{ na, ne / 2, dh, a.depth, total_bytes >> 20, ctx.dev.working_set >> 20 });
            return error.GpuOutOfMemory;
        }

        var self: Self = undefined;
        self.ctx = ctx;
        self.gpa = gpa;
        self.arch = arch;
        self.layout = layout;
        self.bounds = bounds;
        self.eval_out = null;
        var made: std.ArrayList(Buffer) = .empty;
        defer made.deinit(gpa);
        errdefer for (made.items) |b| b.deinit();
        // The per-depth and per-layer lists (their buffers are in `made`).
        inline for (.{ "h_in", "msg", "z", "h", "drop_h", "f_in", "f_pre", "drop_f" }) |f| @field(self, f) = &.{};
        errdefer inline for (.{ "h_in", "msg", "z", "h", "drop_h", "f_in", "f_pre", "drop_f" }) |f| gpa.free(@field(self, f));
        const B = struct {
            fn mk(c: *gpu.Context, list: *std.ArrayList(Buffer), g: Allocator, comptime T: type, n: usize) !Buffer {
                const b = try c.buffer(T, @max(n, 1));
                list.append(g, b) catch {
                    b.deinit();
                    return error.OutOfMemory;
                };
                return b;
            }
        };
        const mk = B.mk;
        const L = layout.total;
        self.params = try mk(ctx, &made, gpa, f32, L);
        self.grad = try mk(ctx, &made, gpa, f32, L);
        self.m1 = try mk(ctx, &made, gpa, f32, L);
        self.m2 = try mk(ctx, &made, gpa, f32, L);
        self.bn_mean = try mk(ctx, &made, gpa, f32, dh);
        self.bn_var = try mk(ctx, &made, gpa, f32, dh);
        self.task_w = try mk(ctx, &made, gpa, f32, task_weights.len);
        @memcpy(self.task_w.slice(f32)[0..task_weights.len], task_weights);
        for (&self.inputs) |*in| {
            in.* = .{
                .V = try mk(ctx, &made, gpa, f32, na * a.d_v),
                .E = try mk(ctx, &made, gpa, f32, ne * a.d_e),
                .src = try mk(ctx, &made, gpa, u32, ne),
                .dst = try mk(ctx, &made, gpa, u32, ne),
                .rev = try mk(ctx, &made, gpa, u32, ne),
                .batch = try mk(ctx, &made, gpa, u32, na),
                .mol_start = try mk(ctx, &made, gpa, u32, nm + 1),
                .in_start = try mk(ctx, &made, gpa, u32, na + 1),
                .in_list = try mk(ctx, &made, gpa, u32, ne),
                .out_start = try mk(ctx, &made, gpa, u32, na + 1),
                .out_list = try mk(ctx, &made, gpa, u32, ne),
                .y = try mk(ctx, &made, gpa, f32, nm * a.n_tasks),
                .w = try mk(ctx, &made, gpa, f32, nm),
            };
        }
        self.x = try mk(ctx, &made, gpa, f32, ne * (a.d_v + a.d_e));
        self.h0 = try mk(ctx, &made, gpa, f32, ne * dh);
        const per_depth = struct {
            fn alloc(c: *gpu.Context, list: *std.ArrayList(Buffer), g: Allocator, n_bufs: usize, n: usize, want: bool) ![]Buffer {
                const out = try g.alloc(Buffer, n_bufs);
                errdefer g.free(out);
                for (out) |*b| b.* = try mk(c, list, g, f32, if (want) n else 1);
                return out;
            }
        }.alloc;
        // Unused depth slots (step 0 of h_in, msg, z, drop_h) get one
        // float each, as do the undirected and dropout buffers when off.
        const drop = a.dropout > 0;
        self.h_in = try per_depth(ctx, &made, gpa, a.depth, ne * dh, a.undirected);
        self.msg = try per_depth(ctx, &made, gpa, a.depth, ne * dh, true);
        // ReLU's backward pass does not read z (see `forward`): one buffer
        // serves every depth.
        if (a.activation == .relu) {
            self.z = try gpa.alloc(Buffer, a.depth);
            const shared = try mk(ctx, &made, gpa, f32, ne * dh);
            @memset(self.z, shared);
        } else {
            self.z = try per_depth(ctx, &made, gpa, a.depth, ne * dh, true);
        }
        self.h = try per_depth(ctx, &made, gpa, a.depth, ne * dh, true);
        self.drop_h = try per_depth(ctx, &made, gpa, a.depth, ne * dh, drop);
        self.s_atoms = try mk(ctx, &made, gpa, f32, na * dh);
        self.cm = try mk(ctx, &made, gpa, f32, na * (a.d_v + dh));
        self.a_pre = try mk(ctx, &made, gpa, f32, na * dh);
        self.a_out = try mk(ctx, &made, gpa, f32, na * dh);
        self.drop_a = try mk(ctx, &made, gpa, f32, if (drop) na * dh else 1);
        self.g = try mk(ctx, &made, gpa, f32, nm * dh);
        self.bn_xhat = try mk(ctx, &made, gpa, f32, if (a.batch_norm) nm * dh else 1);
        self.bn_inv = try mk(ctx, &made, gpa, f32, dh);
        self.gn = try mk(ctx, &made, gpa, f32, if (a.batch_norm) nm * dh else 1);
        const n_layers = a.ffn_hidden.len + 1;
        self.f_in = try per_depth(ctx, &made, gpa, n_layers, nm * widest_ffn, true);
        self.f_pre = try per_depth(ctx, &made, gpa, n_layers, nm * widest_ffn, true);
        self.drop_f = try per_depth(ctx, &made, gpa, n_layers, nm * widest_ffn, drop);
        self.out = try mk(ctx, &made, gpa, f32, nm * a.nOut());
        self.d_a = try mk(ctx, &made, gpa, f32, nm * widest_ffn);
        self.d_b = try mk(ctx, &made, gpa, f32, nm * widest_ffn);
        self.d_atoms = try mk(ctx, &made, gpa, f32, na * dh);
        self.d_h0 = try mk(ctx, &made, gpa, f32, ne * dh);
        self.d_e1 = try mk(ctx, &made, gpa, f32, ne * dh);
        self.d_e2 = try mk(ctx, &made, gpa, f32, ne * dh);
        self.d_mv = try mk(ctx, &made, gpa, f32, na * dh);
        const is_prelu = a.activation == .prelu;
        self.parts = try mk(ctx, &made, gpa, f32, if (is_prelu) @max(@max(ne, na) * dh, nm * widest_ffn) else 1);
        const max_n = @max(@max(@max(ne, na) * dh, L), nm * widest_ffn);
        self.sum_parts = try mk(ctx, &made, gpa, f32, (max_n + sum_chunk - 1) / sum_chunk + 1);
        self.prelu_slots = try mk(ctx, &made, gpa, f32, a.depth + n_layers + 2);
        self.loss_parts = try mk(ctx, &made, gpa, f32, nm * a.n_tasks);
        self.loss_slots = try mk(ctx, &made, gpa, f32, @max(steps, 1));
        self.norm_sq = try mk(ctx, &made, gpa, f32, 4);
        made.clearRetainingCapacity();
        return self;
    }

    pub fn deinit(self: *Self) void {
        self.ctx.abandon();
        self.ctx.drain() catch {};
        inline for (@typeInfo(Self).@"struct".field_names) |f| {
            const F = @FieldType(Self, f);
            if (F == Buffer) @field(self, f).deinit();
            if (F == ?Buffer) if (@field(self, f)) |b| b.deinit();
            if (F == []Buffer) {
                const list = @field(self, f);
                // z: one shared buffer with ReLU.
                const n = if (comptime std.mem.eql(u8, f, "z")) (if (self.arch.activation == .relu) @min(list.len, 1) else list.len) else list.len;
                for (list[0..n]) |b| b.deinit();
                self.gpa.free(list);
            }
        }
        for (&self.inputs) |*in| in.deinit();
    }

    fn enc(self: *const Self) Enc {
        return .{ .ctx = self.ctx };
    }

    // --- host transfers (each drains the queue first) ----------------------

    pub fn setParams(self: *Self, params: []const f32, bn_mean: []const f32, bn_var: []const f32) !void {
        try self.ctx.drain();
        @memcpy(self.params.slice(f32)[0..params.len], params);
        @memcpy(self.bn_mean.slice(f32)[0..bn_mean.len], bn_mean);
        @memcpy(self.bn_var.slice(f32)[0..bn_var.len], bn_var);
    }

    pub fn resetOptimizer(self: *Self) !void {
        try self.ctx.drain();
        @memset(self.m1.slice(f32)[0..self.layout.total], 0);
        @memset(self.m2.slice(f32)[0..self.layout.total], 0);
    }

    pub fn readParams(self: *Self, params: []f32, bn_mean: []f32, bn_var: []f32) !void {
        try self.ctx.drain();
        @memcpy(params, self.params.slice(f32)[0..params.len]);
        @memcpy(bn_mean, self.bn_mean.slice(f32)[0..bn_mean.len]);
        @memcpy(bn_var, self.bn_var.slice(f32)[0..bn_var.len]);
    }

    pub fn readGrad(self: *Self, grad: []f32) !void {
        try self.ctx.drain();
        @memcpy(grad, self.grad.slice(f32)[0..grad.len]);
    }

    /// The loss totals of steps `0..n` of the epoch (after a drain).
    pub fn lossSlots(self: *Self, n: usize) ![]const f32 {
        try self.ctx.drain();
        return self.loss_slots.slice(f32)[0..n];
    }

    /// Copies a batch into input set `set`. The caller has made sure that
    /// no step in flight reads that set (`inputs[set].last_use`).
    pub fn upload(self: *Self, set: usize, g: net.Graph, y: []const f32, w: []const f32) !void {
        const in = &self.inputs[set];
        if (g.n_atoms > self.bounds.atoms or g.n_edges > self.bounds.edges or g.n_mols > self.bounds.mols) {
            self.ctx.diag.set("internal error: a batch of {d} atoms, {d} edges and {d} molecules exceeds the GPU buffers ({d}, {d}, {d})", .{ g.n_atoms, g.n_edges, g.n_mols, self.bounds.atoms, self.bounds.edges, self.bounds.mols });
            return error.GpuOutOfMemory;
        }
        std.debug.assert(self.ctx.inflightSeq(in.last_use) == false);
        const a = self.arch;
        @memcpy(in.V.slice(f32)[0 .. g.n_atoms * a.d_v], g.V[0 .. g.n_atoms * a.d_v]);
        @memcpy(in.E.slice(f32)[0 .. g.n_edges * a.d_e], g.E[0 .. g.n_edges * a.d_e]);
        @memcpy(in.src.slice(u32)[0..g.n_edges], g.src);
        @memcpy(in.dst.slice(u32)[0..g.n_edges], g.dst);
        @memcpy(in.rev.slice(u32)[0..g.n_edges], g.rev);
        @memcpy(in.mol_start.slice(u32)[0 .. g.n_mols + 1], g.mol_start);
        @memcpy(in.in_start.slice(u32)[0 .. g.n_atoms + 1], g.in_start);
        @memcpy(in.in_list.slice(u32)[0..g.n_edges], g.in_list);
        @memcpy(in.out_start.slice(u32)[0 .. g.n_atoms + 1], g.out_start);
        @memcpy(in.out_list.slice(u32)[0..g.n_edges], g.out_list);
        // The molecule of every atom (for the aggregation's backward pass).
        const batch = in.batch.slice(u32);
        for (0..g.n_mols) |m| @memset(batch[g.mol_start[m]..g.mol_start[m + 1]], @intCast(m));
        @memcpy(in.y.slice(f32)[0..y.len], y);
        @memcpy(in.w.slice(f32)[0..w.len], w);
        in.n_atoms = g.n_atoms;
        in.n_edges = g.n_edges;
        in.n_mols = g.n_mols;
    }

    // --- forward ---------------------------------------------------------

    fn actParams(self: *const Self, n: usize) ActParams {
        const a = self.arch;
        return .{
            .n = u(n),
            .kind = @backingInt(actKind(a.activation)),
            .q = switch (a.activation) {
                .leaky_relu => |s| s,
                .elu => |al| al,
                else => 0,
            },
            .q_from_buf = @intFromBool(a.activation == .prelu),
            .q_index = if (self.layout.prelu) |o| u(o) else 0,
            .cols = 1,
            .has_res = 0,
            .has_drop = 0,
            .rate = a.dropout,
            .key_lo = 0,
            .key_hi = 0,
        };
    }

    fn withDrop(p: ActParams, d: rng.Dropout) ActParams {
        var q = p;
        q.has_drop = 1;
        q.key_lo = @truncate(d.key);
        q.key_hi = @truncate(d.key >> 32);
        return q;
    }

    fn wm(self: *const Self, off: usize, rows: usize, cols: usize) Mat {
        return .of(self.params, off, rows, cols);
    }

    fn wT(self: *const Self, off: usize, rows: usize, cols: usize) Mat {
        return .transposeOf(self.params, off, rows, cols);
    }

    fn biasVec(self: *const Self, off: ?usize) ?gpu.Vec {
        return if (off) |o| .{ .buf = self.params, .off = o } else null;
    }

    /// Encodes the forward pass over input set `set` (training mode:
    /// dropout from `dropout`, batch statistics; evaluation: running
    /// statistics). The output is `self.out` (n_mols x nOut).
    pub fn forward(self: *Self, set: usize, mode: net.Mode, dropout: ?rng.Dropout) !void {
        const a = self.arch;
        const l = self.layout;
        const in = &self.inputs[set];
        const ne = in.n_edges;
        const na = in.n_atoms;
        const nm = in.n_mols;
        const dh = a.d_h;
        const dvde = a.d_v + a.d_e;
        const e = self.enc();
        const ctx = self.ctx;
        const drop = mode == .train and a.dropout > 0;
        const ap = self.actParams(ne * dh);

        e.buildX(self.x, in.V, in.E, in.src, ne, a.d_v, a.d_e, na);
        // H_0 = W_i x, and H = tau(H_0) in the product's epilogue.
        try ctx.gemmAct(.of(self.h0, 0, ne, dh), .of(self.x, 0, ne, dvde), self.wT(l.w_i, dh, dvde), if (l.b_i != null) .bias else .zero, self.biasVec(l.b_i), true, .{ .out = self.h[0], .q_buf = self.params, .params = ap });
        var hcur = self.h[0];
        for (1..a.depth) |t| {
            var hin = hcur;
            if (a.undirected) {
                hin = self.h_in[t];
                e.undirected(hin, hcur, in.rev, ne, dh);
            }
            e.gatherSum(self.s_atoms, hin, ne, in.in_start, in.in_list, ne, na, dh);
            e.edgeDiff(self.msg[t], self.s_atoms, in.src, hin, in.rev, ne, dh, na);
            // Z = H_0 + W_h M, H = drop(tau(Z)) in the product's epilogue.
            var p = ap;
            p.has_res = 1;
            // ReLU: the backward pass takes the sign from h, so z need not
            // be stored.
            p.write_x = @intFromBool(a.activation != .relu);
            if (drop) p = withDrop(p, dropout.?.at(0, 1 + t));
            try ctx.gemmAct(.of(self.z[t], 0, ne, dh), .of(self.msg[t], 0, ne, dh), self.wT(l.w_h, dh, dh), if (l.b_h != null) .bias else .zero, self.biasVec(l.b_h), true, .{ .out = self.h[t], .res = self.h0, .mask = if (drop) self.drop_h[t] else null, .q_buf = self.params, .params = p });
            hcur = self.h[t];
        }
        // Readout.
        e.gatherSum(self.s_atoms, hcur, ne, in.in_start, in.in_list, ne, na, dh);
        e.concat(self.cm, in.V, self.s_atoms, na, a.d_v, dh);
        {
            var p = self.actParams(na * dh);
            if (drop) p = withDrop(p, dropout.?.at(0, 100));
            // ReLU's backward pass reads a_out for the sign.
            p.write_x = @intFromBool(a.activation != .relu);
            try ctx.gemmAct(.of(self.a_pre, 0, na, dh), .of(self.cm, 0, na, a.d_v + dh), self.wT(l.w_o, dh, a.d_v + dh), .bias, .{ .buf = self.params, .off = l.b_o }, true, .{ .out = self.a_out, .mask = if (drop) self.drop_a else null, .q_buf = self.params, .params = p });
        }
        const agg_kind: u32 = switch (a.aggregation) {
            .mean => 0,
            .sum => 1,
            .norm => 2,
        };
        e.aggregate(self.g, self.a_out, in.mol_start, nm, na, dh, agg_kind, a.aggregation_norm);
        var fin = self.g;
        if (a.batch_norm) {
            fin = self.gn;
            const go = u(l.bn_w.?);
            const bo = u(l.bn_b.?);
            if (mode == .train) {
                if (nm < 2) {
                    ctx.diag.set("batch norm needs at least two molecules in a training batch", .{});
                    return error.BatchNormNeedsTwo;
                }
                ctx.setBuf(self.g, 0, 0);
                ctx.setBuf(self.gn, 0, 1);
                ctx.setBuf(self.bn_xhat, 0, 2);
                ctx.setBuf(self.bn_inv, 0, 3);
                ctx.setBuf(self.bn_mean, 0, 4);
                ctx.setBuf(self.bn_var, 0, 5);
                ctx.setBuf(self.params, 0, 6);
                ctx.setVal(Bn{ .n = u(nm), .w = u(dh), .gamma_off = go, .beta_off = bo }, 7);
                ctx.dispatch1(.bn_train, dh);
            } else {
                ctx.setBuf(self.g, 0, 0);
                ctx.setBuf(self.gn, 0, 1);
                ctx.setBuf(self.bn_mean, 0, 2);
                ctx.setBuf(self.bn_var, 0, 3);
                ctx.setBuf(self.params, 0, 4);
                ctx.setVal(BnEval{ .n = u(nm), .w = u(dh), .gamma_off = go, .beta_off = bo, .folded = 0 }, 5);
                e.rows2(.bn_eval, dh, nm);
            }
        }
        // FFN.
        const n_layers = a.ffn_hidden.len + 1;
        var cur = fin;
        for (0..n_layers) |k| {
            const in_w = l.ffn_in[k];
            const out_w = l.ffn_out[k];
            const input = if (k > 0) self.f_in[k] else cur;
            const y = if (k + 1 == n_layers) self.out else self.f_pre[k];
            const wt = self.wT(l.ffn_w[k], out_w, in_w);
            const bias: gpu.Vec = .{ .buf = self.params, .off = l.ffn_b[k] };
            if (k + 1 < n_layers) {
                // The next layer's input, drop(tau(y)), in the epilogue.
                var p = self.actParams(nm * out_w);
                if (drop) p = withDrop(p, dropout.?.at(0, 200 + k + 1));
                try ctx.gemmAct(.of(y, 0, nm, out_w), .of(input, 0, nm, in_w), wt, .bias, bias, true, .{ .out = self.f_in[k + 1], .mask = if (drop) self.drop_f[k + 1] else null, .q_buf = self.params, .params = p });
            } else {
                try ctx.gemm(.of(y, 0, nm, out_w), .of(input, 0, nm, in_w), wt, .bias, bias);
            }
            cur = y;
        }
    }

    // --- loss --------------------------------------------------------------

    /// The loss of `self.out` against the set's targets: its total into
    /// `loss_slots[slot]`, its gradient (scaled by 1 / `count`) into `d_a`.
    pub fn loss(self: *Self, set: usize, count: usize, slot: usize) void {
        const a = self.arch;
        const in = &self.inputs[set];
        const ctx = self.ctx;
        const kind: u32 = switch (a.task) {
            .regression => 0,
            .classification => 1,
            .multiclass => 2,
        };
        const inv_n: f32 = if (count > 0) 1 / @as(f32, @floatFromInt(count)) else 0;
        ctx.setBuf(self.out, 0, 0);
        ctx.setBuf(in.y, 0, 1);
        ctx.setBuf(in.w, 0, 2);
        ctx.setBuf(self.task_w, 0, 3);
        ctx.setBuf(self.d_a, 0, 4);
        ctx.setBuf(self.loss_parts, 0, 5);
        ctx.setVal(LossParams{ .n = u(in.n_mols), .t = u(a.n_tasks), .k = u(@max(a.n_classes, 1)), .kind = kind, .inv_n = inv_n, .want_grad = 1 }, 6);
        ctx.dispatch1(.loss_fwd, in.n_mols * a.n_tasks);
        self.enc().sum(self.loss_slots, slot, self.loss_parts, in.n_mols * a.n_tasks, self.sum_parts, false, false);
    }

    // --- backward ----------------------------------------------------------

    /// The activation's backward pass into `d` (`n` values, rows of `w`),
    /// its incoming gradient from `src`, its residual share into `acc`.
    fn actBwd(self: *Self, d: Buffer, src: Source, pre: Buffer, post: Buffer, mask: ?Buffer, acc: ?Buffer, acc_mode: AccMode, n: usize, w: usize, prelu_slot: *usize) void {
        if (n == 0) return;
        const a = self.arch;
        const ctx = self.ctx;
        const is_prelu = a.activation == .prelu;
        var p: ActBwdParams = .{
            .n = u(n),
            .kind = @backingInt(actKind(a.activation)),
            .q = switch (a.activation) {
                .leaky_relu => |sl| sl,
                .elu => |al| al,
                else => 0,
            },
            .q_from_buf = @intFromBool(is_prelu),
            .q_index = if (self.layout.prelu) |o| u(o) else 0,
            .has_mask = @intFromBool(mask != null),
            .acc_mode = if (acc != null) @backingInt(acc_mode) else 0,
            .prelu = @intFromBool(is_prelu),
            .w = u(@max(w, 1)),
        };
        var s_buf = d;
        var idx = d;
        var h2 = d;
        var rev = d;
        switch (src) {
            .in_place => {},
            .edge_diff => |x| {
                p.src_mode = 1;
                s_buf = x.s;
                idx = x.idx;
                h2 = x.h2;
                rev = x.rev;
                p.n_idx = u(@max(x.n_idx, 1));
                p.n_rev = u(@max(x.n_rev, 1));
            },
            .gather => |x| {
                p.src_mode = 2;
                s_buf = x.s;
                idx = x.idx;
                p.n_idx = u(@max(x.n_idx, 1));
            },
            .undirected => |x| {
                p.src_mode = 3;
                s_buf = x.s;
                rev = x.rev;
                p.n_rev = u(@max(x.n_rev, 1));
            },
        }
        ctx.setBuf(d, 0, 0);
        ctx.setBuf(pre, 0, 1);
        ctx.setBuf(post, 0, 2);
        ctx.setBuf(mask orelse d, 0, 3);
        ctx.setBuf(acc orelse d, 0, 4);
        ctx.setBuf(self.parts, 0, 5);
        ctx.setBuf(self.params, 0, 6);
        ctx.setVal(p, 7);
        ctx.setBuf(s_buf, 0, 8);
        ctx.setBuf(idx, 0, 9);
        ctx.setBuf(h2, 0, 10);
        ctx.setBuf(rev, 0, 11);
        ctx.dispatch1(.act_bwd, n);
        if (is_prelu) {
            self.enc().sum(self.prelu_slots, prelu_slot.*, self.parts, n, self.sum_parts, false, false);
            prelu_slot.* += 1;
        }
    }

    /// Encodes the backward pass of the last `forward` (training mode) over
    /// the same set, from `d_out` in `self.d_a`, into `self.grad`.
    pub fn backward(self: *Self, set: usize) !void {
        const a = self.arch;
        const l = self.layout;
        const in = &self.inputs[set];
        const ne = in.n_edges;
        const na = in.n_atoms;
        const nm = in.n_mols;
        const dh = a.d_h;
        const dvde = a.d_v + a.d_e;
        const e = self.enc();
        const ctx = self.ctx;
        const drop = a.dropout > 0;
        var prelu_slot: usize = 0;
        // Every gradient is written by its first writer (W_h's and b_h's by
        // the last message passing step, which starts from zero); with depth
        // 1 nothing writes them.
        if (a.depth == 1) {
            e.fill(self.grad, l.w_h, dh * dh, 0);
            if (l.b_h) |o| e.fill(self.grad, o, dh, 0);
        }

        const n_layers = a.ffn_hidden.len + 1;
        var dy = self.d_a;
        var k = n_layers;
        while (k > 0) {
            k -= 1;
            const in_w = l.ffn_in[k];
            const out_w = l.ffn_out[k];
            const input = if (k > 0) self.f_in[k] else if (a.batch_norm) self.gn else self.g;
            try ctx.gemm(.of(self.grad, l.ffn_w[k], out_w, in_w), .transposeOf(dy, 0, nm, out_w), .of(input, 0, nm, in_w), .zero, null);
            e.colsum(self.grad, l.ffn_b[k], dy, nm, out_w, false);
            const dx = if (dy.obj == self.d_a.obj) self.d_b else self.d_a;
            try ctx.gemm(.of(dx, 0, nm, in_w), .of(dy, 0, nm, out_w), self.wm(l.ffn_w[k], out_w, in_w), .zero, null);
            if (k > 0) self.actBwd(dx, .in_place, self.f_pre[k - 1], self.f_in[k], if (drop) self.drop_f[k] else null, null, .none, nm * in_w, in_w, &prelu_slot);
            dy = dx;
        }
        var dg = dy;
        if (a.batch_norm) {
            dg = if (dy.obj == self.d_a.obj) self.d_b else self.d_a;
            ctx.setBuf(dy, 0, 0);
            ctx.setBuf(dg, 0, 1);
            ctx.setBuf(self.bn_xhat, 0, 2);
            ctx.setBuf(self.bn_inv, 0, 3);
            ctx.setBuf(self.params, 0, 4);
            ctx.setBuf(self.grad, 0, 5);
            ctx.setVal(Bn{ .n = u(nm), .w = u(dh), .gamma_off = u(l.bn_w.?), .beta_off = u(l.bn_b.?) }, 6);
            ctx.dispatch1(.bn_bwd, dh);
        }
        // Aggregation.
        {
            const agg_kind: u32 = switch (a.aggregation) {
                .mean => 0,
                .sum => 1,
                .norm => 2,
            };
            ctx.setBuf(self.d_atoms, 0, 0);
            ctx.setBuf(dg, 0, 1);
            ctx.setBuf(in.mol_start, 0, 2);
            ctx.setBuf(in.batch, 0, 3);
            ctx.setVal(Agg{ .n_mols = u(nm), .w = u(dh), .kind = agg_kind, .norm = a.aggregation_norm, .n_atoms = u(na) }, 4);
            e.rows2(.aggregate_bwd, dh, na);
        }
        const d_ao = self.d_atoms;
        self.actBwd(d_ao, .in_place, if (a.activation == .relu) self.a_out else self.a_pre, self.a_out, if (drop) self.drop_a else null, null, .none, na * dh, dh, &prelu_slot);
        try ctx.gemm(.of(self.grad, l.w_o, dh, a.d_v + dh), .transposeOf(d_ao, 0, na, dh), .of(self.cm, 0, na, a.d_v + dh), .zero, null);
        e.colsum(self.grad, l.b_o, d_ao, na, dh, false);
        // d M_v = d A_pre W_o[:, d_v:]
        const wo_m: Mat = .{ .buf = self.params, .off = l.w_o + a.d_v, .rows = dh, .cols = dh, .ld = a.d_v + dh };
        try ctx.gemm(.of(self.d_mv, 0, na, dh), .of(d_ao, 0, na, dh), wo_m, .zero, null);
        // d H (final) [e] = d M_v[dst e], fused into the first activation
        // pass; each later step's incoming gradient likewise.
        var dh_cur = self.d_e1;
        var src: Source = .{ .gather = .{ .s = self.d_mv, .idx = in.dst, .n_idx = na } };
        var t = a.depth;
        while (t > 1) {
            t -= 1;
            const first = t == a.depth - 1;
            const pre = if (a.activation == .relu) self.h[t] else self.z[t];
            self.actBwd(dh_cur, src, pre, self.h[t], if (drop) self.drop_h[t] else null, self.d_h0, if (first) .set else .add, ne * dh, dh, &prelu_slot);
            const dz = dh_cur;
            try ctx.gemm(.of(self.grad, l.w_h, dh, dh), .transposeOf(dz, 0, ne, dh), .of(self.msg[t], 0, ne, dh), if (first) .zero else .accumulate, null);
            if (l.b_h) |o| e.colsum(self.grad, o, dz, ne, dh, !first);
            const dm = if (dh_cur.obj == self.d_e1.obj) self.d_e2 else self.d_e1;
            try ctx.gemm(.of(dm, 0, ne, dh), .of(dz, 0, ne, dh), self.wm(l.w_h, dh, dh), .zero, null);
            const ds = self.d_atoms;
            e.gatherSum(ds, dm, ne, in.out_start, in.out_list, ne, na, dh);
            if (a.undirected) {
                // d H_in = d S[dst] - d M[rev] into dz's buffer; the average
                // (into dm's) is fused into the next activation pass.
                e.edgeDiff(dz, ds, in.dst, dm, in.rev, ne, dh, na);
                src = .{ .undirected = .{ .s = dz, .rev = in.rev, .n_rev = ne } };
                dh_cur = dm;
            } else {
                // d H_in = d S[dst] - d M[rev], fused into the next pass,
                // which writes into dz's buffer.
                src = .{ .edge_diff = .{ .s = ds, .idx = in.dst, .h2 = dm, .rev = in.rev, .n_idx = na, .n_rev = ne } };
                dh_cur = dz;
            }
        }
        // The first activation (no dropout): H = tau(H_0).
        self.actBwd(dh_cur, src, self.h0, self.h[0], null, self.d_h0, if (a.depth == 1) .set else .add, ne * dh, dh, &prelu_slot);
        try ctx.gemm(.of(self.grad, l.w_i, dh, dvde), .transposeOf(self.d_h0, 0, ne, dh), .of(self.x, 0, ne, dvde), .zero, null);
        if (l.b_i) |o| e.colsum(self.grad, o, self.d_h0, ne, dh, false);
        if (l.prelu) |o| {
            // The PReLU weight: the sites' sums in the CPU's order.
            e.sum(self.grad, o, self.prelu_slots, prelu_slot, self.sum_parts, false, false);
        }
    }

    // --- optimizer -----------------------------------------------------------

    /// Clipping (when `clip` is given) and Adam step `k` (1-based) with
    /// learning rate `lr`, as `train.adamStep`.
    pub fn optimizer(self: *Self, k: u64, lr: f64, clip: ?f64) void {
        const ctx = self.ctx;
        const n = self.layout.total;
        if (clip != null) self.enc().normSquared(self.norm_sq, self.grad, n, self.sum_parts);
        const beta1: f64 = 0.9;
        const beta2: f64 = 0.999;
        const kf: f64 = @floatFromInt(k);
        const bc1 = 1 - std.math.pow(f64, beta1, kf);
        const bc2 = 1 - std.math.pow(f64, beta2, kf);
        const p: AdamParams = .{
            .n = u(n),
            .w1 = @floatCast(1 - beta1),
            .b2 = @floatCast(beta2),
            .w2 = @floatCast(1 - beta2),
            .step_size = @floatCast(-(lr / bc1)),
            .bc2_sqrt = @floatCast(std.math.sqrt(bc2)),
            .has_clip = @intFromBool(clip != null),
            .clip = if (clip) |c| @floatCast(c) else 0,
        };
        ctx.setBuf(self.params, 0, 0);
        ctx.setBuf(self.grad, 0, 1);
        ctx.setBuf(self.m1, 0, 2);
        ctx.setBuf(self.m2, 0, 3);
        ctx.setBuf(self.norm_sq, 0, 4);
        ctx.setVal(p, 5);
        ctx.dispatch1(.adam, n);
    }

    /// Validation outputs: room for `n` molecules.
    pub fn reserveEval(self: *Self, n: usize) !void {
        const need = @max(n * self.arch.nOut(), 1);
        _ = try self.ctx.replaceBuffer(&self.eval_out, f32, need, 0);
    }

    /// Copies `self.out` to rows `row..` of the validation outputs.
    pub fn keepOutput(self: *Self, set: usize, row: usize) void {
        const width = self.arch.nOut();
        self.enc().copy(self.eval_out.?, row * width, self.out, 0, self.inputs[set].n_mols * width);
    }
};
