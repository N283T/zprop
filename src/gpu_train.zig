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

fn align256(x: usize) usize {
    return std.mem.alignForward(usize, x, 256);
}

/// One batch's graph and targets in GPU memory, backed by one device slab
/// (and one pinned host staging slab when the device is discrete).
const Inputs = struct {
    slab: Buffer,
    host_slab: ?gpu.HostBuffer = null,
    V: Buffer,
    E: Buffer,
    src: Buffer,
    dst: Buffer,
    rev: Buffer,
    batch: Buffer,
    edge_batch: Buffer,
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
        self.slab.deinit();
        if (self.host_slab) |h| h.deinit();
    }
};

/// Activation kinds of the shaders' `act_of`.
pub const ActKind = enum(u32) { relu = 0, leaky = 1, elu = 2, tanh = 3, selu = 4, prelu_cols = 5, silu = 6, gelu = 7, identity = 8 };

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
const ArchAddVec = extern struct { n: u32, accum: u32 };
const ArchScatterAdd = extern struct { rows: u32, w: u32, n_src: u32 };
const ArchMolMean = extern struct { n_atoms: u32, w: u32, n_mols: u32 };
const ArchEdgeToMol = extern struct { n_mols: u32, w: u32 };
const ArchConcatMp = extern struct { rows: u32, dv: u32, dh: u32, has_b: u32, has_c: u32, n_mols: u32 };
const ArchNorm = extern struct { rows: u32, dim: u32 };
const ArchNormParts = extern struct { rows: u32, dim: u32, n_chunks: u32, accum: u32 };
const ArchHop = extern struct { depth: u32, dh: u32 };
const ArchJk = extern struct { na: u32, dh: u32, depth: u32, arg: u32 };
const ArchPna = extern struct { nm: u32, dh: u32, arg: u32 };
const ArchPnaAtoms = extern struct { na: u32, nm: u32, dh: u32, need_pna: u32 };
const ArchGated = extern struct { nm: u32, na: u32, dh: u32 };
const ArchGem = extern struct { nm: u32, dh: u32, n_chunks: u32 };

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
        self.ctx.dispatchGroups2(.colsum, .{ .width = (w + 31) / 32 }, 32, 16);
    }

    /// `out[out_index] = sum of in[0..n]` (of squares when `square`), in
    /// fixed chunks through `parts` (`ceil(n / sum_chunk)` floats).
    pub fn sum(self: Enc, out: Buffer, out_index: usize, in: Buffer, n: usize, parts: Buffer, square: bool, accumulate: bool) void {
        const groups = @max(1, (n + sum_chunk - 1) / sum_chunk);
        if (groups == 1) {
            self.sumGroups(out, out_index, in, n, sum_chunk, 1, square, accumulate);
            return;
        }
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
        self.ctx.dispatchGroups(k, .{ .width = groups }, 256);
    }

    pub fn addVec(self: Enc, dst: Buffer, a: Buffer, b: ?Buffer, n: usize, accum: bool) void {
        if (n == 0) return;
        self.ctx.setBuf(dst, 0, 0);
        self.ctx.setBuf(a, 0, 1);
        self.ctx.setBuf(b orelse a, 0, 2);
        self.ctx.setVal(ArchAddVec{ .n = u(n), .accum = @intFromBool(accum) }, 3);
        self.ctx.dispatch1(.add_vec, n);
    }

    pub fn scatterAddIdx(self: Enc, dst: Buffer, src: Buffer, idx: Buffer, rows: usize, w: usize, n_src: usize) void {
        if (rows == 0 or w == 0) return;
        self.ctx.setBuf(dst, 0, 0);
        self.ctx.setBuf(src, 0, 1);
        self.ctx.setBuf(idx, 0, 2);
        self.ctx.setVal(ArchScatterAdd{ .rows = u(rows), .w = u(w), .n_src = u(@max(n_src, 1)) }, 3);
        self.rows2(.scatter_add_idx, w, rows);
    }

    pub fn atomMolMeanAdd(self: Enc, dst: Buffer, d_mol: Buffer, mol_start: Buffer, batch: Buffer, na: usize, w: usize, nm: usize) void {
        if (na == 0 or w == 0) return;
        self.ctx.setBuf(dst, 0, 0);
        self.ctx.setBuf(d_mol, 0, 1);
        self.ctx.setBuf(mol_start, 0, 2);
        self.ctx.setBuf(batch, 0, 3);
        self.ctx.setVal(ArchMolMean{ .n_atoms = u(na), .w = u(w), .n_mols = u(nm) }, 4);
        self.rows2(.atom_mol_mean_add, w, na);
    }

    pub fn edgeToMolSum(self: Enc, out_mol: Buffer, in_edge: Buffer, mol_start: Buffer, out_start: Buffer, out_list: Buffer, nm: usize, w: usize) void {
        if (nm == 0 or w == 0) return;
        self.ctx.setBuf(out_mol, 0, 0);
        self.ctx.setBuf(in_edge, 0, 1);
        self.ctx.setBuf(mol_start, 0, 2);
        self.ctx.setBuf(out_start, 0, 3);
        self.ctx.setBuf(out_list, 0, 4);
        self.ctx.setVal(ArchEdgeToMol{ .n_mols = u(nm), .w = u(w) }, 5);
        self.rows2(.edge_to_mol_sum, w, nm);
    }

    pub fn concatMpOut(self: Enc, out: Buffer, V: Buffer, A: Buffer, B: ?Buffer, C: ?Buffer, batch: Buffer, na: usize, dv: usize, dh: usize, has_b: bool, has_c: bool, nm: usize) void {
        if (na == 0) return;
        const w = dv + dh * (1 + @as(usize, @intFromBool(has_b)) + @as(usize, @intFromBool(has_c)));
        self.ctx.setBuf(out, 0, 0);
        self.ctx.setBuf(V, 0, 1);
        self.ctx.setBuf(A, 0, 2);
        self.ctx.setBuf(B orelse A, 0, 3);
        self.ctx.setBuf(C orelse A, 0, 4);
        self.ctx.setBuf(batch, 0, 5);
        self.ctx.setVal(ArchConcatMp{ .rows = u(na), .dv = u(dv), .dh = u(dh), .has_b = @intFromBool(has_b), .has_c = @intFromBool(has_c), .n_mols = u(nm) }, 6);
        self.rows2(.concat_mp_out, w, na);
    }

    pub fn splitMpOut(self: Enc, dA: Buffer, dB: ?Buffer, dGa: ?Buffer, dcm: Buffer, na: usize, dv: usize, dh: usize, has_b: bool, has_c: bool, nm: usize) void {
        if (na == 0) return;
        self.ctx.setBuf(dA, 0, 0);
        self.ctx.setBuf(dB orelse dA, 0, 1);
        self.ctx.setBuf(dGa orelse dA, 0, 2);
        self.ctx.setBuf(dcm, 0, 3);
        self.ctx.setVal(ArchConcatMp{ .rows = u(na), .dv = u(dv), .dh = u(dh), .has_b = @intFromBool(has_b), .has_c = @intFromBool(has_c), .n_mols = u(nm) }, 4);
        self.rows2(.split_mp_out, dh, na);
    }

    pub fn rmsNormFwd(self: Enc, out: Buffer, rrms: Buffer, x: Buffer, w_buf: Buffer, w_off: usize, rows: usize, dim: usize) void {
        if (rows == 0 or dim == 0) return;
        self.ctx.setBuf(out, 0, 0);
        self.ctx.setBuf(rrms, 0, 1);
        self.ctx.setBuf(x, 0, 2);
        self.ctx.setBuf(w_buf, w_off * 4, 3);
        self.ctx.setVal(ArchNorm{ .rows = u(rows), .dim = u(dim) }, 4);
        self.ctx.dispatchGroups(.rmsnorm_fwd, .{ .width = @min(rows, 65535) }, 256);
    }

    pub fn rmsNormBwd(self: Enc, dx: Buffer, dw_buf: Buffer, dw_off: usize, parts: Buffer, dy: Buffer, x: Buffer, w_buf: Buffer, w_off: usize, rrms: Buffer, rows: usize, dim: usize, accum: bool) void {
        if (rows == 0 or dim == 0) return;
        self.ctx.setBuf(dx, 0, 0);
        self.ctx.setBuf(dy, 0, 1);
        self.ctx.setBuf(x, 0, 2);
        self.ctx.setBuf(w_buf, w_off * 4, 3);
        self.ctx.setBuf(rrms, 0, 4);
        self.ctx.setVal(ArchNorm{ .rows = u(rows), .dim = u(dim) }, 5);
        self.ctx.dispatchGroups(.rmsnorm_bwd_dx, .{ .width = @min(rows, 65535) }, 256);

        const n_chunks = @max((rows + 63) / 64, 1);
        self.ctx.setBuf(parts, 0, 0);
        self.ctx.setBuf(dy, 0, 1);
        self.ctx.setBuf(x, 0, 2);
        self.ctx.setBuf(rrms, 0, 3);
        self.ctx.setVal(ArchNormParts{ .rows = u(rows), .dim = u(dim), .n_chunks = u(n_chunks), .accum = @intFromBool(accum) }, 4);
        self.rows2(.rmsnorm_bwd_dw_parts, dim, n_chunks);

        self.ctx.setBuf(dw_buf, dw_off * 4, 0);
        self.ctx.setBuf(parts, 0, 1);
        self.ctx.setVal(ArchNormParts{ .rows = u(rows), .dim = u(dim), .n_chunks = u(n_chunks), .accum = @intFromBool(accum) }, 2);
        self.ctx.dispatch1(.reduce_dw_chunks, dim);
    }

    pub fn layerNormFwd(self: Enc, out: Buffer, mean_out: Buffer, rstd_out: Buffer, x: Buffer, gamma_buf: Buffer, gamma_off: usize, beta_buf: Buffer, beta_off: usize, rows: usize, dim: usize) void {
        if (rows == 0 or dim == 0) return;
        self.ctx.setBuf(out, 0, 0);
        self.ctx.setBuf(mean_out, 0, 1);
        self.ctx.setBuf(rstd_out, 0, 2);
        self.ctx.setBuf(x, 0, 3);
        self.ctx.setBuf(gamma_buf, gamma_off * 4, 4);
        self.ctx.setBuf(beta_buf, beta_off * 4, 5);
        self.ctx.setVal(ArchNorm{ .rows = u(rows), .dim = u(dim) }, 6);
        self.ctx.dispatchGroups(.layernorm_fwd, .{ .width = @min(rows, 65535) }, 256);
    }

    pub fn layerNormBwd(self: Enc, dx: Buffer, dg_buf: Buffer, dg_off: usize, db_buf: Buffer, db_off: usize, pg_parts: Buffer, pb_parts: Buffer, dy: Buffer, x: Buffer, gamma_buf: Buffer, gamma_off: usize, mean: Buffer, rstd: Buffer, rows: usize, dim: usize, accum: bool) void {
        if (rows == 0 or dim == 0) return;
        self.ctx.setBuf(dx, 0, 0);
        self.ctx.setBuf(dy, 0, 1);
        self.ctx.setBuf(x, 0, 2);
        self.ctx.setBuf(gamma_buf, gamma_off * 4, 3);
        self.ctx.setBuf(mean, 0, 4);
        self.ctx.setBuf(rstd, 0, 5);
        self.ctx.setVal(ArchNorm{ .rows = u(rows), .dim = u(dim) }, 6);
        self.ctx.dispatchGroups(.layernorm_bwd_dx, .{ .width = @min(rows, 65535) }, 256);

        const n_chunks = @max((rows + 63) / 64, 1);
        self.ctx.setBuf(pg_parts, 0, 0);
        self.ctx.setBuf(pb_parts, 0, 1);
        self.ctx.setBuf(dy, 0, 2);
        self.ctx.setBuf(x, 0, 3);
        self.ctx.setBuf(mean, 0, 4);
        self.ctx.setBuf(rstd, 0, 5);
        self.ctx.setVal(ArchNormParts{ .rows = u(rows), .dim = u(dim), .n_chunks = u(n_chunks), .accum = @intFromBool(accum) }, 6);
        self.rows2(.layernorm_bwd_dg_db_parts, dim, n_chunks);

        const np = ArchNormParts{ .rows = u(rows), .dim = u(dim), .n_chunks = u(n_chunks), .accum = @intFromBool(accum) };
        self.ctx.setBuf(dg_buf, dg_off * 4, 0);
        self.ctx.setBuf(pg_parts, 0, 1);
        self.ctx.setVal(np, 2);
        self.ctx.dispatch1(.reduce_dw_chunks, dim);

        self.ctx.setBuf(db_buf, db_off * 4, 0);
        self.ctx.setBuf(pb_parts, 0, 1);
        self.ctx.setVal(np, 2);
        self.ctx.dispatch1(.reduce_dw_chunks, dim);
    }

    pub fn hopSoftmaxFwd(self: Enc, w_out: Buffer, logits: Buffer, logits_off: usize, depth: usize, dh: usize) void {
        self.ctx.setBuf(w_out, 0, 0);
        self.ctx.setBuf(logits, logits_off * 4, 1);
        self.ctx.setVal(ArchHop{ .depth = u(depth), .dh = u(dh) }, 2);
        self.ctx.dispatch1(.hop_softmax_fwd, dh);
    }

    pub fn hopSoftmaxBwd(self: Enc, d_logits: Buffer, d_logits_off: usize, d_w: Buffer, w: Buffer, depth: usize, dh: usize) void {
        self.ctx.setBuf(d_logits, d_logits_off * 4, 0);
        self.ctx.setBuf(d_w, 0, 1);
        self.ctx.setBuf(w, 0, 2);
        self.ctx.setVal(ArchHop{ .depth = u(depth), .dh = u(dh) }, 3);
        self.ctx.dispatch1(.hop_softmax_bwd, dh);
    }

    pub fn jkCombineFwd(self: Enc, m_jk: Buffer, hop_atoms: Buffer, hop_w: Buffer, na: usize, dh: usize, depth: usize) void {
        if (na == 0 or dh == 0) return;
        self.ctx.setBuf(m_jk, 0, 0);
        self.ctx.setBuf(hop_atoms, 0, 1);
        self.ctx.setBuf(hop_w, 0, 2);
        self.ctx.setVal(ArchJk{ .na = u(na), .dh = u(dh), .depth = u(depth), .arg = 0 }, 3);
        self.rows2(.jk_combine_fwd, dh, na);
    }

    pub fn jkCombineBwdHop(self: Enc, d_hop_w: Buffer, parts: Buffer, d_mjk: Buffer, hop_atoms: Buffer, na: usize, dh: usize, depth: usize) void {
        const n_chunks = @max((na + 63) / 64, 1);
        for (0..depth) |t| {
            self.ctx.setBuf(parts, 0, 0);
            self.ctx.setBuf(d_mjk, 0, 1);
            self.ctx.setBuf(hop_atoms, 0, 2);
            self.ctx.setVal(ArchJk{ .na = u(na), .dh = u(dh), .depth = u(depth), .arg = u(t) }, 3);
            self.rows2(.jk_combine_bwd_dhop_parts, dh, n_chunks);

            self.ctx.setBuf(d_hop_w, (t * dh) * 4, 0);
            self.ctx.setBuf(parts, 0, 1);
            self.ctx.setVal(ArchNormParts{ .rows = u(na), .dim = u(dh), .n_chunks = u(n_chunks), .accum = 0 }, 2);
            self.ctx.dispatch1(.reduce_dw_chunks, dh);
        }
    }

    pub fn jkAtomsBwd(self: Enc, ds: Buffer, d_mjk: Buffer, hop_w: Buffer, d_h0a: Buffer, na: usize, dh: usize, depth: usize, t: usize) void {
        if (na == 0 or dh == 0) return;
        self.ctx.setBuf(ds, 0, 0);
        self.ctx.setBuf(d_mjk, 0, 1);
        self.ctx.setBuf(hop_w, 0, 2);
        self.ctx.setBuf(d_h0a, 0, 3);
        self.ctx.setVal(ArchJk{ .na = u(na), .dh = u(dh), .depth = u(depth), .arg = u(t) }, 4);
        self.rows2(.jk_atoms_bwd, dh, na);
    }

    pub fn pnaStatsFwd(self: Enc, sum_b: Buffer, mean_b: Buffer, max_b: Buffer, sd_b: Buffer, a_out: Buffer, mol_start: Buffer, nm: usize, dh: usize, need_pna: bool) void {
        if (nm == 0 or dh == 0) return;
        self.ctx.setBuf(sum_b, 0, 0);
        self.ctx.setBuf(mean_b, 0, 1);
        self.ctx.setBuf(max_b, 0, 2);
        self.ctx.setBuf(sd_b, 0, 3);
        self.ctx.setBuf(a_out, 0, 4);
        self.ctx.setBuf(mol_start, 0, 5);
        self.ctx.setVal(ArchPna{ .nm = u(nm), .dh = u(dh), .arg = @intFromBool(need_pna) }, 6);
        self.rows2(.pna_stats_fwd, dh, nm);
    }

    pub fn pnaAsinhFwd(self: Enc, out: Buffer, sum_b: Buffer, n: usize) void {
        self.ctx.setBuf(out, 0, 0);
        self.ctx.setBuf(sum_b, 0, 1);
        self.ctx.setVal(ArchPna{ .nm = u(n), .dh = 1, .arg = 0 }, 2);
        self.ctx.dispatch1(.pna_asinh_fwd, n);
    }

    pub fn pnaAsinhBwd(self: Enc, dsum: Buffer, d_asinh: Buffer, sum_b: Buffer, n: usize) void {
        self.ctx.setBuf(dsum, 0, 0);
        self.ctx.setBuf(d_asinh, 0, 1);
        self.ctx.setBuf(sum_b, 0, 2);
        self.ctx.setVal(ArchPna{ .nm = u(n), .dh = 1, .arg = 0 }, 3);
        self.ctx.dispatch1(.pna_asinh_bwd, n);
    }

    pub fn pnaPackFwd(self: Enc, feat: Buffer, mn: Buffer, sum_b: Buffer, mxn: Buffer, sdn: Buffer, lns: Buffer, mol_start: Buffer, nm: usize, dh: usize, kind: u32) void {
        if (nm == 0 or dh == 0) return;
        self.ctx.setBuf(feat, 0, 0);
        self.ctx.setBuf(mn, 0, 1);
        self.ctx.setBuf(sum_b, 0, 2);
        self.ctx.setBuf(mxn, 0, 3);
        self.ctx.setBuf(sdn, 0, 4);
        self.ctx.setBuf(lns, 0, 5);
        self.ctx.setBuf(mol_start, 0, 6);
        self.ctx.setVal(ArchPna{ .nm = u(nm), .dh = u(dh), .arg = kind }, 7);
        self.rows2(.pna_pack_fwd, dh, nm);
    }

    pub fn pnaUnpackBwd(self: Enc, dmn: Buffer, dmxn: Buffer, dsdn: Buffer, dsum: Buffer, dlns: Buffer, d_feat: Buffer, sum_b: Buffer, mol_start: Buffer, nm: usize, dh: usize, kind: u32) void {
        if (nm == 0 or dh == 0) return;
        self.ctx.setBuf(dmn, 0, 0);
        self.ctx.setBuf(dmxn, 0, 1);
        self.ctx.setBuf(dsdn, 0, 2);
        self.ctx.setBuf(dsum, 0, 3);
        self.ctx.setBuf(dlns, 0, 4);
        self.ctx.setBuf(d_feat, 0, 5);
        self.ctx.setBuf(sum_b, 0, 6);
        self.ctx.setBuf(mol_start, 0, 7);
        self.ctx.setVal(ArchPna{ .nm = u(nm), .dh = u(dh), .arg = kind }, 8);
        self.rows2(.pna_unpack_bwd, dh, nm);
    }

    pub fn pnaAtomsBwd(self: Enc, d_ao: Buffer, a_out: Buffer, batch: Buffer, mol_start: Buffer, mean_b: Buffer, max_b: Buffer, sd_b: Buffer, d_mean: Buffer, d_sum: Buffer, d_mx: Buffer, d_sd: Buffer, na: usize, nm: usize, dh: usize, need_pna: bool) void {
        if (na == 0 or dh == 0) return;
        self.ctx.setBuf(d_ao, 0, 0);
        self.ctx.setBuf(a_out, 0, 1);
        self.ctx.setBuf(batch, 0, 2);
        self.ctx.setBuf(mol_start, 0, 3);
        self.ctx.setBuf(mean_b, 0, 4);
        self.ctx.setBuf(max_b, 0, 5);
        self.ctx.setBuf(sd_b, 0, 6);
        self.ctx.setBuf(d_mean, 0, 7);
        self.ctx.setBuf(d_sum, 0, 8);
        self.ctx.setBuf(d_mx, 0, 9);
        self.ctx.setBuf(d_sd, 0, 10);
        self.ctx.setVal(ArchPnaAtoms{ .na = u(na), .nm = u(nm), .dh = u(dh), .need_pna = @intFromBool(need_pna) }, 11);
        self.rows2(.pna_atoms_bwd, dh, na);
    }

    pub fn gatedAttnPoolFwd(self: Enc, feat: Buffer, alpha: Buffer, smax: Buffer, scores: Buffer, val: Buffer, a_out: Buffer, sum_b: Buffer, mol_start: Buffer, nm: usize, na: usize, dh: usize) void {
        if (nm == 0 or dh == 0) return;
        self.ctx.setBuf(feat, 0, 0);
        self.ctx.setBuf(alpha, 0, 1);
        self.ctx.setBuf(smax, 0, 2);
        self.ctx.setBuf(scores, 0, 3);
        self.ctx.setBuf(val, 0, 4);
        self.ctx.setBuf(a_out, 0, 5);
        self.ctx.setBuf(sum_b, 0, 6);
        self.ctx.setBuf(mol_start, 0, 7);
        self.ctx.setVal(ArchGated{ .nm = u(nm), .na = u(na), .dh = u(dh) }, 8);
        self.rows2(.gated_attn_pool_fwd, dh, nm);
    }

    pub fn gatedAttnValBwd(self: Enc, d_val: Buffer, d_feat: Buffer, alpha: Buffer, batch: Buffer, na: usize, nm: usize, dh: usize) void {
        if (na == 0 or dh == 0) return;
        self.ctx.setBuf(d_val, 0, 0);
        self.ctx.setBuf(d_feat, 0, 1);
        self.ctx.setBuf(alpha, 0, 2);
        self.ctx.setBuf(batch, 0, 3);
        self.ctx.setVal(ArchGated{ .nm = u(nm), .na = u(na), .dh = u(dh) }, 4);
        self.rows2(.gated_attn_val_bwd, dh, na);
    }

    pub fn gatedAttnScoresBwd(self: Enc, d_scores: Buffer, d_feat: Buffer, alpha: Buffer, scores: Buffer, smax: Buffer, val: Buffer, mol_start: Buffer, nm: usize, na: usize, dh: usize) void {
        if (nm == 0 or dh == 0) return;
        self.ctx.setBuf(d_scores, 0, 0);
        self.ctx.setBuf(d_feat, 0, 1);
        self.ctx.setBuf(alpha, 0, 2);
        self.ctx.setBuf(scores, 0, 3);
        self.ctx.setBuf(smax, 0, 4);
        self.ctx.setBuf(val, 0, 5);
        self.ctx.setBuf(mol_start, 0, 6);
        self.ctx.setVal(ArchGated{ .nm = u(nm), .na = u(na), .dh = u(dh) }, 7);
        self.ctx.dispatch2(.gated_attn_scores_bwd, 4, nm, 4, 64);
    }

    pub fn gemPoolFwd(self: Enc, feat: Buffer, sp: Buffer, msp: Buffer, gem_out: Buffer, a_out: Buffer, sum_b: Buffer, pl_buf: Buffer, pl_off: usize, mol_start: Buffer, nm: usize, dh: usize) void {
        if (nm == 0 or dh == 0) return;
        self.ctx.setBuf(feat, 0, 0);
        self.ctx.setBuf(sp, 0, 1);
        self.ctx.setBuf(msp, 0, 2);
        self.ctx.setBuf(gem_out, 0, 3);
        self.ctx.setBuf(a_out, 0, 4);
        self.ctx.setBuf(sum_b, 0, 5);
        self.ctx.setBuf(pl_buf, pl_off * 4, 6);
        self.ctx.setBuf(mol_start, 0, 7);
        self.ctx.setVal(ArchGem{ .nm = u(nm), .dh = u(dh), .n_chunks = 1 }, 8);
        self.rows2(.gem_pool_fwd, dh, nm);
    }

    pub fn gemPoolBwd(self: Enc, d_ao: Buffer, d_pl_buf: Buffer, d_pl_off: usize, parts: Buffer, a_out: Buffer, d_feat: Buffer, pl_buf: Buffer, pl_off: usize, sp: Buffer, msp: Buffer, gem_out: Buffer, mol_start: Buffer, nm: usize, dh: usize) void {
        if (nm == 0 or dh == 0) return;
        const n_chunks = @max((nm + 63) / 64, 1);
        self.ctx.setBuf(d_ao, 0, 0);
        self.ctx.setBuf(parts, 0, 1);
        self.ctx.setBuf(a_out, 0, 2);
        self.ctx.setBuf(d_feat, 0, 3);
        self.ctx.setBuf(pl_buf, pl_off * 4, 4);
        self.ctx.setBuf(sp, 0, 5);
        self.ctx.setBuf(msp, 0, 6);
        self.ctx.setBuf(gem_out, 0, 7);
        self.ctx.setBuf(mol_start, 0, 8);
        self.ctx.setVal(ArchGem{ .nm = u(nm), .dh = u(dh), .n_chunks = u(n_chunks) }, 9);
        self.rows2(.gem_pool_bwd, dh, n_chunks);

        self.ctx.setBuf(d_pl_buf, d_pl_off * 4, 0);
        self.ctx.setBuf(parts, 0, 1);
        self.ctx.setVal(ArchNormParts{ .rows = u(nm), .dim = u(dh), .n_chunks = u(n_chunks), .accum = 0 }, 2);
        self.ctx.dispatch1(.reduce_dw_chunks, dh);
    }
};

pub fn actKind(a: net.Activation) ActKind {
    return switch (a) {
        .relu => .relu,
        .leaky_relu, .prelu => .leaky,
        .elu => .elu,
        .tanh => .tanh,
        .silu => .silu,
        .gelu => .gelu,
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
    // JK / VN / Modern MPNN & Learned Readout buffers
    hop_atoms: Buffer,
    hop_w: Buffer,
    m_jk: Buffer,
    vn_g: []Buffer,
    vn_in: []Buffer,
    vn_rrms: []Buffer,
    vn_normed: []Buffer,
    vn_mlp_pre: []Buffer,
    vn_mlp_act: []Buffer,
    vn_bc: Buffer,
    mod_rrms: []Buffer,
    mod_normed: []Buffer,
    mod_act: []Buffer,
    mod_upd: []Buffer,
    out_rrms: Buffer,
    out_normed: Buffer,
    d_mjk: Buffer,
    d_hop_w: Buffer,
    d_h0a: Buffer,
    d_edge_mol: Buffer,
    d_vn_m: Buffer,
    d_vn_act: Buffer,
    d_vn_norm: Buffer,
    d_vn_in: Buffer,
    d_mod_upd: Buffer,
    d_mod_act: Buffer,
    d_mod_me: Buffer,
    d_out_cm: Buffer,
    d_out_raw: Buffer,
    agg_feat: Buffer,
    d_agg_feat: Buffer,
    agg_sum: Buffer,
    agg_mean: Buffer,
    agg_max: Buffer,
    agg_sd: Buffer,
    agg_mn: Buffer,
    agg_mxn: Buffer,
    agg_sdn: Buffer,
    agg_lns_in: Buffer,
    agg_lns_out: Buffer,
    agg_mr: Buffer,
    agg_ms: Buffer,
    agg_mxr: Buffer,
    agg_mxs: Buffer,
    agg_sdr: Buffer,
    agg_sds: Buffer,
    agg_lsr: Buffer,
    agg_lss: Buffer,
    d_agg_mn: Buffer,
    d_agg_mxn: Buffer,
    d_agg_sdn: Buffer,
    d_agg_lns: Buffer,
    d_agg_mean: Buffer,
    d_agg_sum: Buffer,
    d_agg_mx: Buffer,
    d_agg_sd: Buffer,
    agg_gate_pre: Buffer,
    agg_gate_act: Buffer,
    d_agg_gate: Buffer,
    agg_scores: Buffer,
    agg_alpha: Buffer,
    d_agg_scores: Buffer,
    agg_smax: Buffer,
    agg_val: Buffer,
    d_agg_val: Buffer,
    agg_gem_sp: Buffer,
    agg_gem_msp: Buffer,
    agg_gem_out: Buffer,
    norm_parts: Buffer,
    norm_parts_b: Buffer,
    /// Validation outputs (n_val x nOut).
    eval_out: ?Buffer = null,
    host_batch: []u32,
    host_loss_slots: []f32,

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
        const wo_in = a.mpOutIn();
        const agg_mult = a.aggregation.pnaFeatMult();
        try gpu.checkIndexable(&ctx.diag, &.{
            .{ .name = "the edge states (edges x d_h)", .factors = &.{ ne, @max(dh, a.d_v + a.d_e) } },
            .{ .name = "the atom states (atoms x readout_in)", .factors = &.{ na, wo_in } },
            .{ .name = "the JK hop states", .factors = &.{ if (a.usesJk()) a.depth else 1, na, dh } },
            .{ .name = "the molecule states (molecules x FFN/readout width)", .factors = &.{ nm, @max(@max(widest_ffn, a.n_tasks), agg_mult * dh) } },
            .{ .name = "the parameters", .factors = &.{layout.total} },
        }, "--batch-size (or --message-hidden-dim)");
        const per_depth_bufs: usize = 2 + @as(usize, @intFromBool(a.undirected)) + @as(usize, @intFromBool(a.dropout > 0)) + @as(usize, @intFromBool(a.activation != .relu)) + @as(usize, @intFromBool(a.isModern())) * 3;
        const per_edge = (a.d_v + a.d_e) + dh * (6 + per_depth_bufs * a.depth);
        const per_atom = wo_in + dh * (6 + @as(usize, @intFromBool(a.usesJk())) * a.depth);
        const per_mol = widest_ffn * (4 + 3 * (a.ffn_hidden.len + 1)) + a.n_tasks * 4 + agg_mult * dh * 4;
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
        const slice_fields = .{
            "h_in",       "msg",       "z",          "h",          "drop_h",
            "f_in",       "f_pre",     "drop_f",     "vn_g",       "vn_in",
            "vn_rrms",    "vn_normed", "vn_mlp_pre", "vn_mlp_act", "mod_rrms",
            "mod_normed", "mod_act",   "mod_upd",
        };
        const H = struct {
            fn freeAll(s: *Trainer, g: Allocator) void {
                inline for (slice_fields) |f| g.free(@field(s, f));
            }
        };
        inline for (slice_fields) |f| @field(self, f) = &.{};
        errdefer H.freeAll(&self, gpa);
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
        try ctx.writeBuf(f32, self.task_w, 0, task_weights);
        self.host_batch = try gpa.alloc(u32, @max(na, 1));
        errdefer gpa.free(self.host_batch);
        self.host_loss_slots = try gpa.alloc(f32, @max(steps, 1));
        errdefer gpa.free(self.host_loss_slots);
        const slab_sizes = [_]usize{
            na * a.d_v * 4,
            ne * a.d_e * 4,
            ne * 4,
            ne * 4,
            ne * 4,
            na * 4,
            ne * 4,
            (nm + 1) * 4,
            (na + 1) * 4,
            ne * 4,
            (na + 1) * 4,
            ne * 4,
            nm * a.n_tasks * 4,
            nm * 4,
        };
        var slab_bytes: usize = 0;
        for (slab_sizes) |sz| slab_bytes += align256(@max(sz, 16));
        for (&self.inputs) |*in| {
            in.* = .{
                .slab = try mk(ctx, &made, gpa, u8, slab_bytes),
                .host_slab = null,
                .V = undefined,
                .E = undefined,
                .src = undefined,
                .dst = undefined,
                .rev = undefined,
                .batch = undefined,
                .edge_batch = undefined,
                .mol_start = undefined,
                .in_start = undefined,
                .in_list = undefined,
                .out_start = undefined,
                .out_list = undefined,
                .y = undefined,
                .w = undefined,
            };
        }
        errdefer for (&self.inputs) |*in| if (in.host_slab) |h| h.deinit();
        if (ctx.dev.needsStaging()) {
            for (&self.inputs) |*in| in.host_slab = try ctx.hostBuffer(slab_bytes);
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
        const drop = a.dropout > 0;
        self.h_in = try per_depth(ctx, &made, gpa, a.depth, ne * dh, a.undirected);
        self.msg = try per_depth(ctx, &made, gpa, a.depth, ne * dh, true);
        if (a.activation == .relu and !a.isModern()) {
            self.z = try gpa.alloc(Buffer, a.depth);
            const shared = try mk(ctx, &made, gpa, f32, ne * dh);
            @memset(self.z, shared);
        } else {
            self.z = try per_depth(ctx, &made, gpa, a.depth, ne * dh, true);
        }
        self.h = try per_depth(ctx, &made, gpa, a.depth, ne * dh, true);
        self.drop_h = try per_depth(ctx, &made, gpa, a.depth, ne * dh, drop);
        self.s_atoms = try mk(ctx, &made, gpa, f32, na * dh);
        self.cm = try mk(ctx, &made, gpa, f32, na * wo_in);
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
        self.prelu_slots = try mk(ctx, &made, gpa, f32, 4 * a.depth + n_layers + 4);
        self.loss_parts = try mk(ctx, &made, gpa, f32, nm * a.n_tasks);
        self.loss_slots = try mk(ctx, &made, gpa, f32, @max(steps, 1));
        self.norm_sq = try mk(ctx, &made, gpa, f32, 4);

        const want_jk = a.usesJk();
        const want_vn = a.usesVn();
        const want_mod = a.isModern();
        const want_lrn = a.aggregation.isLearned();
        const hops = a.depth - 1;
        self.hop_atoms = try mk(ctx, &made, gpa, f32, if (want_jk) a.depth * na * dh else 1);
        self.hop_w = try mk(ctx, &made, gpa, f32, if (want_jk) a.depth * dh else 1);
        self.m_jk = try mk(ctx, &made, gpa, f32, if (want_jk) na * dh else 1);
        self.d_mjk = try mk(ctx, &made, gpa, f32, if (want_jk) na * dh else 1);
        self.d_hop_w = try mk(ctx, &made, gpa, f32, if (want_jk) a.depth * dh else 1);
        self.d_h0a = try mk(ctx, &made, gpa, f32, if (want_jk) na * dh else 1);

        self.vn_g = try per_depth(ctx, &made, gpa, a.depth, nm * dh, want_vn);
        self.vn_in = try per_depth(ctx, &made, gpa, hops, nm * dh, want_vn);
        self.vn_rrms = try per_depth(ctx, &made, gpa, hops, nm, want_vn);
        self.vn_normed = try per_depth(ctx, &made, gpa, hops, nm * dh, want_vn);
        self.vn_mlp_pre = try per_depth(ctx, &made, gpa, hops, nm * dh, want_vn);
        self.vn_mlp_act = try per_depth(ctx, &made, gpa, hops, nm * dh, want_vn);
        self.vn_bc = try mk(ctx, &made, gpa, f32, if (want_vn) nm * dh else 1);
        self.d_vn_m = try mk(ctx, &made, gpa, f32, if (want_vn) nm * dh else 1);
        self.d_edge_mol = try mk(ctx, &made, gpa, f32, if (want_vn) nm * dh else 1);
        self.d_vn_act = try mk(ctx, &made, gpa, f32, if (want_vn) nm * dh else 1);
        self.d_vn_norm = try mk(ctx, &made, gpa, f32, if (want_vn) nm * dh else 1);
        self.d_vn_in = try mk(ctx, &made, gpa, f32, if (want_vn) nm * dh else 1);

        self.mod_rrms = try per_depth(ctx, &made, gpa, hops, ne, want_mod);
        self.mod_normed = try per_depth(ctx, &made, gpa, hops, ne * dh, want_mod);
        self.mod_act = try per_depth(ctx, &made, gpa, hops, ne * dh, want_mod);
        self.mod_upd = try per_depth(ctx, &made, gpa, hops, ne * dh, want_mod);
        self.out_rrms = try mk(ctx, &made, gpa, f32, if (want_mod) na else 1);
        self.out_normed = try mk(ctx, &made, gpa, f32, if (want_mod) na * wo_in else 1);
        self.d_mod_upd = try mk(ctx, &made, gpa, f32, if (want_mod) ne * dh else 1);
        self.d_mod_act = try mk(ctx, &made, gpa, f32, if (want_mod) ne * dh else 1);
        self.d_mod_me = try mk(ctx, &made, gpa, f32, if (want_mod) ne * dh else 1);
        self.d_out_cm = try mk(ctx, &made, gpa, f32, if (want_mod) na * wo_in else 1);
        self.d_out_raw = try mk(ctx, &made, gpa, f32, if (want_mod) na * wo_in else 1);

        self.agg_feat = try mk(ctx, &made, gpa, f32, if (want_lrn) nm * agg_mult * dh else 1);
        self.d_agg_feat = try mk(ctx, &made, gpa, f32, if (want_lrn) nm * agg_mult * dh else 1);
        self.agg_sum = try mk(ctx, &made, gpa, f32, if (want_lrn) nm * dh else 1);
        self.agg_mean = try mk(ctx, &made, gpa, f32, if (want_lrn) nm * dh else 1);
        const want_pna = a.aggregation == .pna_sum or a.aggregation.hasPnaLn();
        const want_ln = a.aggregation.hasPnaLn();
        const want_bal = a.aggregation == .pna_dual_balanced;
        const want_ga = a.aggregation == .gated_attn_sum;
        const want_gem = a.aggregation == .gem_sum;
        self.agg_max = try mk(ctx, &made, gpa, f32, if (want_pna) nm * dh else 1);
        self.agg_sd = try mk(ctx, &made, gpa, f32, if (want_pna) nm * dh else 1);
        self.agg_mn = try mk(ctx, &made, gpa, f32, if (want_ln) nm * dh else 1);
        self.agg_mxn = try mk(ctx, &made, gpa, f32, if (want_ln) nm * dh else 1);
        self.agg_sdn = try mk(ctx, &made, gpa, f32, if (want_ln) nm * dh else 1);
        self.agg_lns_in = try mk(ctx, &made, gpa, f32, if (want_bal) nm * dh else 1);
        self.agg_lns_out = try mk(ctx, &made, gpa, f32, if (want_bal) nm * dh else 1);
        self.agg_mr = try mk(ctx, &made, gpa, f32, if (want_ln) nm else 1);
        self.agg_ms = try mk(ctx, &made, gpa, f32, if (want_ln) nm else 1);
        self.agg_mxr = try mk(ctx, &made, gpa, f32, if (want_ln) nm else 1);
        self.agg_mxs = try mk(ctx, &made, gpa, f32, if (want_ln) nm else 1);
        self.agg_sdr = try mk(ctx, &made, gpa, f32, if (want_ln) nm else 1);
        self.agg_sds = try mk(ctx, &made, gpa, f32, if (want_ln) nm else 1);
        self.agg_lsr = try mk(ctx, &made, gpa, f32, if (want_bal) nm else 1);
        self.agg_lss = try mk(ctx, &made, gpa, f32, if (want_bal) nm else 1);
        self.d_agg_mn = try mk(ctx, &made, gpa, f32, if (want_pna) nm * dh else 1);
        self.d_agg_mxn = try mk(ctx, &made, gpa, f32, if (want_pna) nm * dh else 1);
        self.d_agg_sdn = try mk(ctx, &made, gpa, f32, if (want_pna) nm * dh else 1);
        self.d_agg_lns = try mk(ctx, &made, gpa, f32, if (want_bal) nm * dh else 1);
        self.d_agg_mean = try mk(ctx, &made, gpa, f32, if (want_lrn) nm * dh else 1);
        self.d_agg_sum = try mk(ctx, &made, gpa, f32, if (want_lrn) nm * dh else 1);
        self.d_agg_mx = try mk(ctx, &made, gpa, f32, if (want_pna) nm * dh else 1);
        self.d_agg_sd = try mk(ctx, &made, gpa, f32, if (want_pna) nm * dh else 1);

        const d_mid = @max(dh / 2, 1);
        self.agg_gate_pre = try mk(ctx, &made, gpa, f32, if (want_ga) na * d_mid else 1);
        self.agg_gate_act = try mk(ctx, &made, gpa, f32, if (want_ga) na * d_mid else 1);
        self.d_agg_gate = try mk(ctx, &made, gpa, f32, if (want_ga) na * d_mid else 1);
        self.agg_scores = try mk(ctx, &made, gpa, f32, if (want_ga) na * 4 else 1);
        self.agg_alpha = try mk(ctx, &made, gpa, f32, if (want_ga) na * 4 else 1);
        self.d_agg_scores = try mk(ctx, &made, gpa, f32, if (want_ga) na * 4 else 1);
        self.agg_smax = try mk(ctx, &made, gpa, f32, if (want_ga) nm * 4 else 1);
        self.agg_val = try mk(ctx, &made, gpa, f32, if (want_ga) na * dh else 1);
        self.d_agg_val = try mk(ctx, &made, gpa, f32, if (want_ga) na * dh else 1);

        self.agg_gem_sp = try mk(ctx, &made, gpa, f32, if (want_gem) na * dh else 1);
        self.agg_gem_msp = try mk(ctx, &made, gpa, f32, if (want_gem) nm * dh else 1);
        self.agg_gem_out = try mk(ctx, &made, gpa, f32, if (want_gem) nm * dh else 1);

        const want_norm_parts = want_vn or want_mod or want_jk or want_ln or want_gem;
        const max_chunks = @max((@max(ne, @max(na, nm)) + 63) / 64, 1);
        self.norm_parts = try mk(ctx, &made, gpa, f32, if (want_norm_parts) max_chunks * @max(dh, wo_in) else 1);
        self.norm_parts_b = try mk(ctx, &made, gpa, f32, if (want_ln) max_chunks * dh else 1);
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
                const n = if (comptime std.mem.eql(u8, f, "z")) (if (self.arch.activation == .relu and !self.arch.isModern()) @min(list.len, 1) else list.len) else list.len;
                for (list[0..n]) |b| b.deinit();
                self.gpa.free(list);
            }
        }
        for (&self.inputs) |*in| in.deinit();
        self.gpa.free(self.host_batch);
        self.gpa.free(self.host_loss_slots);
    }

    fn enc(self: *const Self) Enc {
        return .{ .ctx = self.ctx };
    }

    // --- host transfers (each drains the queue first) ----------------------

    pub fn setParams(self: *Self, params: []const f32, bn_mean: []const f32, bn_var: []const f32) !void {
        try self.ctx.drain();
        try self.ctx.writeBufAsync(f32, self.params, 0, params);
        try self.ctx.writeBufAsync(f32, self.bn_mean, 0, bn_mean);
        try self.ctx.writeBufAsync(f32, self.bn_var, 0, bn_var);
        try self.ctx.syncUploads();
    }

    pub fn resetOptimizer(self: *Self) !void {
        try self.ctx.drain();
        try self.ctx.zeroBuf(f32, self.m1, 0, self.layout.total);
        try self.ctx.zeroBuf(f32, self.m2, 0, self.layout.total);
    }

    pub fn readParams(self: *Self, params: []f32, bn_mean: []f32, bn_var: []f32) !void {
        try self.ctx.drain();
        try self.ctx.readBuf(f32, params, self.params, 0);
        try self.ctx.readBuf(f32, bn_mean, self.bn_mean, 0);
        try self.ctx.readBuf(f32, bn_var, self.bn_var, 0);
    }

    pub fn readGrad(self: *Self, grad: []f32) !void {
        try self.ctx.drain();
        try self.ctx.readBuf(f32, grad, self.grad, 0);
    }

    /// The loss totals of steps `0..n` of the epoch (after a drain).
    pub fn lossSlots(self: *Self, n: usize) ![]const f32 {
        try self.ctx.drain();
        try self.ctx.readBuf(f32, self.host_loss_slots[0..n], self.loss_slots, 0);
        return self.host_loss_slots[0..n];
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
        const v_bytes = std.mem.sliceAsBytes(g.V[0 .. g.n_atoms * a.d_v]);
        const e_bytes = std.mem.sliceAsBytes(g.E[0 .. g.n_edges * a.d_e]);
        const src_bytes = std.mem.sliceAsBytes(g.src);
        const dst_bytes = std.mem.sliceAsBytes(g.dst);
        const rev_bytes = std.mem.sliceAsBytes(g.rev);
        const mol_start_bytes = std.mem.sliceAsBytes(g.mol_start);
        const in_start_bytes = std.mem.sliceAsBytes(g.in_start);
        const in_list_bytes = std.mem.sliceAsBytes(g.in_list);
        const out_start_bytes = std.mem.sliceAsBytes(g.out_start);
        const out_list_bytes = std.mem.sliceAsBytes(g.out_list);
        const batch_len = g.n_atoms * @sizeOf(u32);
        const edge_batch_bytes = std.mem.sliceAsBytes(g.edge_batch);
        const y_bytes = std.mem.sliceAsBytes(y);
        const w_bytes = std.mem.sliceAsBytes(w);

        var offs: [14]usize = undefined;
        var off: usize = 0;
        const allocSub = struct {
            fn f(slab: Buffer, o: *usize, byte_len: usize, slot_off: *usize) Buffer {
                slot_off.* = o.*;
                const span = @max(byte_len, 16);
                const sub = slab.sub(o.*, span);
                o.* += align256(span);
                return sub;
            }
        }.f;
        in.V = allocSub(in.slab, &off, v_bytes.len, &offs[0]);
        in.E = allocSub(in.slab, &off, e_bytes.len, &offs[1]);
        in.src = allocSub(in.slab, &off, src_bytes.len, &offs[2]);
        in.dst = allocSub(in.slab, &off, dst_bytes.len, &offs[3]);
        in.rev = allocSub(in.slab, &off, rev_bytes.len, &offs[4]);
        in.batch = allocSub(in.slab, &off, batch_len, &offs[5]);
        in.edge_batch = allocSub(in.slab, &off, edge_batch_bytes.len, &offs[6]);
        in.mol_start = allocSub(in.slab, &off, mol_start_bytes.len, &offs[7]);
        in.in_start = allocSub(in.slab, &off, in_start_bytes.len, &offs[8]);
        in.in_list = allocSub(in.slab, &off, in_list_bytes.len, &offs[9]);
        in.out_start = allocSub(in.slab, &off, out_start_bytes.len, &offs[10]);
        in.out_list = allocSub(in.slab, &off, out_list_bytes.len, &offs[11]);
        in.y = allocSub(in.slab, &off, y_bytes.len, &offs[12]);
        in.w = allocSub(in.slab, &off, w_bytes.len, &offs[13]);

        if (in.host_slab) |hs| {
            const dst_slice = hs.slice();
            const slices = [_][]const u8{ v_bytes, e_bytes, src_bytes, dst_bytes, rev_bytes };
            for (slices, 0..) |s, idx| if (s.len > 0) @memcpy(dst_slice[offs[idx] .. offs[idx] + s.len], s);
            const batch_u32: [*]u32 = @ptrCast(@alignCast(dst_slice.ptr + offs[5]));
            for (0..g.n_mols) |m| @memset(batch_u32[g.mol_start[m]..g.mol_start[m + 1]], @intCast(m));
            const slices2 = [_][]const u8{ edge_batch_bytes, mol_start_bytes, in_start_bytes, in_list_bytes, out_start_bytes, out_list_bytes, y_bytes, w_bytes };
            for (slices2, 6..) |s, idx| if (s.len > 0) @memcpy(dst_slice[offs[idx] .. offs[idx] + s.len], s);
            try self.ctx.writeBufAsync(u8, in.slab, 0, dst_slice[0..off]);
            try self.ctx.markUploadReady();
        } else {
            try self.ctx.writeBufAsync(u8, in.V, 0, v_bytes);
            try self.ctx.writeBufAsync(u8, in.E, 0, e_bytes);
            try self.ctx.writeBufAsync(u8, in.src, 0, src_bytes);
            try self.ctx.writeBufAsync(u8, in.dst, 0, dst_bytes);
            try self.ctx.writeBufAsync(u8, in.rev, 0, rev_bytes);
            for (0..g.n_mols) |m| @memset(self.host_batch[g.mol_start[m]..g.mol_start[m + 1]], @intCast(m));
            try self.ctx.writeBufAsync(u32, in.batch, 0, self.host_batch[0..g.n_atoms]);
            try self.ctx.writeBufAsync(u8, in.edge_batch, 0, edge_batch_bytes);
            try self.ctx.writeBufAsync(u8, in.mol_start, 0, mol_start_bytes);
            try self.ctx.writeBufAsync(u8, in.in_start, 0, in_start_bytes);
            try self.ctx.writeBufAsync(u8, in.in_list, 0, in_list_bytes);
            try self.ctx.writeBufAsync(u8, in.out_start, 0, out_start_bytes);
            try self.ctx.writeBufAsync(u8, in.out_list, 0, out_list_bytes);
            try self.ctx.writeBufAsync(u8, in.y, 0, y_bytes);
            try self.ctx.writeBufAsync(u8, in.w, 0, w_bytes);
            try self.ctx.syncUploads();
        }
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

    fn actParamsNoAct(self: *const Self, n: usize) ActParams {
        return .{
            .n = u(n),
            .kind = @backingInt(ActKind.identity),
            .q = 0,
            .q_from_buf = 0,
            .q_index = 0,
            .cols = 1,
            .has_res = 0,
            .has_drop = 0,
            .rate = self.arch.dropout,
            .key_lo = 0,
            .key_hi = 0,
            .write_x = 0,
        };
    }

    fn pnaKindArg(agg: net.Aggregation) u32 {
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
        switch (a.mp_type) {
            .dmpnn => {
                for (1..a.depth) |t| {
                    var hin = hcur;
                    if (a.undirected) {
                        hin = self.h_in[t];
                        e.undirected(hin, hcur, in.rev, ne, dh);
                    }
                    e.gatherSum(self.s_atoms, hin, ne, in.in_start, in.in_list, ne, na, dh);
                    e.edgeDiff(self.msg[t], self.s_atoms, in.src, hin, in.rev, ne, dh, na);
                    var p = ap;
                    p.has_res = 1;
                    p.write_x = @intFromBool(a.activation != .relu);
                    if (drop) p = withDrop(p, dropout.?.at(0, 1 + t));
                    try ctx.gemmAct(.of(self.z[t], 0, ne, dh), .of(self.msg[t], 0, ne, dh), self.wT(l.w_h, dh, dh), if (l.b_h != null) .bias else .zero, self.biasVec(l.b_h), true, .{ .out = self.h[t], .res = self.h0, .mask = if (drop) self.drop_h[t] else null, .q_buf = self.params, .params = p });
                    hcur = self.h[t];
                }
                e.gatherSum(self.s_atoms, hcur, ne, in.in_start, in.in_list, ne, na, dh);
                e.concat(self.cm, in.V, self.s_atoms, na, a.d_v, dh);
                var p = self.actParams(na * dh);
                if (drop) p = withDrop(p, dropout.?.at(0, 100));
                p.write_x = @intFromBool(a.activation != .relu);
                try ctx.gemmAct(.of(self.a_pre, 0, na, dh), .of(self.cm, 0, na, a.d_v + dh), self.wT(l.w_o, dh, a.d_v + dh), .bias, .{ .buf = self.params, .off = l.b_o }, true, .{ .out = self.a_out, .mask = if (drop) self.drop_a else null, .q_buf = self.params, .params = p });
            },
            .jk_dmpnn => {
                e.gatherSum(self.hop_atoms.sub(0, @max(na * dh * 4, 1)), hcur, ne, in.in_start, in.in_list, ne, na, dh);
                for (1..a.depth) |t| {
                    const prev_hat = self.hop_atoms.sub((t - 1) * na * dh * 4, @max(na * dh * 4, 1));
                    e.edgeDiff(self.msg[t], prev_hat, in.src, hcur, in.rev, ne, dh, na);
                    var p = ap;
                    p.has_res = 1;
                    p.write_x = @intFromBool(a.activation != .relu);
                    if (drop) p = withDrop(p, dropout.?.at(0, 1 + t));
                    try ctx.gemmAct(.of(self.z[t], 0, ne, dh), .of(self.msg[t], 0, ne, dh), self.wT(l.w_h, dh, dh), if (l.b_h != null) .bias else .zero, self.biasVec(l.b_h), true, .{ .out = self.h[t], .res = self.h0, .mask = if (drop) self.drop_h[t] else null, .q_buf = self.params, .params = p });
                    hcur = self.h[t];
                    e.gatherSum(self.hop_atoms.sub(t * na * dh * 4, @max(na * dh * 4, 1)), hcur, ne, in.in_start, in.in_list, ne, na, dh);
                }
                e.hopSoftmaxFwd(self.hop_w, self.params, l.hop_logits.?, a.depth, dh);
                e.jkCombineFwd(self.m_jk, self.hop_atoms, self.hop_w, na, dh, a.depth);
                const hat0 = self.hop_atoms.sub(0, @max(na * dh * 4, 1));
                e.concatMpOut(self.cm, in.V, hat0, self.m_jk, null, in.batch, na, a.d_v, dh, true, false, nm);
                const wo_in = a.mpOutIn();
                if (drop) {
                    const p = withDrop(self.actParamsNoAct(na * dh), dropout.?.at(0, 100));
                    try ctx.gemmAct(.of(self.a_pre, 0, na, dh), .of(self.cm, 0, na, wo_in), self.wT(l.w_o, dh, wo_in), .bias, .{ .buf = self.params, .off = l.b_o }, true, .{ .out = self.a_out, .mask = self.drop_a, .params = p });
                } else {
                    try ctx.gemm(.of(self.a_out, 0, na, dh), .of(self.cm, 0, na, wo_in), self.wT(l.w_o, dh, wo_in), .bias, .{ .buf = self.params, .off = l.b_o });
                }
            },
            .vn_dmpnn => {
                for (0..nm) |m| e.copy(self.vn_g[0], m * dh, self.params, l.vn_init.?, dh);
                for (1..a.depth) |t| {
                    const step = t - 1;
                    e.gatherSum(self.s_atoms, hcur, ne, in.in_start, in.in_list, ne, na, dh);
                    e.edgeDiff(self.msg[t], self.s_atoms, in.src, hcur, in.rev, ne, dh, na);

                    e.aggregate(self.vn_in[step], self.s_atoms, in.mol_start, nm, na, dh, 0, 0);
                    e.addVec(self.vn_in[step], self.vn_g[step], null, nm * dh, true);
                    e.rmsNormFwd(self.vn_normed[step], self.vn_rrms[step], self.vn_in[step], self.params, l.vn_norm_w.?, nm, dh);
                    const ap_vn = self.actParams(nm * dh);
                    try ctx.gemmAct(.of(self.vn_mlp_pre[step], 0, nm, dh), .of(self.vn_normed[step], 0, nm, dh), self.wT(l.vn_mlp_w1.?, dh, dh), .bias, .{ .buf = self.params, .off = l.vn_mlp_b1.? }, true, .{ .out = self.vn_mlp_act[step], .q_buf = self.params, .params = ap_vn });
                    try ctx.gemm(.of(self.vn_bc, 0, nm, dh), .of(self.vn_mlp_act[step], 0, nm, dh), self.wT(l.vn_mlp_w2.?, dh, dh), .bias, .{ .buf = self.params, .off = l.vn_mlp_b2.? });
                    e.addVec(self.vn_g[step + 1], self.vn_g[step], self.vn_bc, nm * dh, false);

                    try ctx.gemm(.of(self.vn_bc, 0, nm, dh), .of(self.vn_g[step + 1], 0, nm, dh), self.wT(l.vn_to_edge.?, dh, dh), .zero, null);
                    try ctx.gemm(.of(self.z[t], 0, ne, dh), .of(self.msg[t], 0, ne, dh), self.wT(l.w_h, dh, dh), if (l.b_h != null) .bias else .zero, self.biasVec(l.b_h));
                    e.scatterAddIdx(self.z[t], self.vn_bc, in.edge_batch, ne, dh, nm);
                    var p = ap;
                    p.has_res = 1;
                    p.write_x = @intFromBool(a.activation != .relu);
                    if (drop) p = withDrop(p, dropout.?.at(0, 1 + t));
                    e.act(self.h[t], self.z[t], self.h0, if (drop) self.drop_h[t] else null, self.params, p);
                    hcur = self.h[t];
                }
                e.gatherSum(self.s_atoms, hcur, ne, in.in_start, in.in_list, ne, na, dh);
                e.concatMpOut(self.cm, in.V, self.s_atoms, null, self.vn_g[a.depth - 1], in.batch, na, a.d_v, dh, false, true, nm);
                const wo_in = a.mpOutIn();
                if (drop) {
                    const p = withDrop(self.actParamsNoAct(na * dh), dropout.?.at(0, 100));
                    try ctx.gemmAct(.of(self.a_pre, 0, na, dh), .of(self.cm, 0, na, wo_in), self.wT(l.w_o, dh, wo_in), .bias, .{ .buf = self.params, .off = l.b_o }, true, .{ .out = self.a_out, .mask = self.drop_a, .params = p });
                } else {
                    try ctx.gemm(.of(self.a_out, 0, na, dh), .of(self.cm, 0, na, wo_in), self.wT(l.w_o, dh, wo_in), .bias, .{ .buf = self.params, .off = l.b_o });
                }
            },
            .modern_dmpnn, .modern_novn => {
                const use_vn = a.usesVn();
                e.gatherSum(self.hop_atoms.sub(0, @max(na * dh * 4, 1)), hcur, ne, in.in_start, in.in_list, ne, na, dh);
                if (use_vn) {
                    for (0..nm) |m| e.copy(self.vn_g[0], m * dh, self.params, l.vn_init.?, dh);
                }
                for (0..a.depth - 1) |step| {
                    const t = step + 1;
                    const mv = self.hop_atoms.sub(step * na * dh * 4, @max(na * dh * 4, 1));
                    e.edgeDiff(self.msg[t], mv, in.src, hcur, in.rev, ne, dh, na);
                    e.rmsNormFwd(self.mod_normed[step], self.mod_rrms[step], self.msg[t], self.params, l.hop_norm_w[step], ne, dh);
                    e.act(self.mod_act[step], self.mod_normed[step], null, null, self.params, ap);
                    try ctx.gemm(.of(self.z[t], 0, ne, dh), .of(self.mod_act[step], 0, ne, dh), self.wT(l.hop_wh[step], dh, dh), .bias, .{ .buf = self.params, .off = l.hop_bh[step] });
                    try ctx.gemm(.of(self.z[t], 0, ne, dh), .of(self.h0, 0, ne, dh), self.wT(l.hop_w0[step], dh, dh), .accumulate, null);
                    if (use_vn) {
                        e.aggregate(self.vn_in[step], mv, in.mol_start, nm, na, dh, 0, 0);
                        e.addVec(self.vn_in[step], self.vn_g[step], null, nm * dh, true);
                        e.rmsNormFwd(self.vn_normed[step], self.vn_rrms[step], self.vn_in[step], self.params, l.vn_norms_w[step], nm, dh);
                        const ap_vn = self.actParams(nm * dh);
                        try ctx.gemmAct(.of(self.vn_mlp_pre[step], 0, nm, dh), .of(self.vn_normed[step], 0, nm, dh), self.wT(l.vn_mlps_w1[step], dh, dh), .bias, .{ .buf = self.params, .off = l.vn_mlps_b1[step] }, true, .{ .out = self.vn_mlp_act[step], .q_buf = self.params, .params = ap_vn });
                        try ctx.gemm(.of(self.vn_bc, 0, nm, dh), .of(self.vn_mlp_act[step], 0, nm, dh), self.wT(l.vn_mlps_w2[step], dh, dh), .bias, .{ .buf = self.params, .off = l.vn_mlps_b2[step] });
                        e.addVec(self.vn_g[step + 1], self.vn_g[step], self.vn_bc, nm * dh, false);
                        try ctx.gemm(.of(self.vn_bc, 0, nm, dh), .of(self.vn_g[step + 1], 0, nm, dh), self.wT(l.vn_to_edges[step], dh, dh), .zero, null);
                        e.scatterAddIdx(self.z[t], self.vn_bc, in.edge_batch, ne, dh, nm);
                    }
                    var p = ap;
                    p.write_x = 0;
                    if (drop) p = withDrop(p, dropout.?.at(0, 1 + t));
                    e.act(self.mod_upd[step], self.z[t], null, if (drop) self.drop_h[t] else null, self.params, p);
                    e.addVec(self.h[t], hcur, self.mod_upd[step], ne * dh, false);
                    hcur = self.h[t];
                    e.gatherSum(self.hop_atoms.sub(t * na * dh * 4, @max(na * dh * 4, 1)), hcur, ne, in.in_start, in.in_list, ne, na, dh);
                }
                e.hopSoftmaxFwd(self.hop_w, self.params, l.hop_logits.?, a.depth, dh);
                e.jkCombineFwd(self.m_jk, self.hop_atoms, self.hop_w, na, dh, a.depth);
                const hat0 = self.hop_atoms.sub(0, @max(na * dh * 4, 1));
                const g_fin: ?Buffer = if (use_vn) self.vn_g[a.depth - 1] else null;
                e.concatMpOut(self.cm, in.V, hat0, self.m_jk, g_fin, in.batch, na, a.d_v, dh, true, use_vn, nm);
                const wo_in = a.mpOutIn();
                e.rmsNormFwd(self.out_normed, self.out_rrms, self.cm, self.params, l.out_norm_w.?, na, wo_in);
                if (drop) {
                    const p = withDrop(self.actParamsNoAct(na * dh), dropout.?.at(0, 100));
                    try ctx.gemmAct(.of(self.a_pre, 0, na, dh), .of(self.out_normed, 0, na, wo_in), self.wT(l.w_o, dh, wo_in), .bias, .{ .buf = self.params, .off = l.b_o }, true, .{ .out = self.a_out, .mask = self.drop_a, .params = p });
                } else {
                    try ctx.gemm(.of(self.a_out, 0, na, dh), .of(self.out_normed, 0, na, wo_in), self.wT(l.w_o, dh, wo_in), .bias, .{ .buf = self.params, .off = l.b_o });
                }
            },
        }
        if (!a.aggregation.isLearned()) {
            const agg_kind: u32 = switch (a.aggregation) {
                .mean => 0,
                .sum => 1,
                .norm => 2,
                else => unreachable,
            };
            e.aggregate(self.g, self.a_out, in.mol_start, nm, na, dh, agg_kind, a.aggregation_norm);
        } else {
            const mult = a.aggregation.pnaFeatMult();
            const need_pna = a.aggregation == .pna_sum or a.aggregation.hasPnaLn();
            e.pnaStatsFwd(self.agg_sum, self.agg_mean, self.agg_max, self.agg_sd, self.a_out, in.mol_start, nm, dh, need_pna);
            switch (a.aggregation) {
                .mean_sum, .pna_sum => {
                    e.pnaPackFwd(self.agg_feat, self.agg_mean, self.agg_sum, self.agg_max, self.agg_sd, self.agg_sum, in.mol_start, nm, dh, pnaKindArg(a.aggregation));
                },
                .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced => {
                    e.layerNormFwd(self.agg_mn, self.agg_mr, self.agg_ms, self.agg_mean, self.params, l.agg_ln_mean_w.?, self.params, l.agg_ln_mean_b.?, nm, dh);
                    e.layerNormFwd(self.agg_mxn, self.agg_mxr, self.agg_mxs, self.agg_max, self.params, l.agg_ln_max_w.?, self.params, l.agg_ln_max_b.?, nm, dh);
                    e.layerNormFwd(self.agg_sdn, self.agg_sdr, self.agg_sds, self.agg_sd, self.params, l.agg_ln_std_w.?, self.params, l.agg_ln_std_b.?, nm, dh);
                    if (a.aggregation == .pna_dual_balanced) {
                        e.pnaAsinhFwd(self.agg_lns_in, self.agg_sum, nm * dh);
                        e.layerNormFwd(self.agg_lns_out, self.agg_lsr, self.agg_lss, self.agg_lns_in, self.params, l.agg_ln_sum_w.?, self.params, l.agg_ln_sum_b.?, nm, dh);
                    }
                    e.pnaPackFwd(self.agg_feat, self.agg_mn, self.agg_sum, self.agg_mxn, self.agg_sdn, self.agg_lns_out, in.mol_start, nm, dh, pnaKindArg(a.aggregation));
                },
                .gated_attn_sum => {
                    const d_mid = dh / 2;
                    const silu_p: ActParams = .{ .n = u(na * d_mid), .kind = @backingInt(ActKind.silu), .q = 0, .q_from_buf = 0, .q_index = 0, .cols = 1, .has_res = 0, .has_drop = 0, .rate = 0, .key_lo = 0, .key_hi = 0, .write_x = 1 };
                    try ctx.gemmAct(.of(self.agg_gate_pre, 0, na, d_mid), .of(self.a_out, 0, na, dh), self.wT(l.agg_gate_w1.?, d_mid, dh), .bias, .{ .buf = self.params, .off = l.agg_gate_b1.? }, true, .{ .out = self.agg_gate_act, .params = silu_p });
                    try ctx.gemm(.of(self.agg_scores, 0, na, 4), .of(self.agg_gate_act, 0, na, d_mid), self.wT(l.agg_gate_w2.?, 4, d_mid), .bias, .{ .buf = self.params, .off = l.agg_gate_b2.? });
                    try ctx.gemm(.of(self.agg_val, 0, na, dh), .of(self.a_out, 0, na, dh), self.wT(l.agg_val_w.?, dh, dh), .bias, .{ .buf = self.params, .off = l.agg_val_b.? });
                    e.gatedAttnPoolFwd(self.agg_feat, self.agg_alpha, self.agg_smax, self.agg_scores, self.agg_val, self.a_out, self.agg_sum, in.mol_start, nm, na, dh);
                },
                .gem_sum => {
                    e.gemPoolFwd(self.agg_feat, self.agg_gem_sp, self.agg_gem_msp, self.agg_gem_out, self.a_out, self.agg_sum, self.params, l.agg_p_logit.?, in.mol_start, nm, dh);
                },
                else => unreachable,
            }
            const proj_in = mult * dh;
            try ctx.gemm(.of(self.g, 0, nm, dh), .of(self.agg_feat, 0, nm, proj_in), self.wT(l.agg_proj_w.?, dh, proj_in), .bias, .{ .buf = self.params, .off = l.agg_proj_b.? });
        }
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
                if (comptime @import("cuda.zig").enabled) {
                    ctx.dispatchGroups2(.bn_train, .{ .width = (dh + 31) / 32 }, 32, 16);
                } else {
                    ctx.dispatch1(.bn_train, dh);
                }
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
        if (a.depth == 1 and !a.isModern()) {
            e.fill(self.grad, l.w_h, dh * dh, 0);
            if (l.b_h) |o| e.fill(self.grad, o, dh, 0);
            if (a.mp_type == .vn_dmpnn) {
                e.fill(self.grad, l.vn_norm_w.?, dh, 0);
                e.fill(self.grad, l.vn_mlp_w1.?, dh * dh, 0);
                e.fill(self.grad, l.vn_mlp_b1.?, dh, 0);
                e.fill(self.grad, l.vn_mlp_w2.?, dh * dh, 0);
                e.fill(self.grad, l.vn_mlp_b2.?, dh, 0);
                e.fill(self.grad, l.vn_to_edge.?, dh * dh, 0);
            }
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
            const dx = if (dy.same(self.d_a)) self.d_b else self.d_a;
            try ctx.gemm(.of(dx, 0, nm, in_w), .of(dy, 0, nm, out_w), self.wm(l.ffn_w[k], out_w, in_w), .zero, null);
            if (k > 0) self.actBwd(dx, .in_place, self.f_pre[k - 1], self.f_in[k], if (drop) self.drop_f[k] else null, null, .none, nm * in_w, in_w, &prelu_slot);
            dy = dx;
        }
        var dg = dy;
        if (a.batch_norm) {
            dg = if (dy.same(self.d_a)) self.d_b else self.d_a;
            ctx.setBuf(dy, 0, 0);
            ctx.setBuf(dg, 0, 1);
            ctx.setBuf(self.bn_xhat, 0, 2);
            ctx.setBuf(self.bn_inv, 0, 3);
            ctx.setBuf(self.params, 0, 4);
            ctx.setBuf(self.grad, 0, 5);
            ctx.setVal(Bn{ .n = u(nm), .w = u(dh), .gamma_off = u(l.bn_w.?), .beta_off = u(l.bn_b.?) }, 6);
            if (comptime @import("cuda.zig").enabled) {
                ctx.dispatchGroups2(.bn_bwd, .{ .width = (dh + 31) / 32 }, 32, 16);
            } else {
                ctx.dispatch1(.bn_bwd, dh);
            }
        }
        // Aggregation.
        if (!a.aggregation.isLearned()) {
            const agg_kind: u32 = switch (a.aggregation) {
                .mean => 0,
                .sum => 1,
                .norm => 2,
                else => unreachable,
            };
            ctx.setBuf(self.d_atoms, 0, 0);
            ctx.setBuf(dg, 0, 1);
            ctx.setBuf(in.mol_start, 0, 2);
            ctx.setBuf(in.batch, 0, 3);
            ctx.setVal(Agg{ .n_mols = u(nm), .w = u(dh), .kind = agg_kind, .norm = a.aggregation_norm, .n_atoms = u(na) }, 4);
            e.rows2(.aggregate_bwd, dh, na);
        } else {
            const mult = a.aggregation.pnaFeatMult();
            const proj_in = mult * dh;
            try ctx.gemm(.of(self.grad, l.agg_proj_w.?, dh, proj_in), .transposeOf(dg, 0, nm, dh), .of(self.agg_feat, 0, nm, proj_in), .zero, null);
            e.colsum(self.grad, l.agg_proj_b.?, dg, nm, dh, false);
            try ctx.gemm(.of(self.d_agg_feat, 0, nm, proj_in), .of(dg, 0, nm, dh), self.wm(l.agg_proj_w.?, dh, proj_in), .zero, null);
            switch (a.aggregation) {
                .mean_sum => {
                    e.pnaUnpackBwd(self.d_agg_mean, self.d_agg_mx, self.d_agg_sd, self.d_agg_sum, self.d_agg_lns, self.d_agg_feat, self.agg_sum, in.mol_start, nm, dh, 0);
                    e.pnaAtomsBwd(self.d_atoms, self.a_out, in.batch, in.mol_start, self.agg_mean, self.agg_max, self.agg_sd, self.d_agg_mean, self.d_agg_sum, self.d_agg_mx, self.d_agg_sd, na, nm, dh, false);
                },
                .pna_sum => {
                    e.pnaUnpackBwd(self.d_agg_mean, self.d_agg_mx, self.d_agg_sd, self.d_agg_sum, self.d_agg_lns, self.d_agg_feat, self.agg_sum, in.mol_start, nm, dh, 1);
                    e.pnaAtomsBwd(self.d_atoms, self.a_out, in.batch, in.mol_start, self.agg_mean, self.agg_max, self.agg_sd, self.d_agg_mean, self.d_agg_sum, self.d_agg_mx, self.d_agg_sd, na, nm, dh, true);
                },
                .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced => {
                    e.pnaUnpackBwd(self.d_agg_mn, self.d_agg_mxn, self.d_agg_sdn, self.d_agg_sum, self.d_agg_lns, self.d_agg_feat, self.agg_sum, in.mol_start, nm, dh, pnaKindArg(a.aggregation));
                    e.layerNormBwd(self.d_agg_mean, self.grad, l.agg_ln_mean_w.?, self.grad, l.agg_ln_mean_b.?, self.norm_parts, self.norm_parts_b, self.d_agg_mn, self.agg_mean, self.params, l.agg_ln_mean_w.?, self.agg_mr, self.agg_ms, nm, dh, false);
                    e.layerNormBwd(self.d_agg_mx, self.grad, l.agg_ln_max_w.?, self.grad, l.agg_ln_max_b.?, self.norm_parts, self.norm_parts_b, self.d_agg_mxn, self.agg_max, self.params, l.agg_ln_max_w.?, self.agg_mxr, self.agg_mxs, nm, dh, false);
                    e.layerNormBwd(self.d_agg_sd, self.grad, l.agg_ln_std_w.?, self.grad, l.agg_ln_std_b.?, self.norm_parts, self.norm_parts_b, self.d_agg_sdn, self.agg_sd, self.params, l.agg_ln_std_w.?, self.agg_sdr, self.agg_sds, nm, dh, false);
                    if (a.aggregation == .pna_dual_balanced) {
                        e.layerNormBwd(self.d_agg_mn, self.grad, l.agg_ln_sum_w.?, self.grad, l.agg_ln_sum_b.?, self.norm_parts, self.norm_parts_b, self.d_agg_lns, self.agg_lns_in, self.params, l.agg_ln_sum_w.?, self.agg_lsr, self.agg_lss, nm, dh, false);
                        e.pnaAsinhBwd(self.d_agg_sum, self.d_agg_mn, self.agg_sum, nm * dh);
                    }
                    e.pnaAtomsBwd(self.d_atoms, self.a_out, in.batch, in.mol_start, self.agg_mean, self.agg_max, self.agg_sd, self.d_agg_mean, self.d_agg_sum, self.d_agg_mx, self.d_agg_sd, na, nm, dh, true);
                },
                .gated_attn_sum => {
                    const d_mid = dh / 2;
                    e.gatedAttnValBwd(self.d_agg_val, self.d_agg_feat, self.agg_alpha, in.batch, na, nm, dh);
                    e.gatedAttnScoresBwd(self.d_agg_scores, self.d_agg_feat, self.agg_alpha, self.agg_scores, self.agg_smax, self.agg_val, in.mol_start, nm, na, dh);
                    try ctx.gemm(.of(self.grad, l.agg_val_w.?, dh, dh), .transposeOf(self.d_agg_val, 0, na, dh), .of(self.a_out, 0, na, dh), .zero, null);
                    e.colsum(self.grad, l.agg_val_b.?, self.d_agg_val, na, dh, false);
                    try ctx.gemm(.of(self.d_atoms, 0, na, dh), .of(self.d_agg_val, 0, na, dh), self.wm(l.agg_val_w.?, dh, dh), .zero, null);

                    try ctx.gemm(.of(self.grad, l.agg_gate_w2.?, 4, d_mid), .transposeOf(self.d_agg_scores, 0, na, 4), .of(self.agg_gate_act, 0, na, d_mid), .zero, null);
                    e.colsum(self.grad, l.agg_gate_b2.?, self.d_agg_scores, na, 4, false);
                    try ctx.gemm(.of(self.d_agg_gate, 0, na, d_mid), .of(self.d_agg_scores, 0, na, 4), self.wm(l.agg_gate_w2.?, 4, d_mid), .zero, null);
                    {
                        const sp: ActBwdParams = .{ .n = u(na * d_mid), .kind = @backingInt(ActKind.silu), .q = 0, .q_from_buf = 0, .q_index = 0, .has_mask = 0, .acc_mode = 0, .prelu = 0, .w = u(d_mid) };
                        ctx.setBuf(self.d_agg_gate, 0, 0);
                        ctx.setBuf(self.agg_gate_pre, 0, 1);
                        ctx.setBuf(self.agg_gate_act, 0, 2);
                        ctx.setBuf(self.d_agg_gate, 0, 3);
                        ctx.setBuf(self.d_agg_gate, 0, 4);
                        ctx.setBuf(self.parts, 0, 5);
                        ctx.setBuf(self.params, 0, 6);
                        ctx.setVal(sp, 7);
                        ctx.setBuf(self.d_agg_gate, 0, 8);
                        ctx.setBuf(self.d_agg_gate, 0, 9);
                        ctx.setBuf(self.d_agg_gate, 0, 10);
                        ctx.setBuf(self.d_agg_gate, 0, 11);
                        ctx.dispatch1(.act_bwd, na * d_mid);
                    }
                    try ctx.gemm(.of(self.grad, l.agg_gate_w1.?, d_mid, dh), .transposeOf(self.d_agg_gate, 0, na, d_mid), .of(self.a_out, 0, na, dh), .zero, null);
                    e.colsum(self.grad, l.agg_gate_b1.?, self.d_agg_gate, na, d_mid, false);
                    try ctx.gemm(.of(self.d_atoms, 0, na, dh), .of(self.d_agg_gate, 0, na, d_mid), self.wm(l.agg_gate_w1.?, d_mid, dh), .accumulate, null);
                    // Add sum/20 gradient: reuse d_agg_mean to store df[:, dh..2*dh] * (1/20)? Simpler: scatterAddIdx of d_agg_sum!
                    e.pnaUnpackBwd(self.d_agg_mean, self.d_agg_mx, self.d_agg_sd, self.d_agg_sum, self.d_agg_lns, self.d_agg_feat, self.agg_sum, in.mol_start, nm, dh, 0);
                    e.scatterAddIdx(self.d_atoms, self.d_agg_sum, in.batch, na, dh, nm);
                },
                .gem_sum => {
                    e.gemPoolBwd(self.d_atoms, self.grad, l.agg_p_logit.?, self.norm_parts, self.a_out, self.d_agg_feat, self.params, l.agg_p_logit.?, self.agg_gem_sp, self.agg_gem_msp, self.agg_gem_out, in.mol_start, nm, dh);
                },
                else => unreachable,
            }
        }
        const d_ao = self.d_atoms;
        switch (a.mp_type) {
            .dmpnn => {
                self.actBwd(d_ao, .in_place, if (a.activation == .relu) self.a_out else self.a_pre, self.a_out, if (drop) self.drop_a else null, null, .none, na * dh, dh, &prelu_slot);
                try ctx.gemm(.of(self.grad, l.w_o, dh, a.d_v + dh), .transposeOf(d_ao, 0, na, dh), .of(self.cm, 0, na, a.d_v + dh), .zero, null);
                e.colsum(self.grad, l.b_o, d_ao, na, dh, false);
                const wo_m: Mat = .{ .buf = self.params, .off = l.w_o + a.d_v, .rows = dh, .cols = dh, .ld = a.d_v + dh };
                try ctx.gemm(.of(self.d_mv, 0, na, dh), .of(d_ao, 0, na, dh), wo_m, .zero, null);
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
                    const dm = if (dh_cur.same(self.d_e1)) self.d_e2 else self.d_e1;
                    try ctx.gemm(.of(dm, 0, ne, dh), .of(dz, 0, ne, dh), self.wm(l.w_h, dh, dh), .zero, null);
                    const ds = self.d_atoms;
                    e.gatherSum(ds, dm, ne, in.out_start, in.out_list, ne, na, dh);
                    if (a.undirected) {
                        e.edgeDiff(dz, ds, in.dst, dm, in.rev, ne, dh, na);
                        src = .{ .undirected = .{ .s = dz, .rev = in.rev, .n_rev = ne } };
                        dh_cur = dm;
                    } else {
                        src = .{ .edge_diff = .{ .s = ds, .idx = in.dst, .h2 = dm, .rev = in.rev, .n_idx = na, .n_rev = ne } };
                        dh_cur = dz;
                    }
                }
                self.actBwd(dh_cur, src, self.h0, self.h[0], null, self.d_h0, if (a.depth == 1) .set else .add, ne * dh, dh, &prelu_slot);
            },
            .jk_dmpnn => {
                if (drop) {
                    const p = ActBwdParams{ .n = u(na * dh), .kind = @backingInt(ActKind.identity), .q = 0, .q_from_buf = 0, .q_index = 0, .has_mask = 1, .acc_mode = 0, .prelu = 0, .w = u(dh) };
                    ctx.setBuf(d_ao, 0, 0);
                    ctx.setBuf(d_ao, 0, 1);
                    ctx.setBuf(d_ao, 0, 2);
                    ctx.setBuf(self.drop_a, 0, 3);
                    ctx.setBuf(d_ao, 0, 4);
                    ctx.setBuf(self.parts, 0, 5);
                    ctx.setBuf(self.params, 0, 6);
                    ctx.setVal(p, 7);
                    ctx.setBuf(d_ao, 0, 8);
                    ctx.setBuf(d_ao, 0, 9);
                    ctx.setBuf(d_ao, 0, 10);
                    ctx.setBuf(d_ao, 0, 11);
                    ctx.dispatch1(.act_bwd, na * dh);
                }
                const wo_in = a.d_v + 2 * dh;
                try ctx.gemm(.of(self.grad, l.w_o, dh, wo_in), .transposeOf(d_ao, 0, na, dh), .of(self.cm, 0, na, wo_in), .zero, null);
                e.colsum(self.grad, l.b_o, d_ao, na, dh, false);
                const wo_h0: Mat = .{ .buf = self.params, .off = l.w_o + a.d_v, .rows = dh, .cols = dh, .ld = wo_in };
                const wo_mjk: Mat = .{ .buf = self.params, .off = l.w_o + a.d_v + dh, .rows = dh, .cols = dh, .ld = wo_in };
                try ctx.gemm(.of(self.d_h0a, 0, na, dh), .of(d_ao, 0, na, dh), wo_h0, .zero, null);
                try ctx.gemm(.of(self.d_mjk, 0, na, dh), .of(d_ao, 0, na, dh), wo_mjk, .zero, null);
                e.jkCombineBwdHop(self.d_hop_w, self.norm_parts, self.d_mjk, self.hop_atoms, na, dh, a.depth);
                e.fill(self.grad, l.hop_logits.?, a.depth * dh, 0);
                e.hopSoftmaxBwd(self.grad, l.hop_logits.?, self.d_hop_w, self.hop_w, a.depth, dh);

                var dh_cur = self.d_e1;
                e.fill(dh_cur, 0, ne * dh, 0);
                e.fill(self.d_h0, 0, ne * dh, 0);
                var t = a.depth;
                while (t > 1) {
                    t -= 1;
                    const first = t == a.depth - 1;
                    const ds = self.d_atoms;
                    e.jkAtomsBwd(ds, self.d_mjk, self.hop_w, self.d_h0a, na, dh, a.depth, t);
                    e.scatterAddIdx(dh_cur, ds, in.dst, ne, dh, na);
                    const pre = if (a.activation == .relu) self.h[t] else self.z[t];
                    self.actBwd(dh_cur, .in_place, pre, self.h[t], if (drop) self.drop_h[t] else null, self.d_h0, .add, ne * dh, dh, &prelu_slot);
                    const dz = dh_cur;
                    try ctx.gemm(.of(self.grad, l.w_h, dh, dh), .transposeOf(dz, 0, ne, dh), .of(self.msg[t], 0, ne, dh), if (first) .zero else .accumulate, null);
                    if (l.b_h) |o| e.colsum(self.grad, o, dz, ne, dh, !first);
                    const dm = if (dh_cur.same(self.d_e1)) self.d_e2 else self.d_e1;
                    try ctx.gemm(.of(dm, 0, ne, dh), .of(dz, 0, ne, dh), self.wm(l.w_h, dh, dh), .zero, null);
                    const ds_back = self.d_atoms;
                    e.gatherSum(ds_back, dm, ne, in.out_start, in.out_list, ne, na, dh);
                    e.edgeDiff(dz, ds_back, in.dst, dm, in.rev, ne, dh, na);
                    dh_cur = dz;
                }
                const ds0 = self.d_atoms;
                e.jkAtomsBwd(ds0, self.d_mjk, self.hop_w, self.d_h0a, na, dh, a.depth, 0);
                e.scatterAddIdx(dh_cur, ds0, in.dst, ne, dh, na);
                self.actBwd(dh_cur, .in_place, self.h0, self.h[0], null, self.d_h0, .add, ne * dh, dh, &prelu_slot);
            },
            .vn_dmpnn => {
                if (drop) {
                    const p = ActBwdParams{ .n = u(na * dh), .kind = @backingInt(ActKind.identity), .q = 0, .q_from_buf = 0, .q_index = 0, .has_mask = 1, .acc_mode = 0, .prelu = 0, .w = u(dh) };
                    ctx.setBuf(d_ao, 0, 0);
                    ctx.setBuf(d_ao, 0, 1);
                    ctx.setBuf(d_ao, 0, 2);
                    ctx.setBuf(self.drop_a, 0, 3);
                    ctx.setBuf(d_ao, 0, 4);
                    ctx.setBuf(self.parts, 0, 5);
                    ctx.setBuf(self.params, 0, 6);
                    ctx.setVal(p, 7);
                    ctx.setBuf(d_ao, 0, 8);
                    ctx.setBuf(d_ao, 0, 9);
                    ctx.setBuf(d_ao, 0, 10);
                    ctx.setBuf(d_ao, 0, 11);
                    ctx.dispatch1(.act_bwd, na * dh);
                }
                const wo_in = a.d_v + 2 * dh;
                try ctx.gemm(.of(self.grad, l.w_o, dh, wo_in), .transposeOf(d_ao, 0, na, dh), .of(self.cm, 0, na, wo_in), .zero, null);
                e.colsum(self.grad, l.b_o, d_ao, na, dh, false);
                const wo_s: Mat = .{ .buf = self.params, .off = l.w_o + a.d_v, .rows = dh, .cols = dh, .ld = wo_in };
                const wo_g: Mat = .{ .buf = self.params, .off = l.w_o + a.d_v + dh, .rows = dh, .cols = dh, .ld = wo_in };
                try ctx.gemm(.of(self.d_mv, 0, na, dh), .of(d_ao, 0, na, dh), wo_s, .zero, null);
                try ctx.gemm(.of(self.d_atoms, 0, na, dh), .of(d_ao, 0, na, dh), wo_g, .zero, null);
                e.aggregate(self.d_vn_m, self.d_atoms, in.mol_start, nm, na, dh, 1, 0);
                var dh_cur = self.d_e1;
                e.gatherRows(dh_cur, self.d_mv, na, in.dst, ne, dh);
                e.fill(self.d_h0, 0, ne * dh, 0);

                var t = a.depth;
                while (t > 1) {
                    t -= 1;
                    const step = t - 1;
                    const first = t == a.depth - 1;
                    const pre = if (a.activation == .relu) self.h[t] else self.z[t];
                    self.actBwd(dh_cur, .in_place, pre, self.h[t], if (drop) self.drop_h[t] else null, self.d_h0, .add, ne * dh, dh, &prelu_slot);
                    const dz = dh_cur;
                    try ctx.gemm(.of(self.grad, l.w_h, dh, dh), .transposeOf(dz, 0, ne, dh), .of(self.msg[t], 0, ne, dh), if (first) .zero else .accumulate, null);
                    if (l.b_h) |o| e.colsum(self.grad, o, dz, ne, dh, !first);

                    e.edgeToMolSum(self.d_edge_mol, dz, in.mol_start, in.out_start, in.out_list, nm, dh);
                    try ctx.gemm(.of(self.grad, l.vn_to_edge.?, dh, dh), .transposeOf(self.d_edge_mol, 0, nm, dh), .of(self.vn_g[step + 1], 0, nm, dh), if (first) .zero else .accumulate, null);
                    try ctx.gemm(.of(self.d_vn_m, 0, nm, dh), .of(self.d_edge_mol, 0, nm, dh), self.wm(l.vn_to_edge.?, dh, dh), .accumulate, null);

                    try ctx.gemm(.of(self.grad, l.vn_mlp_w2.?, dh, dh), .transposeOf(self.d_vn_m, 0, nm, dh), .of(self.vn_mlp_act[step], 0, nm, dh), if (first) .zero else .accumulate, null);
                    e.colsum(self.grad, l.vn_mlp_b2.?, self.d_vn_m, nm, dh, !first);
                    try ctx.gemm(.of(self.d_vn_act, 0, nm, dh), .of(self.d_vn_m, 0, nm, dh), self.wm(l.vn_mlp_w2.?, dh, dh), .zero, null);
                    self.actBwd(self.d_vn_act, .in_place, self.vn_mlp_pre[step], self.vn_mlp_act[step], null, null, .none, nm * dh, dh, &prelu_slot);
                    try ctx.gemm(.of(self.grad, l.vn_mlp_w1.?, dh, dh), .transposeOf(self.d_vn_act, 0, nm, dh), .of(self.vn_normed[step], 0, nm, dh), if (first) .zero else .accumulate, null);
                    e.colsum(self.grad, l.vn_mlp_b1.?, self.d_vn_act, nm, dh, !first);
                    try ctx.gemm(.of(self.d_vn_norm, 0, nm, dh), .of(self.d_vn_act, 0, nm, dh), self.wm(l.vn_mlp_w1.?, dh, dh), .zero, null);
                    e.rmsNormBwd(self.d_vn_in, self.grad, l.vn_norm_w.?, self.norm_parts, self.d_vn_norm, self.vn_in[step], self.params, l.vn_norm_w.?, self.vn_rrms[step], nm, dh, !first);
                    e.addVec(self.d_vn_m, self.d_vn_in, null, nm * dh, true);

                    const dm = if (dh_cur.same(self.d_e1)) self.d_e2 else self.d_e1;
                    try ctx.gemm(.of(dm, 0, ne, dh), .of(dz, 0, ne, dh), self.wm(l.w_h, dh, dh), .zero, null);
                    const ds = self.d_atoms;
                    e.gatherSum(ds, dm, ne, in.out_start, in.out_list, ne, na, dh);
                    e.atomMolMeanAdd(ds, self.d_vn_in, in.mol_start, in.batch, na, dh, nm);
                    e.edgeDiff(dz, ds, in.dst, dm, in.rev, ne, dh, na);
                    dh_cur = dz;
                }
                e.colsum(self.grad, l.vn_init.?, self.d_vn_m, nm, dh, false);
                self.actBwd(dh_cur, .in_place, self.h0, self.h[0], null, self.d_h0, .add, ne * dh, dh, &prelu_slot);
            },
            .modern_dmpnn, .modern_novn => {
                const use_vn = a.usesVn();
                const wo_in = a.mpOutIn();
                if (drop) {
                    const p = ActBwdParams{ .n = u(na * dh), .kind = @backingInt(ActKind.identity), .q = 0, .q_from_buf = 0, .q_index = 0, .has_mask = 1, .acc_mode = 0, .prelu = 0, .w = u(dh) };
                    ctx.setBuf(d_ao, 0, 0);
                    ctx.setBuf(d_ao, 0, 1);
                    ctx.setBuf(d_ao, 0, 2);
                    ctx.setBuf(self.drop_a, 0, 3);
                    ctx.setBuf(d_ao, 0, 4);
                    ctx.setBuf(self.parts, 0, 5);
                    ctx.setBuf(self.params, 0, 6);
                    ctx.setVal(p, 7);
                    ctx.setBuf(d_ao, 0, 8);
                    ctx.setBuf(d_ao, 0, 9);
                    ctx.setBuf(d_ao, 0, 10);
                    ctx.setBuf(d_ao, 0, 11);
                    ctx.dispatch1(.act_bwd, na * dh);
                }
                try ctx.gemm(.of(self.grad, l.w_o, dh, wo_in), .transposeOf(d_ao, 0, na, dh), .of(self.out_normed, 0, na, wo_in), .zero, null);
                e.colsum(self.grad, l.b_o, d_ao, na, dh, false);
                try ctx.gemm(.of(self.d_out_cm, 0, na, wo_in), .of(d_ao, 0, na, dh), self.wm(l.w_o, dh, wo_in), .zero, null);
                e.rmsNormBwd(self.d_out_raw, self.grad, l.out_norm_w.?, self.norm_parts, self.d_out_cm, self.cm, self.params, l.out_norm_w.?, self.out_rrms, na, wo_in, false);
                e.splitMpOut(self.d_h0a, self.d_mjk, if (use_vn) self.d_atoms else null, self.d_out_raw, na, a.d_v, dh, true, use_vn, nm);
                if (use_vn) e.aggregate(self.d_vn_m, self.d_atoms, in.mol_start, nm, na, dh, 1, 0);

                e.jkCombineBwdHop(self.d_hop_w, self.norm_parts, self.d_mjk, self.hop_atoms, na, dh, a.depth);
                e.fill(self.grad, l.hop_logits.?, a.depth * dh, 0);
                e.hopSoftmaxBwd(self.grad, l.hop_logits.?, self.d_hop_w, self.hop_w, a.depth, dh);

                const dh_acc = self.d_e1;
                e.fill(dh_acc, 0, ne * dh, 0);
                e.fill(self.d_h0, 0, ne * dh, 0);

                var step_rev = a.depth - 1;
                while (step_rev > 0) {
                    step_rev -= 1;
                    const t = step_rev + 1;
                    e.jkAtomsBwd(self.d_atoms, self.d_mjk, self.hop_w, self.d_h0a, na, dh, a.depth, t);
                    e.scatterAddIdx(dh_acc, self.d_atoms, in.dst, ne, dh, na);

                    e.copy(self.d_mod_upd, 0, dh_acc, 0, ne * dh);
                    self.actBwd(self.d_mod_upd, .in_place, self.z[t], self.mod_upd[step_rev], if (drop) self.drop_h[t] else null, null, .none, ne * dh, dh, &prelu_slot);

                    try ctx.gemm(.of(self.grad, l.hop_wh[step_rev], dh, dh), .transposeOf(self.d_mod_upd, 0, ne, dh), .of(self.mod_act[step_rev], 0, ne, dh), .zero, null);
                    e.colsum(self.grad, l.hop_bh[step_rev], self.d_mod_upd, ne, dh, false);
                    try ctx.gemm(.of(self.grad, l.hop_w0[step_rev], dh, dh), .transposeOf(self.d_mod_upd, 0, ne, dh), .of(self.h0, 0, ne, dh), .zero, null);
                    try ctx.gemm(.of(self.d_h0, 0, ne, dh), .of(self.d_mod_upd, 0, ne, dh), self.wm(l.hop_w0[step_rev], dh, dh), .accumulate, null);

                    if (use_vn) {
                        e.edgeToMolSum(self.d_edge_mol, self.d_mod_upd, in.mol_start, in.out_start, in.out_list, nm, dh);
                        try ctx.gemm(.of(self.grad, l.vn_to_edges[step_rev], dh, dh), .transposeOf(self.d_edge_mol, 0, nm, dh), .of(self.vn_g[step_rev + 1], 0, nm, dh), .zero, null);
                        try ctx.gemm(.of(self.d_vn_m, 0, nm, dh), .of(self.d_edge_mol, 0, nm, dh), self.wm(l.vn_to_edges[step_rev], dh, dh), .accumulate, null);

                        try ctx.gemm(.of(self.grad, l.vn_mlps_w2[step_rev], dh, dh), .transposeOf(self.d_vn_m, 0, nm, dh), .of(self.vn_mlp_act[step_rev], 0, nm, dh), .zero, null);
                        e.colsum(self.grad, l.vn_mlps_b2[step_rev], self.d_vn_m, nm, dh, false);
                        try ctx.gemm(.of(self.d_vn_act, 0, nm, dh), .of(self.d_vn_m, 0, nm, dh), self.wm(l.vn_mlps_w2[step_rev], dh, dh), .zero, null);
                        self.actBwd(self.d_vn_act, .in_place, self.vn_mlp_pre[step_rev], self.vn_mlp_act[step_rev], null, null, .none, nm * dh, dh, &prelu_slot);
                        try ctx.gemm(.of(self.grad, l.vn_mlps_w1[step_rev], dh, dh), .transposeOf(self.d_vn_act, 0, nm, dh), .of(self.vn_normed[step_rev], 0, nm, dh), .zero, null);
                        e.colsum(self.grad, l.vn_mlps_b1[step_rev], self.d_vn_act, nm, dh, false);
                        try ctx.gemm(.of(self.d_vn_norm, 0, nm, dh), .of(self.d_vn_act, 0, nm, dh), self.wm(l.vn_mlps_w1[step_rev], dh, dh), .zero, null);
                        e.rmsNormBwd(self.d_vn_in, self.grad, l.vn_norms_w[step_rev], self.norm_parts, self.d_vn_norm, self.vn_in[step_rev], self.params, l.vn_norms_w[step_rev], self.vn_rrms[step_rev], nm, dh, false);
                        e.addVec(self.d_vn_m, self.d_vn_in, null, nm * dh, true);
                    }

                    try ctx.gemm(.of(self.d_mod_act, 0, ne, dh), .of(self.d_mod_upd, 0, ne, dh), self.wm(l.hop_wh[step_rev], dh, dh), .zero, null);
                    self.actBwd(self.d_mod_act, .in_place, self.mod_normed[step_rev], self.mod_act[step_rev], null, null, .none, ne * dh, dh, &prelu_slot);
                    e.rmsNormBwd(self.d_mod_me, self.grad, l.hop_norm_w[step_rev], self.norm_parts, self.d_mod_act, self.msg[t], self.params, l.hop_norm_w[step_rev], self.mod_rrms[step_rev], ne, dh, false);

                    e.gatherSum(self.d_atoms, self.d_mod_me, ne, in.out_start, in.out_list, ne, na, dh);
                    if (use_vn) e.atomMolMeanAdd(self.d_atoms, self.d_vn_in, in.mol_start, in.batch, na, dh, nm);
                    e.edgeDiff(self.d_e2, self.d_atoms, in.dst, self.d_mod_me, in.rev, ne, dh, na);
                    e.addVec(dh_acc, self.d_e2, null, ne * dh, true);
                }
                if (use_vn) e.colsum(self.grad, l.vn_init.?, self.d_vn_m, nm, dh, false);
                e.jkAtomsBwd(self.d_atoms, self.d_mjk, self.hop_w, self.d_h0a, na, dh, a.depth, 0);
                e.scatterAddIdx(dh_acc, self.d_atoms, in.dst, ne, dh, na);
                self.actBwd(dh_acc, .in_place, self.h0, self.h[0], null, self.d_h0, .add, ne * dh, dh, &prelu_slot);
            },
        }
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
