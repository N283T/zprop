//! The trainable chemprop `MPNN` (bond message passing, aggregation,
//! optional batch normalization, FFN predictor) with hand-written backward
//! passes. Generic over the float type: training runs in f32, as chemprop
//! does; the gradient checks of the tests run in f64.
//!
//! The forward pass follows `chemprop/nn/message_passing/base.py`,
//! `agg.py`, `ffn.py` and `models/model.py` operation by operation (the
//! residual is the pre-activation `H_0 = W_i x`; `tau(H_0 + W_h M)`;
//! dropout after every update and after the readout, before every FFN
//! layer but the first). `backward` is its derivative, written next to it.
//!
//! Every step is computed per output row or per output element in a fixed
//! order (matrix products in `gemm.zig`, sums over the edges into an atom
//! in edge order, column sums in row order), and the work is split into
//! tasks that each own their outputs, so the result does not depend on the
//! number of threads.

const std = @import("std");
const Allocator = std.mem.Allocator;
const gemm_mod = @import("gemm.zig");
const Team = @import("team.zig").Team;
const rng = @import("rng.zig");
const profile = @import("profile.zig");
const arch_ops = @import("arch_ops.zig");

/// Message passing backbone variants.
pub const MpType = enum {
    dmpnn,
    jk_dmpnn,
    vn_dmpnn,
    modern_dmpnn,
    modern_novn,
};

/// chemprop's `--activation` choices that zprop trains.
pub const Activation = union(enum) {
    relu,
    leaky_relu: f32,
    elu: f32,
    tanh,
    /// `nn.PReLU()`: one learned slope, shared by every place the
    /// activation is used (the CLI passes one module to the message
    /// passing and the FFN).
    prelu,
    silu,
    gelu,
};

pub const Aggregation = enum {
    mean,
    sum,
    norm,
    mean_sum,
    pna_sum,
    pna_log,
    pna_dual,
    pna_dual_smooth,
    pna_dual_balanced,
    gated_attn_sum,
    gem_sum,

    pub fn isLearned(self: Aggregation) bool {
        return switch (self) {
            .mean, .sum, .norm => false,
            else => true,
        };
    }

    pub fn pnaFeatMult(self: Aggregation) usize {
        return switch (self) {
            .mean_sum, .gated_attn_sum, .gem_sum => 2,
            .pna_sum, .pna_log => 4,
            .pna_dual, .pna_dual_smooth, .pna_dual_balanced => 5,
            .mean, .sum, .norm => 1,
        };
    }

    pub fn hasPnaLn(self: Aggregation) bool {
        return switch (self) {
            .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced => true,
            else => false,
        };
    }
};

pub const Task = enum { regression, classification, multiclass };

pub const Arch = struct {
    d_v: usize,
    d_e: usize,
    d_h: usize = 300,
    depth: usize = 3,
    mp_type: MpType = .dmpnn,
    /// `--message-bias`: biases on W_i and W_h.
    message_bias: bool = false,
    undirected: bool = false,
    activation: Activation = .relu,
    aggregation: Aggregation = .norm,
    aggregation_norm: f32 = 100,
    batch_norm: bool = false,
    /// Widths of the FFN's hidden layers.
    ffn_hidden: []const usize,
    dropout: f32 = 0,
    task: Task,
    n_tasks: usize,
    n_classes: usize = 0,

    /// Outputs of the last FFN layer.
    pub fn nOut(self: Arch) usize {
        return if (self.task == .multiclass) self.n_tasks * self.n_classes else self.n_tasks;
    }

    pub fn usesJk(self: Arch) bool {
        return switch (self.mp_type) {
            .jk_dmpnn, .modern_dmpnn, .modern_novn => true,
            else => false,
        };
    }

    pub fn usesVn(self: Arch) bool {
        return switch (self.mp_type) {
            .vn_dmpnn, .modern_dmpnn => true,
            else => false,
        };
    }

    pub fn isModern(self: Arch) bool {
        return self.mp_type == .modern_dmpnn or self.mp_type == .modern_novn;
    }

    pub fn mpOutIn(self: Arch) usize {
        return switch (self.mp_type) {
            .dmpnn => self.d_v + self.d_h,
            .jk_dmpnn, .vn_dmpnn, .modern_novn => self.d_v + 2 * self.d_h,
            .modern_dmpnn => self.d_v + 3 * self.d_h,
        };
    }

    pub fn hasReadoutAct(self: Arch) bool {
        return self.mp_type == .dmpnn;
    }
};

/// Where each parameter lives in the flat parameter buffer, in the order
/// of chemprop's state dict.
pub const Layout = struct {
    w_i: usize,
    b_i: ?usize,
    w_h: usize,
    b_h: ?usize,
    w_o: usize,
    b_o: usize,
    // JK / VN / Modern MP parameters (null/empty when unused).
    hop_logits: ?usize,
    vn_init: ?usize,
    vn_norm_w: ?usize,
    vn_mlp_w1: ?usize,
    vn_mlp_b1: ?usize,
    vn_mlp_w2: ?usize,
    vn_mlp_b2: ?usize,
    vn_to_edge: ?usize,
    hop_norm_w: []usize,
    hop_wh: []usize,
    hop_bh: []usize,
    hop_w0: []usize,
    vn_norms_w: []usize,
    vn_mlps_w1: []usize,
    vn_mlps_b1: []usize,
    vn_mlps_w2: []usize,
    vn_mlps_b2: []usize,
    vn_to_edges: []usize,
    out_norm_w: ?usize,
    // Learned aggregation parameters.
    agg_ln_mean_w: ?usize,
    agg_ln_mean_b: ?usize,
    agg_ln_max_w: ?usize,
    agg_ln_max_b: ?usize,
    agg_ln_std_w: ?usize,
    agg_ln_std_b: ?usize,
    agg_ln_sum_w: ?usize,
    agg_ln_sum_b: ?usize,
    agg_gate_w1: ?usize,
    agg_gate_b1: ?usize,
    agg_gate_w2: ?usize,
    agg_gate_b2: ?usize,
    agg_val_w: ?usize,
    agg_val_b: ?usize,
    agg_p_logit: ?usize,
    agg_proj_w: ?usize,
    agg_proj_b: ?usize,

    prelu: ?usize,
    bn_w: ?usize,
    bn_b: ?usize,
    /// FFN layer `l`: weight `out x in`, bias `out`.
    ffn_w: []usize,
    ffn_b: []usize,
    ffn_in: []usize,
    ffn_out: []usize,
    total: usize,

    pub fn init(gpa: Allocator, a: Arch) !Layout {
        if (a.depth == 0) return error.InvalidArch;
        if (a.aggregation == .gated_attn_sum and (a.d_h < 4 or a.d_h % 4 != 0)) return error.InvalidArch;
        var off: usize = 0;
        var l: Layout = .{
            .w_i = 0,
            .b_i = null,
            .w_h = 0,
            .b_h = null,
            .w_o = 0,
            .b_o = 0,
            .hop_logits = null,
            .vn_init = null,
            .vn_norm_w = null,
            .vn_mlp_w1 = null,
            .vn_mlp_b1 = null,
            .vn_mlp_w2 = null,
            .vn_mlp_b2 = null,
            .vn_to_edge = null,
            .hop_norm_w = &.{},
            .hop_wh = &.{},
            .hop_bh = &.{},
            .hop_w0 = &.{},
            .vn_norms_w = &.{},
            .vn_mlps_w1 = &.{},
            .vn_mlps_b1 = &.{},
            .vn_mlps_w2 = &.{},
            .vn_mlps_b2 = &.{},
            .vn_to_edges = &.{},
            .out_norm_w = null,
            .agg_ln_mean_w = null,
            .agg_ln_mean_b = null,
            .agg_ln_max_w = null,
            .agg_ln_max_b = null,
            .agg_ln_std_w = null,
            .agg_ln_std_b = null,
            .agg_ln_sum_w = null,
            .agg_ln_sum_b = null,
            .agg_gate_w1 = null,
            .agg_gate_b1 = null,
            .agg_gate_w2 = null,
            .agg_gate_b2 = null,
            .agg_val_w = null,
            .agg_val_b = null,
            .agg_p_logit = null,
            .agg_proj_w = null,
            .agg_proj_b = null,
            .prelu = null,
            .bn_w = null,
            .bn_b = null,
            .ffn_w = &.{},
            .ffn_b = &.{},
            .ffn_in = &.{},
            .ffn_out = &.{},
            .total = 0,
        };
        errdefer l.deinit(gpa);
        const take = struct {
            fn f(o: *usize, n: usize) usize {
                const at = o.*;
                o.* += n;
                return at;
            }
        }.f;
        const dh = a.d_h;
        l.w_i = take(&off, dh * (a.d_v + a.d_e));
        l.b_i = if (a.message_bias or a.isModern()) take(&off, dh) else null;

        if (!a.isModern()) {
            l.w_h = take(&off, dh * dh);
            l.b_h = if (a.message_bias) take(&off, dh) else null;
        } else {
            const hops = a.depth - 1;
            l.hop_norm_w = try gpa.alloc(usize, hops);
            l.hop_wh = try gpa.alloc(usize, hops);
            l.hop_bh = try gpa.alloc(usize, hops);
            l.hop_w0 = try gpa.alloc(usize, hops);
            for (0..hops) |s| {
                l.hop_norm_w[s] = take(&off, dh);
                l.hop_wh[s] = take(&off, dh * dh);
                l.hop_bh[s] = take(&off, dh);
                l.hop_w0[s] = take(&off, dh * dh);
            }
            if (a.usesVn()) {
                l.vn_init = take(&off, dh);
                l.vn_norms_w = try gpa.alloc(usize, hops);
                l.vn_mlps_w1 = try gpa.alloc(usize, hops);
                l.vn_mlps_b1 = try gpa.alloc(usize, hops);
                l.vn_mlps_w2 = try gpa.alloc(usize, hops);
                l.vn_mlps_b2 = try gpa.alloc(usize, hops);
                l.vn_to_edges = try gpa.alloc(usize, hops);
                for (0..hops) |s| {
                    l.vn_norms_w[s] = take(&off, dh);
                    l.vn_mlps_w1[s] = take(&off, dh * dh);
                    l.vn_mlps_b1[s] = take(&off, dh);
                    l.vn_mlps_w2[s] = take(&off, dh * dh);
                    l.vn_mlps_b2[s] = take(&off, dh);
                    l.vn_to_edges[s] = take(&off, dh * dh);
                }
            }
        }

        if (a.usesJk()) l.hop_logits = take(&off, a.depth * dh);
        if (a.mp_type == .vn_dmpnn) {
            l.vn_init = take(&off, dh);
            l.vn_norm_w = take(&off, dh);
            l.vn_mlp_w1 = take(&off, dh * dh);
            l.vn_mlp_b1 = take(&off, dh);
            l.vn_mlp_w2 = take(&off, dh * dh);
            l.vn_mlp_b2 = take(&off, dh);
            l.vn_to_edge = take(&off, dh * dh);
        }
        const wo_in = a.mpOutIn();
        if (a.isModern()) l.out_norm_w = take(&off, wo_in);
        l.w_o = take(&off, dh * wo_in);
        l.b_o = take(&off, dh);

        if (a.aggregation.isLearned()) {
            if (a.aggregation.hasPnaLn()) {
                l.agg_ln_mean_w = take(&off, dh);
                l.agg_ln_mean_b = take(&off, dh);
                l.agg_ln_max_w = take(&off, dh);
                l.agg_ln_max_b = take(&off, dh);
                l.agg_ln_std_w = take(&off, dh);
                l.agg_ln_std_b = take(&off, dh);
                if (a.aggregation == .pna_dual_balanced) {
                    l.agg_ln_sum_w = take(&off, dh);
                    l.agg_ln_sum_b = take(&off, dh);
                }
            } else if (a.aggregation == .gated_attn_sum) {
                const d_mid = dh / 2;
                l.agg_gate_w1 = take(&off, d_mid * dh);
                l.agg_gate_b1 = take(&off, d_mid);
                l.agg_gate_w2 = take(&off, 4 * d_mid);
                l.agg_gate_b2 = take(&off, 4);
                l.agg_val_w = take(&off, dh * dh);
                l.agg_val_b = take(&off, dh);
            } else if (a.aggregation == .gem_sum) {
                l.agg_p_logit = take(&off, dh);
            }
            const proj_in = a.aggregation.pnaFeatMult() * dh;
            l.agg_proj_w = take(&off, dh * proj_in);
            l.agg_proj_b = take(&off, dh);
        }

        l.prelu = if (a.activation == .prelu) take(&off, 1) else null;
        l.bn_w = if (a.batch_norm) take(&off, dh) else null;
        l.bn_b = if (a.batch_norm) take(&off, dh) else null;
        const n_layers = a.ffn_hidden.len + 1;
        l.ffn_w = try gpa.alloc(usize, n_layers);
        l.ffn_b = try gpa.alloc(usize, n_layers);
        l.ffn_in = try gpa.alloc(usize, n_layers);
        l.ffn_out = try gpa.alloc(usize, n_layers);
        for (0..n_layers) |k| {
            const in = if (k == 0) dh else a.ffn_hidden[k - 1];
            const out = if (k + 1 == n_layers) a.nOut() else a.ffn_hidden[k];
            l.ffn_in[k] = in;
            l.ffn_out[k] = out;
            l.ffn_w[k] = take(&off, in * out);
            l.ffn_b[k] = take(&off, out);
        }
        l.total = off;
        return l;
    }

    pub fn deinit(self: *Layout, gpa: Allocator) void {
        gpa.free(self.hop_norm_w);
        gpa.free(self.hop_wh);
        gpa.free(self.hop_bh);
        gpa.free(self.hop_w0);
        gpa.free(self.vn_norms_w);
        gpa.free(self.vn_mlps_w1);
        gpa.free(self.vn_mlps_b1);
        gpa.free(self.vn_mlps_w2);
        gpa.free(self.vn_mlps_b2);
        gpa.free(self.vn_to_edges);
        gpa.free(self.ffn_w);
        gpa.free(self.ffn_b);
        gpa.free(self.ffn_in);
        gpa.free(self.ffn_out);
    }
};

/// chemprop's initial weights for `torch.manual_seed(seed)`: every
/// `nn.Linear` in construction order (W_i, W_h, W_o, then the FFN
/// layers), PReLU 0.25, batch norm weight 1 and bias 0.
pub fn initParams(a: Arch, l: Layout, params: []f32, seed: u64) void {
    var g = rng.Mt19937.init(@truncate(seed));
    const dh = a.d_h;
    const dv_de = a.d_v + a.d_e;
    rng.linearInit(&g, params[l.w_i..][0 .. dh * dv_de], if (l.b_i) |o| params[o..][0..dh] else null, dv_de);
    if (!a.isModern()) {
        rng.linearInit(&g, params[l.w_h..][0 .. dh * dh], if (l.b_h) |o| params[o..][0..dh] else null, dh);
        if (l.vn_init) |o| {
            @memset(params[o..][0..dh], 0);
            @memset(params[l.vn_norm_w.?..][0..dh], 1);
            rng.linearInit(&g, params[l.vn_mlp_w1.?..][0 .. dh * dh], params[l.vn_mlp_b1.?..][0..dh], dh);
            rng.linearInit(&g, params[l.vn_mlp_w2.?..][0 .. dh * dh], params[l.vn_mlp_b2.?..][0..dh], dh);
            rng.linearInit(&g, params[l.vn_to_edge.?..][0 .. dh * dh], null, dh);
        }
        if (l.hop_logits) |o| @memset(params[o..][0 .. a.depth * dh], 0);
    } else {
        for (l.hop_norm_w) |o| @memset(params[o..][0..dh], 1);
        for (l.hop_wh, l.hop_bh) |wo, bo| rng.linearInit(&g, params[wo..][0 .. dh * dh], params[bo..][0..dh], dh);
        for (l.hop_w0) |wo| rng.linearInit(&g, params[wo..][0 .. dh * dh], null, dh);
        if (l.vn_init) |o| {
            @memset(params[o..][0..dh], 0);
            for (l.vn_norms_w) |no| @memset(params[no..][0..dh], 1);
            for (l.vn_mlps_w1, l.vn_mlps_b1, l.vn_mlps_w2, l.vn_mlps_b2) |w1, b1, w2, b2| {
                rng.linearInit(&g, params[w1..][0 .. dh * dh], params[b1..][0..dh], dh);
                rng.linearInit(&g, params[w2..][0 .. dh * dh], params[b2..][0..dh], dh);
            }
            for (l.vn_to_edges) |wo| rng.linearInit(&g, params[wo..][0 .. dh * dh], null, dh);
        }
        if (l.hop_logits) |o| @memset(params[o..][0 .. a.depth * dh], 0);
        if (l.out_norm_w) |o| @memset(params[o..][0..a.mpOutIn()], 1);
    }
    const wo_in = a.mpOutIn();
    rng.linearInit(&g, params[l.w_o..][0 .. dh * wo_in], params[l.b_o..][0..dh], wo_in);
    if (a.aggregation.isLearned()) {
        if (l.agg_ln_mean_w) |o| {
            @memset(params[o..][0..dh], 1);
            @memset(params[l.agg_ln_mean_b.?..][0..dh], 0);
            @memset(params[l.agg_ln_max_w.?..][0..dh], 1);
            @memset(params[l.agg_ln_max_b.?..][0..dh], 0);
            @memset(params[l.agg_ln_std_w.?..][0..dh], 1);
            @memset(params[l.agg_ln_std_b.?..][0..dh], 0);
            if (l.agg_ln_sum_w) |so| {
                @memset(params[so..][0..dh], 1);
                @memset(params[l.agg_ln_sum_b.?..][0..dh], 0);
            }
        }
        if (l.agg_gate_w1) |w1| {
            const d_mid = dh / 2;
            rng.linearInit(&g, params[w1..][0 .. d_mid * dh], params[l.agg_gate_b1.?..][0..d_mid], dh);
            rng.linearInit(&g, params[l.agg_gate_w2.?..][0 .. 4 * d_mid], params[l.agg_gate_b2.?..][0..4], d_mid);
            rng.linearInit(&g, params[l.agg_val_w.?..][0 .. dh * dh], params[l.agg_val_b.?..][0..dh], dh);
        }
        if (l.agg_p_logit) |o| @memset(params[o..][0..dh], -1.1);
        const proj_in = a.aggregation.pnaFeatMult() * dh;
        rng.linearInit(&g, params[l.agg_proj_w.?..][0 .. dh * proj_in], params[l.agg_proj_b.?..][0..dh], proj_in);
    }
    if (l.prelu) |o| params[o] = 0.25;
    if (l.bn_w) |o| @memset(params[o..][0..dh], 1);
    if (l.bn_b) |o| @memset(params[o..][0..dh], 0);
    for (l.ffn_w, l.ffn_b, l.ffn_in, l.ffn_out) |w, b, in, out| {
        rng.linearInit(&g, params[w..][0 .. in * out], params[b..][0..out], in);
    }
}

/// Batch norm running statistics (buffers, not parameters).
pub fn BnState(comptime T: type) type {
    return struct {
        mean: []T,
        variance: []T,
        batches: i64 = 0,
    };
}

/// A batch of molecule graphs with the index lists the passes need.
pub const Graph = struct {
    n_atoms: usize,
    n_edges: usize,
    n_mols: usize,
    V: []const f32,
    E: []const f32,
    src: []const u32,
    dst: []const u32,
    rev: []const u32,
    /// Atoms of molecule `m`: `mol_start[m]..mol_start[m+1]` (atoms are
    /// stored molecule by molecule).
    mol_start: []const u32,
    /// Edges into atom `a`, ascending: `in_list[in_start[a]..in_start[a+1]]`.
    in_start: []const u32,
    in_list: []const u32,
    /// Edges out of atom `a`, ascending.
    out_start: []const u32,
    out_list: []const u32,
    /// Molecule index of each atom (atom order) and each edge (`batch[src[e]]`).
    batch: []const u32,
    edge_batch: []const u32,
};

/// Builds the index lists of a `Graph` from a batch's edge arrays.
pub const GraphIndex = struct {
    mol_start: std.ArrayList(u32) = .empty,
    in_start: std.ArrayList(u32) = .empty,
    in_list: std.ArrayList(u32) = .empty,
    out_start: std.ArrayList(u32) = .empty,
    out_list: std.ArrayList(u32) = .empty,
    batch: std.ArrayList(u32) = .empty,
    edge_batch: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *GraphIndex, gpa: Allocator) void {
        self.mol_start.deinit(gpa);
        self.in_start.deinit(gpa);
        self.in_list.deinit(gpa);
        self.out_start.deinit(gpa);
        self.out_list.deinit(gpa);
        self.batch.deinit(gpa);
        self.edge_batch.deinit(gpa);
    }

    /// `batch[a]` is the molecule of atom `a` (non-decreasing).
    pub fn build(self: *GraphIndex, gpa: Allocator, n_mols: usize, batch: []const u32, src: []const u32, dst: []const u32) !void {
        const n_atoms = batch.len;
        try self.batch.resize(gpa, n_atoms);
        @memcpy(self.batch.items, batch);
        try self.edge_batch.resize(gpa, src.len);
        for (src, 0..) |s, e| self.edge_batch.items[e] = batch[s];
        try self.mol_start.resize(gpa, n_mols + 1);
        @memset(self.mol_start.items, 0);
        for (batch) |m| self.mol_start.items[m + 1] += 1;
        for (1..n_mols + 1) |m| self.mol_start.items[m] += self.mol_start.items[m - 1];
        inline for (.{ .{ "in_start", "in_list", "dst" }, .{ "out_start", "out_list", "src" } }) |f| {
            const starts = &@field(self, f[0]);
            const list = &@field(self, f[1]);
            const key = if (comptime std.mem.eql(u8, f[2], "dst")) dst else src;
            try starts.resize(gpa, n_atoms + 1);
            @memset(starts.items, 0);
            for (key) |a| starts.items[a + 1] += 1;
            for (1..n_atoms + 1) |a| starts.items[a] += starts.items[a - 1];
            try list.resize(gpa, key.len);
            // Fill in ascending edge order.
            const fill = starts.items;
            for (key, 0..) |a, e| {
                list.items[fill[a]] = @intCast(e);
                fill[a] += 1;
            }
            // Restore the starts (shifted by the fill).
            var a = n_atoms;
            while (a > 0) : (a -= 1) fill[a] = fill[a - 1];
            fill[0] = 0;
        }
    }

    pub fn graph(self: *const GraphIndex, n_mols: usize, V: []const f32, E: []const f32, src: []const u32, dst: []const u32, rev: []const u32) Graph {
        return .{
            .n_atoms = self.in_start.items.len - 1,
            .n_edges = src.len,
            .n_mols = n_mols,
            .V = V,
            .E = E,
            .src = src,
            .dst = dst,
            .rev = rev,
            .mol_start = self.mol_start.items,
            .in_start = self.in_start.items,
            .in_list = self.in_list.items,
            .out_start = self.out_start.items,
            .out_list = self.out_list.items,
            .batch = self.batch.items,
            .edge_batch = self.edge_batch.items,
        };
    }
};

/// Growable storage of one intermediate result.
fn Buf(comptime T: type) type {
    return struct {
        data: []T = &.{},

        fn get(self: *@This(), gpa: Allocator, n: usize) ![]T {
            if (self.data.len < n) {
                gpa.free(self.data);
                self.data = &.{};
                self.data = try gpa.alloc(T, n + n / 4);
            }
            return self.data[0..n];
        }

        fn deinit(self: *@This(), gpa: Allocator) void {
            gpa.free(self.data);
            self.* = .{};
        }
    };
}

pub const Mode = enum { train, eval };

/// Everything a forward pass keeps for its backward pass, and the
/// buffers of the backward pass, reused from batch to batch.
pub fn Cache(comptime T: type) type {
    return struct {
        gpa: Allocator,
        gemm_ws: gemm_mod.Workspace(T),
        // forward
        x: Buf(T) = .{},
        h0: Buf(T) = .{},
        /// Per message passing step t = 0 .. depth-1: the hidden state
        /// entering the step (after the undirected average), the message,
        /// the pre-activation and the state after activation and dropout.
        h_in: []Buf(T),
        msg: []Buf(T),
        z: []Buf(T),
        h: []Buf(T),
        drop_h: []Buf(T),
        s_atoms: Buf(T) = .{},
        cm: Buf(T) = .{},
        a_pre: Buf(T) = .{},
        a_out: Buf(T) = .{},
        drop_a: Buf(T) = .{},
        g: Buf(T) = .{},
        bn_xhat: Buf(T) = .{},
        bn_inv: Buf(T) = .{},
        gn: Buf(T) = .{},
        /// FFN layer k: its input (after activation and dropout for k > 0)
        /// and its output (pre-activation of the next).
        f_in: []Buf(T),
        f_pre: []Buf(T),
        drop_f: []Buf(T),
        out: Buf(T) = .{},
        // backward
        d_out: Buf(T) = .{},
        d_a: Buf(T) = .{},
        d_b: Buf(T) = .{},
        d_atoms: Buf(T) = .{},
        d_h0: Buf(T) = .{},
        d_e1: Buf(T) = .{},
        d_e2: Buf(T) = .{},
        d_g: Buf(T) = .{},
        d_mv: Buf(T) = .{},
        prelu_parts: Buf(T) = .{},
        // Modern / JK / VN / Learned Readout caches.
        hop_atoms: []Buf(T),
        hop_w: Buf(T) = .{},
        m_jk: Buf(T) = .{},
        vn_g: []Buf(T),
        vn_in: []Buf(T),
        vn_rrms: []Buf(T),
        vn_normed: []Buf(T),
        vn_mlp_pre: []Buf(T),
        vn_mlp_act: []Buf(T),
        vn_bc: Buf(T) = .{},
        mod_rrms: []Buf(T),
        mod_normed: []Buf(T),
        mod_act: []Buf(T),
        mod_upd: []Buf(T),
        out_rrms: Buf(T) = .{},
        out_normed: Buf(T) = .{},
        agg_mean: Buf(T) = .{},
        agg_sum: Buf(T) = .{},
        agg_max: Buf(T) = .{},
        agg_sd: Buf(T) = .{},
        agg_feat: Buf(T) = .{},
        agg_ln_mean_out: Buf(T) = .{},
        agg_ln_mean_r: Buf(T) = .{},
        agg_ln_mean_std: Buf(T) = .{},
        agg_ln_max_r: Buf(T) = .{},
        agg_ln_max_std: Buf(T) = .{},
        agg_ln_std_r: Buf(T) = .{},
        agg_ln_std_std: Buf(T) = .{},
        agg_ln_sum_in: Buf(T) = .{},
        agg_ln_sum_r: Buf(T) = .{},
        agg_ln_sum_std: Buf(T) = .{},
        agg_gate_pre: Buf(T) = .{},
        agg_gate_act: Buf(T) = .{},
        agg_scores: Buf(T) = .{},
        agg_alpha: Buf(T) = .{},
        agg_val: Buf(T) = .{},
        agg_score_max: Buf(T) = .{},
        agg_gem_sp: Buf(T) = .{},
        agg_gem_msp: Buf(T) = .{},
        agg_gem_out: Buf(T) = .{},
        d_mjk: Buf(T) = .{},
        d_hop_w: Buf(T) = .{},
        d_edge_mol: Buf(T) = .{},
        d_vn_in: Buf(T) = .{},
        d_vn_act: Buf(T) = .{},
        d_vn_norm: Buf(T) = .{},
        d_mod_upd: Buf(T) = .{},
        d_mod_act: Buf(T) = .{},
        d_mod_me: Buf(T) = .{},
        d_out_cm: Buf(T) = .{},
        d_agg_feat: Buf(T) = .{},
        d_agg_mean: Buf(T) = .{},
        d_agg_sum: Buf(T) = .{},
        d_agg_max: Buf(T) = .{},
        d_agg_sd: Buf(T) = .{},
        d_agg_mn: Buf(T) = .{},
        d_agg_ln_sum_in: Buf(T) = .{},
        d_agg_val: Buf(T) = .{},
        d_agg_scores: Buf(T) = .{},
        d_agg_gate: Buf(T) = .{},
        d_agg_gem: Buf(T) = .{},
        d_agg_msp: Buf(T) = .{},
        norm_parts: Buf(T) = .{},
        d_vn_m: Buf(T) = .{},
        d_vn_e: Buf(T) = .{},

        const Self = @This();

        pub fn init(gpa: Allocator, a: Arch, workers: usize) !Self {
            var self: Self = .{
                .gpa = gpa,
                .gemm_ws = try gemm_mod.Workspace(T).init(gpa, workers),
                .h_in = &.{},
                .msg = &.{},
                .z = &.{},
                .h = &.{},
                .drop_h = &.{},
                .f_in = &.{},
                .f_pre = &.{},
                .drop_f = &.{},
                .hop_atoms = &.{},
                .vn_g = &.{},
                .vn_in = &.{},
                .vn_rrms = &.{},
                .vn_normed = &.{},
                .vn_mlp_pre = &.{},
                .vn_mlp_act = &.{},
                .mod_rrms = &.{},
                .mod_normed = &.{},
                .mod_act = &.{},
                .mod_upd = &.{},
            };
            errdefer self.deinit();
            inline for (.{ "h_in", "msg", "z", "h", "drop_h" }) |f| {
                @field(self, f) = try gpa.alloc(Buf(T), a.depth);
                for (@field(self, f)) |*b| b.* = .{};
            }
            const hops = if (a.depth > 1) a.depth - 1 else 0;
            if (a.usesJk() or a.mp_type == .vn_dmpnn) {
                self.hop_atoms = try gpa.alloc(Buf(T), a.depth);
                for (self.hop_atoms) |*b| b.* = .{};
            }
            if (a.usesVn()) {
                self.vn_g = try gpa.alloc(Buf(T), a.depth);
                for (self.vn_g) |*b| b.* = .{};
                inline for (.{ "vn_in", "vn_rrms", "vn_normed", "vn_mlp_pre", "vn_mlp_act" }) |f| {
                    @field(self, f) = try gpa.alloc(Buf(T), hops);
                    for (@field(self, f)) |*b| b.* = .{};
                }
            }
            if (a.isModern()) {
                inline for (.{ "mod_rrms", "mod_normed", "mod_act", "mod_upd" }) |f| {
                    @field(self, f) = try gpa.alloc(Buf(T), hops);
                    for (@field(self, f)) |*b| b.* = .{};
                }
            }
            inline for (.{ "f_in", "f_pre", "drop_f" }) |f| {
                @field(self, f) = try gpa.alloc(Buf(T), a.ffn_hidden.len + 1);
                for (@field(self, f)) |*b| b.* = .{};
            }
            return self;
        }

        pub fn deinit(self: *Self) void {
            const gpa = self.gpa;
            inline for (@typeInfo(Self).@"struct".field_names) |name| {
                const F = @FieldType(Self, name);
                if (F == Buf(T)) @field(self, name).deinit(gpa);
                if (F == []Buf(T)) {
                    for (@field(self, name)) |*b| b.deinit(gpa);
                    gpa.free(@field(self, name));
                }
            }
            self.gemm_ws.deinit();
        }
    };
}

/// A forward and backward pass over the parameters `p` (flat, `Layout`).
pub fn Net(comptime T: type) type {
    return struct {
        arch: Arch,
        layout: Layout,
        team: ?*Team,
        /// `--profile`: time of the matrix products and of the rest.
        prof: ?*profile.Profile = null,

        const Self = @This();
        const Out = gemm_mod.Out(T);
        const Op = gemm_mod.Operand(T);
        /// Rows per task of the row-wise passes, and elements per task of
        /// the element-wise ones. Tasks are these fixed chunks with or
        /// without a team, so anything summed per chunk is summed the same
        /// way for any thread count.
        const row_grain = 64;
        const elem_grain = 16384;

        fn gemm(self: *const Self, cache: *Cache(T), c: Out, a: Op, b: Op, init: gemm_mod.Init, bias: ?[]const T) !void {
            const t0 = profile.start(self.prof);
            defer profile.stop(self.prof, .forward_gemm, t0);
            try gemm_mod.gemm(T, self.team, &cache.gemm_ws, c, a, b, init, bias);
        }

        fn gemmB(self: *const Self, cache: *Cache(T), c: Out, a: Op, b: Op, init: gemm_mod.Init, bias: ?[]const T) !void {
            const t0 = profile.start(self.prof);
            defer profile.stop(self.prof, .backward_gemm, t0);
            try gemm_mod.gemm(T, self.team, &cache.gemm_ws, c, a, b, init, bias);
        }

        /// Adds the time since `t0`, less the products timed meanwhile
        /// (`gemm_ns0`: the products' total at `t0`), to `phase`.
        fn stopOther(self: *const Self, phase: profile.Phase, gemm_phase: profile.Phase, t0: i96, gemm_ns0: u64) void {
            const p = self.prof orelse return;
            const all: u64 = @intCast(@max(p.now() - t0, 0));
            const g = p.ns[@backingInt(gemm_phase)] - gemm_ns0;
            p.ns[@backingInt(phase)] += all -| g;
            p.calls[@backingInt(phase)] += 1;
        }

        /// Runs `body(ctx, lo, hi)` over consecutive ranges of `grain`, on
        /// the team when there is one.
        fn chunks(self: *const Self, n: usize, grain: usize, ctx: anytype, comptime body: anytype) void {
            if (self.team) |t| {
                if (n > grain) return t.ranges(n, grain, ctx, body);
            }
            var lo: usize = 0;
            while (lo < n) : (lo += grain) body(ctx, lo, @min(n, lo + grain));
        }

        fn rows(self: *const Self, n: usize, ctx: anytype, comptime body: anytype) void {
            self.chunks(n, row_grain, ctx, body);
        }

        fn elems(self: *const Self, n: usize, ctx: anytype, comptime body: anytype) void {
            self.chunks(n, elem_grain, ctx, body);
        }

        // --- activations ---------------------------------------------------

        const ActTag = std.meta.Tag(Activation);

        /// The activation's parameter as T: the LeakyReLU slope, the ELU
        /// alpha or the PReLU weight.
        fn actParam(self: *const Self, p: []const T) T {
            return switch (self.arch.activation) {
                .relu, .tanh, .silu, .gelu => 0,
                .leaky_relu => |sl| sl,
                .elu => |al| al,
                .prelu => p[self.layout.prelu.?],
            };
        }

        inline fn actOf(comptime tag: ActTag, q: T, x: T) T {
            return switch (tag) {
                .relu => if (x > 0) x else 0,
                .leaky_relu, .prelu => if (x > 0) x else x * q,
                .elu => if (x > 0) x else q * std.math.expm1(x),
                .tanh => std.math.tanh(x),
                .silu => arch_ops.silu(T, x),
                .gelu => arch_ops.gelu(T, x),
            };
        }

        /// d act / d x from the input `x` and the output `y`.
        inline fn gradOf(comptime tag: ActTag, q: T, x: T, y: T) T {
            return switch (tag) {
                .relu => if (x > 0) 1 else 0,
                .leaky_relu, .prelu => if (x > 0) 1 else q,
                .elu => if (x > 0) 1 else y + q,
                .tanh => 1 - y * y,
                .silu => arch_ops.siluGrad(T, x),
                .gelu => arch_ops.geluGrad(T, x),
            };
        }

        /// `out = drop(act(x))`; `mask` gets the dropout factors (0 or
        /// 1/(1-p)) when dropout is on.
        fn actDrop(self: *const Self, p: []const T, out: []T, x: []const T, mask: ?[]T, dropout: ?rng.Dropout) void {
            self.actDropResidual(p, out, @constCast(x), null, mask, dropout);
        }

        /// `x = residual + x` first when `residual` is given (the update
        /// `H_0 + W_h(M)`, one pass with the activation).
        fn actDropResidual(self: *const Self, p: []const T, out: []T, x: []T, residual: ?[]const T, mask: ?[]T, dropout: ?rng.Dropout) void {
            const Ctx = struct {
                tag: ActTag,
                q: T,
                rate: f32,
                out: []T,
                x: []T,
                res: ?[]const T,
                mask: ?[]T,
                drop: ?rng.Dropout,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    if (c.res) |r| for (c.x[lo..hi], r[lo..hi]) |*o, v| {
                        o.* = v + o.*;
                    };
                    switch (c.tag) {
                        inline else => |tag| for (c.out[lo..hi], c.x[lo..hi]) |*o, v| {
                            o.* = actOf(tag, c.q, v);
                        },
                    }
                    if (c.drop) |d| {
                        const keep_scale: T = 1 / (1 - @as(T, c.rate));
                        for (lo..hi) |i| {
                            const f: T = if (d.uniform(i) >= c.rate) keep_scale else 0;
                            c.mask.?[i] = f;
                            c.out[i] = c.out[i] * f;
                        }
                    }
                }
            };
            self.elems(x.len, Ctx{ .tag = self.arch.activation, .q = self.actParam(p), .rate = self.arch.dropout, .out = out, .x = x, .res = residual, .mask = mask, .drop = dropout }, Ctx.body);
        }

        // --- forward ---------------------------------------------------------

        pub const Options = struct {
            mode: Mode,
            /// The generator of the dropout masks of this step (train mode
            /// with dropout only).
            dropout: ?rng.Dropout = null,
        };

        /// The FFN's output (`train_step`: logits, regression values in
        /// scaled units), `n_mols x nOut`, a view into the cache.
        pub fn forward(self: *const Self, p: []const T, bn: ?*BnState(T), g: Graph, cache: *Cache(T), opt: Options) ![]T {
            const t_start = profile.start(self.prof);
            const g_start = if (self.prof) |pr| pr.ns[@backingInt(profile.Phase.forward_gemm)] else 0;
            defer self.stopOther(.forward_other, .forward_gemm, t_start, g_start);
            const a = self.arch;
            const l = self.layout;
            const gpa = cache.gpa;
            const ne = g.n_edges;
            const na = g.n_atoms;
            const nm = g.n_mols;
            const dh = a.d_h;
            const dvde = a.d_v + a.d_e;
            const drop = opt.mode == .train and a.dropout > 0;
            const dsite = if (drop) opt.dropout.? else undefined;

            // X = [V[src] | E]
            const x = try cache.x.get(gpa, ne * dvde);
            {
                const Ctx = struct {
                    x: []T,
                    g: Graph,
                    dv: usize,
                    de: usize,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        const w = c.dv + c.de;
                        for (lo..hi) |e| {
                            const row = c.x[e * w ..][0..w];
                            for (row[0..c.dv], c.g.V[c.g.src[e] * c.dv ..][0..c.dv]) |*o, v| o.* = @floatCast(v);
                            for (row[c.dv..], c.g.E[e * c.de ..][0..c.de]) |*o, v| o.* = @floatCast(v);
                        }
                    }
                };
                self.rows(ne, Ctx{ .x = x, .g = g, .dv = a.d_v, .de = a.d_e }, Ctx.body);
            }
            const h0 = try cache.h0.get(gpa, ne * dh);
            try self.gemm(cache, Out.of(h0, ne, dh), Op.of(x, ne, dvde), Op.transposeOf(p[l.w_i..][0 .. dh * dvde], dh, dvde), .zero, if (l.b_i) |o| p[o..][0..dh] else null);
            // H = tau(H_0): no dropout here.
            var hcur = try cache.h[0].get(gpa, ne * dh);
            self.actDrop(p, hcur, h0, null, null);

            const a_out = try cache.a_out.get(gpa, na * dh);
            switch (a.mp_type) {
                .dmpnn => {
                    for (1..a.depth) |t| {
                        var hin = hcur;
                        if (a.undirected) {
                            hin = try cache.h_in[t].get(gpa, ne * dh);
                            const Ctx = struct {
                                out: []T,
                                h: []const T,
                                rev: []const u32,
                                dh: usize,
                                fn body(c: @This(), lo: usize, hi: usize) void {
                                    for (lo..hi) |e| {
                                        const r = c.rev[e];
                                        for (c.out[e * c.dh ..][0..c.dh], c.h[e * c.dh ..][0..c.dh], c.h[r * c.dh ..][0..c.dh]) |*o, u, v| o.* = (u + v) / 2;
                                    }
                                }
                            };
                            self.rows(ne, Ctx{ .out = hin, .h = hcur, .rev = g.rev, .dh = dh }, Ctx.body);
                        }
                        const s = try cache.s_atoms.get(gpa, na * dh);
                        const msg = try cache.msg[t].get(gpa, ne * dh);
                        self.atomSums(msg, s, hin, g.in_start, g.in_list, g.out_start, g.out_list, g.rev, dh);
                        const z = try cache.z[t].get(gpa, ne * dh);
                        try self.gemm(cache, Out.of(z, ne, dh), Op.of(msg, ne, dh), Op.transposeOf(p[l.w_h..][0 .. dh * dh], dh, dh), .zero, if (l.b_h) |o| p[o..][0..dh] else null);
                        hcur = try cache.h[t].get(gpa, ne * dh);
                        const mask = if (drop) try cache.drop_h[t].get(gpa, ne * dh) else null;
                        self.actDropResidual(p, hcur, z, h0, mask, if (drop) dsite.at(0, 1 + t) else null);
                    }
                    const cm = try cache.cm.get(gpa, na * (a.d_v + dh));
                    const s = try cache.s_atoms.get(gpa, na * dh);
                    self.gatherSum(s, hcur, g.in_start, g.in_list, dh);
                    self.concatAtomTwo(cm, g.V, s, na, a.d_v, dh);
                    const a_pre = try cache.a_pre.get(gpa, na * dh);
                    try self.gemm(cache, Out.of(a_pre, na, dh), Op.of(cm, na, a.d_v + dh), Op.transposeOf(p[l.w_o..][0 .. dh * (a.d_v + dh)], dh, a.d_v + dh), .zero, p[l.b_o..][0..dh]);
                    const amask = if (drop) try cache.drop_a.get(gpa, na * dh) else null;
                    self.actDrop(p, a_out, a_pre, amask, if (drop) dsite.at(0, 100) else null);
                },
                .jk_dmpnn => try self.mpForwardJk(p, g, cache, h0, hcur, a_out, drop, dsite),
                .vn_dmpnn => try self.mpForwardVn(p, g, cache, h0, hcur, a_out, drop, dsite),
                .modern_dmpnn, .modern_novn => try self.mpForwardModern(p, g, cache, h0, hcur, a_out, drop, dsite),
            }

            // Aggregation.
            const gm = try cache.g.get(gpa, nm * dh);
            if (!a.aggregation.isLearned()) {
                self.aggregate(gm, a_out, g.mol_start, dh);
            } else {
                try self.learnedAggForward(p, g, cache, gm, a_out);
            }

            // Batch norm.
            var fin = gm;
            if (a.batch_norm) {
                fin = try cache.gn.get(gpa, nm * dh);
                try self.batchNorm(p, bn.?, cache, gm, fin, nm, opt.mode);
            }

            // FFN.
            const n_layers = a.ffn_hidden.len + 1;
            var cur = fin;
            for (0..n_layers) |k| {
                const in = l.ffn_in[k];
                const out_w = l.ffn_out[k];
                var input = cur;
                if (k > 0) {
                    input = try cache.f_in[k].get(gpa, nm * in);
                    const mask = if (drop) try cache.drop_f[k].get(gpa, nm * in) else null;
                    self.actDrop(p, input, cur, mask, if (drop) dsite.at(0, 200 + k) else null);
                }
                const y = if (k + 1 == n_layers) try cache.out.get(gpa, nm * out_w) else try cache.f_pre[k].get(gpa, nm * out_w);
                try self.gemm(cache, Out.of(y, nm, out_w), Op.of(input, nm, in), Op.transposeOf(p[l.ffn_w[k]..][0 .. in * out_w], out_w, in), .zero, p[l.ffn_b[k]..][0..out_w]);
                cur = y;
            }
            return cur;
        }

        /// `out[a] = sum of rows list[start[a]..start[a+1]] of h`, in list
        /// order (scatter_reduce's sum, include_self=False on zeros).
        fn gatherSum(self: *const Self, out: []T, h: []const T, start: []const u32, list: []const u32, w: usize) void {
            const Ctx = struct {
                out: []T,
                h: []const T,
                start: []const u32,
                list: []const u32,
                w: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    for (lo..hi) |i| {
                        const o = c.out[i * c.w ..][0..c.w];
                        @memset(o, 0);
                        for (c.list[c.start[i]..c.start[i + 1]]) |e| {
                            for (o, c.h[e * c.w ..][0..c.w]) |*x, v| x.* += v;
                        }
                    }
                }
            };
            self.rows(start.len - 1, Ctx{ .out = out, .h = h, .start = start, .list = list, .w = w }, Ctx.body);
        }

        /// Per atom `a`: `s[a]` = the sum of the rows of `h` listed for
        /// `a` in `sum_list` (in list order), then `out[e] = s[a] - h[rev
        /// e]` for every edge `e` listed for `a` in `out_list`. Forward:
        /// sums over the edges into `a`, messages on the edges out of it;
        /// backward the other way round. Every edge is in one list of each
        /// kind, so each row of `out` is written once.
        fn atomSums(self: *const Self, out: []T, s: []T, h: []const T, sum_start: []const u32, sum_list: []const u32, out_start: []const u32, out_list: []const u32, rev: []const u32, w: usize) void {
            const Ctx = struct {
                out: []T,
                s: []T,
                h: []const T,
                sum_start: []const u32,
                sum_list: []const u32,
                out_start: []const u32,
                out_list: []const u32,
                rev: []const u32,
                w: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    for (lo..hi) |i| {
                        const sa = c.s[i * c.w ..][0..c.w];
                        @memset(sa, 0);
                        for (c.sum_list[c.sum_start[i]..c.sum_start[i + 1]]) |e| {
                            for (sa, c.h[e * c.w ..][0..c.w]) |*x, v| x.* += v;
                        }
                        for (c.out_list[c.out_start[i]..c.out_start[i + 1]]) |e| {
                            for (c.out[e * c.w ..][0..c.w], sa, c.h[c.rev[e] * c.w ..][0..c.w]) |*o, u, v| o.* = u - v;
                        }
                    }
                }
            };
            self.rows(sum_start.len - 1, Ctx{ .out = out, .s = s, .h = h, .sum_start = sum_start, .sum_list = sum_list, .out_start = out_start, .out_list = out_list, .rev = rev, .w = w }, Ctx.body);
        }

        fn aggregate(self: *const Self, gm: []T, a_out: []const T, mol_start: []const u32, dh: usize) void {
            const Ctx = struct {
                gm: []T,
                a: []const T,
                ms: []const u32,
                dh: usize,
                agg: Aggregation,
                norm: T,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    for (lo..hi) |m| {
                        const o = c.gm[m * c.dh ..][0..c.dh];
                        @memset(o, 0);
                        for (c.ms[m]..c.ms[m + 1]) |i| {
                            for (o, c.a[i * c.dh ..][0..c.dh]) |*x, v| x.* += v;
                        }
                        switch (c.agg) {
                            .sum => {},
                            .norm => for (o) |*x| {
                                x.* /= c.norm;
                            },
                            .mean => {
                                const n = c.ms[m + 1] - c.ms[m];
                                if (n > 0) {
                                    const cnt: T = @floatFromInt(n);
                                    for (o) |*x| x.* /= cnt;
                                }
                            },
                            else => unreachable,
                        }
                    }
                }
            };
            self.rows(mol_start.len - 1, Ctx{ .gm = gm, .a = a_out, .ms = mol_start, .dh = dh, .agg = self.arch.aggregation, .norm = @floatCast(self.arch.aggregation_norm) }, Ctx.body);
        }

        /// torch's `BatchNorm1d` (eps 1e-5, momentum 0.1). Train: batch
        /// statistics (biased variance), running statistics updated with
        /// the unbiased variance. Eval: running statistics, as torch's
        /// inference kernel (`alpha = invstd * weight`, `beta = bias -
        /// mean * alpha`, the same arithmetic as `model.zig`).
        fn batchNorm(self: *const Self, p: []const T, bn: *BnState(T), cache: *Cache(T), x: []const T, y: []T, n: usize, mode: Mode) !void {
            const dh = self.arch.d_h;
            const gamma = p[self.layout.bn_w.?..][0..dh];
            const beta = p[self.layout.bn_b.?..][0..dh];
            const eps: T = 1e-5;
            if (mode == .eval) {
                for (0..dh) |j| {
                    const invstd = 1 / @sqrt(bn.variance[j] + eps);
                    const al = invstd * gamma[j];
                    const be = beta[j] - bn.mean[j] * al;
                    for (0..n) |i| y[i * dh + j] = x[i * dh + j] * al + be;
                }
                return;
            }
            if (n < 2) return error.BatchNormNeedsTwo;
            const xhat = try cache.bn_xhat.get(cache.gpa, n * dh);
            const inv = try cache.bn_inv.get(cache.gpa, dh);
            const nf: T = @floatFromInt(n);
            for (0..dh) |j| {
                var s: T = 0;
                for (0..n) |i| s += x[i * dh + j];
                const mean = s / nf;
                var v: T = 0;
                for (0..n) |i| {
                    const d = x[i * dh + j] - mean;
                    v += d * d;
                }
                const variance = v / nf;
                const invstd = 1 / @sqrt(variance + eps);
                inv[j] = invstd;
                for (0..n) |i| {
                    const xh = (x[i * dh + j] - mean) * invstd;
                    xhat[i * dh + j] = xh;
                    y[i * dh + j] = xh * gamma[j] + beta[j];
                }
                const unbiased = if (n > 1) v / (nf - 1) else variance;
                bn.mean[j] = (1 - 0.1) * bn.mean[j] + 0.1 * mean;
                bn.variance[j] = (1 - 0.1) * bn.variance[j] + 0.1 * unbiased;
            }
            bn.batches += 1;
        }

        // --- backward --------------------------------------------------------

        /// Gradients of the loss into `grad` (overwritten), given
        /// `d_out = d loss / d output` and the cache of the forward pass
        /// over the same batch in train mode.
        pub fn backward(self: *const Self, p: []const T, grad: []T, g: Graph, cache: *Cache(T), d_out: []const T, opt: Options) !void {
            const t_start = profile.start(self.prof);
            const g_start = if (self.prof) |pr| pr.ns[@backingInt(profile.Phase.backward_gemm)] else 0;
            defer self.stopOther(.backward_other, .backward_gemm, t_start, g_start);
            const a = self.arch;
            const l = self.layout;
            const gpa = cache.gpa;
            const ne = g.n_edges;
            const na = g.n_atoms;
            const nm = g.n_mols;
            const dh = a.d_h;
            const dvde = a.d_v + a.d_e;
            const drop = opt.mode == .train and a.dropout > 0;
            @memset(grad, 0);
            var prelu_grad: T = 0;

            // FFN, last layer first.
            const n_layers = a.ffn_hidden.len + 1;
            var dy: []T = try cache.d_a.get(gpa, nm * l.ffn_out[n_layers - 1]);
            @memcpy(dy, d_out);
            var k = n_layers;
            while (k > 0) {
                k -= 1;
                const in = l.ffn_in[k];
                const out_w = l.ffn_out[k];
                const input: []const T = if (k > 0) cache.f_in[k].data[0 .. nm * in] else if (a.batch_norm) cache.gn.data[0 .. nm * in] else cache.g.data[0 .. nm * in];
                try self.gemmB(cache, Out.of(grad[l.ffn_w[k]..][0 .. out_w * in], out_w, in), Op.transposeOf(dy, nm, out_w), Op.of(input, nm, in), .zero, null);
                self.colSum(grad[l.ffn_b[k]..][0..out_w], dy, nm, out_w);
                const dx = try (if (dy.ptr == cache.d_a.data.ptr) &cache.d_b else &cache.d_a).get(gpa, nm * in);
                try self.gemmB(cache, Out.of(dx, nm, in), Op.of(dy, nm, out_w), Op.of(p[l.ffn_w[k]..][0 .. out_w * in], out_w, in), .zero, null);
                if (k > 0) {
                    // Through dropout and the activation of the previous
                    // layer's output.
                    const pre = cache.f_pre[k - 1].data[0 .. nm * in];
                    const post = cache.f_in[k].data[0 .. nm * in];
                    prelu_grad += try self.actBackward(p, cache, dx, pre, post, if (drop) cache.drop_f[k].data[0 .. nm * in] else null);
                }
                dy = dx;
            }
            // dy: d loss / d (FFN input), n_mols x d_h.
            var dg = dy;
            if (a.batch_norm) {
                dg = try (if (dy.ptr == cache.d_a.data.ptr) &cache.d_b else &cache.d_a).get(gpa, nm * dh);
                self.batchNormBackward(p, grad, cache, dy, dg, nm);
            }

            // Aggregation: every atom gets its molecule's gradient.
            const d_ao = try cache.d_atoms.get(gpa, na * dh);
            if (!a.aggregation.isLearned()) {
                const Ctx = struct {
                    out: []T,
                    dg: []const T,
                    ms: []const u32,
                    dh: usize,
                    agg: Aggregation,
                    norm: T,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        for (lo..hi) |m| {
                            const src = c.dg[m * c.dh ..][0..c.dh];
                            const n = c.ms[m + 1] - c.ms[m];
                            for (c.ms[m]..c.ms[m + 1]) |i| {
                                const o = c.out[i * c.dh ..][0..c.dh];
                                switch (c.agg) {
                                    .sum => @memcpy(o, src),
                                    .norm => for (o, src) |*x, v| {
                                        x.* = v / c.norm;
                                    },
                                    .mean => {
                                        const cnt: T = @floatFromInt(n);
                                        for (o, src) |*x, v| x.* = v / cnt;
                                    },
                                    else => unreachable,
                                }
                            }
                        }
                    }
                };
                self.rows(nm, Ctx{ .out = d_ao, .dg = dg, .ms = g.mol_start, .dh = dh, .agg = a.aggregation, .norm = @floatCast(a.aggregation_norm) }, Ctx.body);
            } else {
                prelu_grad += try self.learnedAggBackward(p, grad, g, cache, dg, d_ao);
            }
            const d_h0 = try cache.d_h0.get(gpa, ne * dh);
            @memset(d_h0, 0);
            switch (a.mp_type) {
                .dmpnn => {
                    prelu_grad += try self.actBackward(p, cache, d_ao, cache.a_pre.data[0 .. na * dh], cache.a_out.data[0 .. na * dh], if (drop) cache.drop_a.data[0 .. na * dh] else null);
                    const cm = cache.cm.data[0 .. na * (a.d_v + dh)];
                    try self.gemmB(cache, Out.of(grad[l.w_o..][0 .. dh * (a.d_v + dh)], dh, a.d_v + dh), Op.transposeOf(d_ao, na, dh), Op.of(cm, na, a.d_v + dh), .zero, null);
                    self.colSum(grad[l.b_o..][0..dh], d_ao, na, dh);
                    const d_mv = try cache.d_mv.get(gpa, na * dh);
                    const wo_m: Op = .{ .data = p[l.w_o + a.d_v ..], .rows = dh, .cols = dh, .ld = a.d_v + dh };
                    try self.gemmB(cache, Out.of(d_mv, na, dh), Op.of(d_ao, na, dh), wo_m, .zero, null);
                    var dh_cur = try cache.d_e1.get(gpa, ne * dh);
                    self.scatterAtomsToEdges(dh_cur, d_mv, g.dst, ne, dh);
                    const h0 = cache.h0.data[0 .. ne * dh];
                    var t = a.depth;
                    while (t > 1) {
                        t -= 1;
                        const z = cache.z[t].data[0 .. ne * dh];
                        const hpost = cache.h[t].data[0 .. ne * dh];
                        prelu_grad += try self.actBackwardInto(p, cache, dh_cur, z, hpost, if (drop) cache.drop_h[t].data[0 .. ne * dh] else null, d_h0);
                        const dz = dh_cur;
                        const msg = cache.msg[t].data[0 .. ne * dh];
                        try self.gemmB(cache, Out.of(grad[l.w_h..][0 .. dh * dh], dh, dh), Op.transposeOf(dz, ne, dh), Op.of(msg, ne, dh), .accumulate, null);
                        if (l.b_h) |o| self.colSumAdd(grad[o..][0..dh], dz, ne, dh);
                        const dm = if (dh_cur.ptr == cache.d_e1.data.ptr) try cache.d_e2.get(gpa, ne * dh) else try cache.d_e1.get(gpa, ne * dh);
                        try self.gemmB(cache, Out.of(dm, ne, dh), Op.of(dz, ne, dh), Op.of(p[l.w_h..][0 .. dh * dh], dh, dh), .zero, null);
                        const ds = try cache.d_atoms.get(gpa, na * dh);
                        const dhin = dz;
                        self.atomSums(dhin, ds, dm, g.out_start, g.out_list, g.in_start, g.in_list, g.rev, dh);
                        if (a.undirected) {
                            const Ctx = struct {
                                out: []T,
                                d: []const T,
                                rev: []const u32,
                                dh: usize,
                                fn body(c: @This(), lo: usize, hi: usize) void {
                                    for (lo..hi) |e| {
                                        for (c.out[e * c.dh ..][0..c.dh], c.d[e * c.dh ..][0..c.dh], c.d[c.rev[e] * c.dh ..][0..c.dh]) |*o, u, v| o.* = (u + v) / 2;
                                    }
                                }
                            };
                            self.rows(ne, Ctx{ .out = dm, .d = dhin, .rev = g.rev, .dh = dh }, Ctx.body);
                            dh_cur = dm;
                        } else {
                            dh_cur = dhin;
                        }
                    }
                    prelu_grad += try self.actBackwardInto(p, cache, dh_cur, h0, cache.h[0].data[0 .. ne * dh], null, d_h0);
                },
                .jk_dmpnn => prelu_grad += try self.mpBackwardJk(p, grad, g, cache, d_ao, d_h0, drop),
                .vn_dmpnn => prelu_grad += try self.mpBackwardVn(p, grad, g, cache, d_ao, d_h0, drop),
                .modern_dmpnn, .modern_novn => prelu_grad += try self.mpBackwardModern(p, grad, g, cache, d_ao, d_h0, drop),
            }
            const x = cache.x.data[0 .. ne * dvde];
            try self.gemmB(cache, Out.of(grad[l.w_i..][0 .. dh * dvde], dh, dvde), Op.transposeOf(d_h0, ne, dh), Op.of(x, ne, dvde), .zero, null);
            if (l.b_i) |o| self.colSum(grad[o..][0..dh], d_h0, ne, dh);
            if (l.prelu) |o| grad[o] = prelu_grad;
        }

        // --- helpers for JK, VN, Modern MPNN and Learned Readouts ----------

        fn concatAtomTwo(self: *const Self, out: []T, V: []const f32, s: []const T, na: usize, dv: usize, dh: usize) void {
            const Ctx = struct {
                out: []T,
                s: []const T,
                V: []const f32,
                dv: usize,
                dh: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    const w = c.dv + c.dh;
                    for (lo..hi) |i| {
                        for (c.out[i * w ..][0..c.dv], c.V[i * c.dv ..][0..c.dv]) |*o, v| o.* = @floatCast(v);
                        @memcpy(c.out[i * w + c.dv ..][0..c.dh], c.s[i * c.dh ..][0..c.dh]);
                    }
                }
            };
            self.rows(na, Ctx{ .out = out, .s = s, .V = V, .dv = dv, .dh = dh }, Ctx.body);
        }

        fn scatterAtomsToEdges(self: *const Self, out: []T, src_atoms: []const T, idx: []const u32, ne: usize, dh: usize) void {
            const Ctx = struct {
                out: []T,
                src: []const T,
                idx: []const u32,
                dh: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    for (lo..hi) |e| @memcpy(c.out[e * c.dh ..][0..c.dh], c.src[c.idx[e] * c.dh ..][0..c.dh]);
                }
            };
            self.rows(ne, Ctx{ .out = out, .src = src_atoms, .idx = idx, .dh = dh }, Ctx.body);
        }

        fn addAtomsToEdges(self: *const Self, out: []T, src_atoms: []const T, idx: []const u32, ne: usize, dh: usize) void {
            const Ctx = struct {
                out: []T,
                src: []const T,
                idx: []const u32,
                dh: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    for (lo..hi) |e| {
                        const row = c.out[e * c.dh ..][0..c.dh];
                        const s = c.src[c.idx[e] * c.dh ..][0..c.dh];
                        for (row, s) |*o, v| o.* += v;
                    }
                }
            };
            self.rows(ne, Ctx{ .out = out, .src = src_atoms, .idx = idx, .dh = dh }, Ctx.body);
        }

        fn edgeDiffFromMv(self: *const Self, out: []T, mv: []const T, h: []const T, src: []const u32, rev: []const u32, ne: usize, dh: usize) void {
            const Ctx = struct {
                out: []T,
                mv: []const T,
                h: []const T,
                src: []const u32,
                rev: []const u32,
                dh: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    for (lo..hi) |e| {
                        const row = c.out[e * c.dh ..][0..c.dh];
                        const ms = c.mv[c.src[e] * c.dh ..][0..c.dh];
                        const hr = c.h[c.rev[e] * c.dh ..][0..c.dh];
                        for (row, ms, hr) |*o, u, v| o.* = u - v;
                    }
                }
            };
            self.rows(ne, Ctx{ .out = out, .mv = mv, .h = h, .src = src, .rev = rev, .dh = dh }, Ctx.body);
        }

        fn atomMeansByMol(self: *const Self, out: []T, atoms: []const T, mol_start: []const u32, nm: usize, dh: usize) void {
            const Ctx = struct {
                out: []T,
                atoms: []const T,
                ms: []const u32,
                dh: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    for (lo..hi) |m| {
                        const o = c.out[m * c.dh ..][0..c.dh];
                        @memset(o, 0);
                        const n = c.ms[m + 1] - c.ms[m];
                        for (c.ms[m]..c.ms[m + 1]) |a| {
                            for (o, c.atoms[a * c.dh ..][0..c.dh]) |*d, v| d.* += v;
                        }
                        if (n > 0) {
                            const cnt: T = @floatFromInt(n);
                            for (o) |*d| d.* /= cnt;
                        }
                    }
                }
            };
            self.rows(nm, Ctx{ .out = out, .atoms = atoms, .ms = mol_start, .dh = dh }, Ctx.body);
        }

        fn rmsNormFwdNet(self: *const Self, x: []const T, w: []const T, out: []T, rrms: []T, n: usize, dim: usize) void {
            const Ctx = struct {
                x: []const T,
                w: []const T,
                out: []T,
                rrms: []T,
                dim: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    arch_ops.rmsNormFwd(T, c.x[lo * c.dim .. hi * c.dim], c.w, c.out[lo * c.dim .. hi * c.dim], c.rrms[lo..hi], hi - lo, c.dim, 1e-6);
                }
            };
            self.rows(n, Ctx{ .x = x, .w = w, .out = out, .rrms = rrms, .dim = dim }, Ctx.body);
        }

        fn rmsNormBwdNet(self: *const Self, cache: *Cache(T), dy: []const T, x: []const T, w: []const T, rrms: []const T, dx: []T, dw: []T, n: usize, dim: usize) !void {
            const n_chunks = @max((n + row_grain - 1) / row_grain, 1);
            const parts = try cache.norm_parts.get(cache.gpa, n_chunks * dim);
            @memset(parts, 0);
            const Ctx = struct {
                dy: []const T,
                x: []const T,
                w: []const T,
                rrms: []const T,
                dx: []T,
                parts: []T,
                dim: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    const chunk = lo / row_grain;
                    arch_ops.rmsNormBwd(T, c.dy[lo * c.dim .. hi * c.dim], c.x[lo * c.dim .. hi * c.dim], c.w, c.rrms[lo..hi], c.dx[lo * c.dim .. hi * c.dim], c.parts[chunk * c.dim ..][0..c.dim], hi - lo, c.dim);
                }
            };
            self.rows(n, Ctx{ .dy = dy, .x = x, .w = w, .rrms = rrms, .dx = dx, .parts = parts, .dim = dim }, Ctx.body);
            for (0..n_chunks) |c| {
                for (dw, parts[c * dim ..][0..dim]) |*o, v| o.* += v;
            }
        }

        fn layerNormFwdNet(self: *const Self, x: []const T, gamma: []const T, beta: []const T, out: []T, mean: []T, rstd: []T, n: usize, dim: usize) void {
            const Ctx = struct {
                x: []const T,
                gamma: []const T,
                beta: []const T,
                out: []T,
                mean: []T,
                rstd: []T,
                dim: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    arch_ops.layerNormFwd(T, c.x[lo * c.dim .. hi * c.dim], c.gamma, c.beta, c.out[lo * c.dim .. hi * c.dim], c.mean[lo..hi], c.rstd[lo..hi], hi - lo, c.dim, 1e-5);
                }
            };
            self.rows(n, Ctx{ .x = x, .gamma = gamma, .beta = beta, .out = out, .mean = mean, .rstd = rstd, .dim = dim }, Ctx.body);
        }

        fn layerNormBwdNet(self: *const Self, cache: *Cache(T), dy: []const T, x: []const T, gamma: []const T, mean: []const T, rstd: []const T, dx: []T, dgamma: []T, dbeta: []T, n: usize, dim: usize) !void {
            const n_chunks = @max((n + row_grain - 1) / row_grain, 1);
            const parts = try cache.norm_parts.get(cache.gpa, 2 * n_chunks * dim);
            @memset(parts, 0);
            const pg = parts[0 .. n_chunks * dim];
            const pb = parts[n_chunks * dim ..][0 .. n_chunks * dim];
            const Ctx = struct {
                dy: []const T,
                x: []const T,
                gamma: []const T,
                mean: []const T,
                rstd: []const T,
                dx: []T,
                pg: []T,
                pb: []T,
                dim: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    const chunk = lo / row_grain;
                    arch_ops.layerNormBwd(
                        T,
                        c.dy[lo * c.dim .. hi * c.dim],
                        c.x[lo * c.dim .. hi * c.dim],
                        c.gamma,
                        c.mean[lo..hi],
                        c.rstd[lo..hi],
                        c.dx[lo * c.dim .. hi * c.dim],
                        c.pg[chunk * c.dim ..][0..c.dim],
                        c.pb[chunk * c.dim ..][0..c.dim],
                        hi - lo,
                        c.dim,
                    );
                }
            };
            self.rows(n, Ctx{ .dy = dy, .x = x, .gamma = gamma, .mean = mean, .rstd = rstd, .dx = dx, .pg = pg, .pb = pb, .dim = dim }, Ctx.body);
            for (0..n_chunks) |c| {
                for (dgamma, pg[c * dim ..][0..dim]) |*o, v| o.* += v;
                for (dbeta, pb[c * dim ..][0..dim]) |*o, v| o.* += v;
            }
        }

        fn applyReadoutNoAct(self: *const Self, a_out: []T, a_pre: []const T, mask: ?[]T, dsite: rng.Dropout, site: usize) void {
            if (mask) |m| {
                const rate = self.arch.dropout;
                const keep_scale: T = 1 / (1 - @as(T, rate));
                const d = dsite.at(0, site);
                const Ctx = struct {
                    out: []T,
                    pre: []const T,
                    mask: []T,
                    d: rng.Dropout,
                    rate: f32,
                    ks: T,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        for (lo..hi) |i| {
                            const f: T = if (c.d.uniform(i) >= c.rate) c.ks else 0;
                            c.mask[i] = f;
                            c.out[i] = c.pre[i] * f;
                        }
                    }
                };
                self.elems(a_out.len, Ctx{ .out = a_out, .pre = a_pre, .mask = m, .d = d, .rate = rate, .ks = keep_scale }, Ctx.body);
            } else {
                @memcpy(a_out, a_pre);
            }
        }

        fn maskBackwardOnly(self: *const Self, d: []T, mask: ?[]const T) void {
            if (mask) |m| {
                const Ctx = struct {
                    d: []T,
                    m: []const T,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        for (c.d[lo..hi], c.m[lo..hi]) |*g, f| g.* *= f;
                    }
                };
                self.elems(d.len, Ctx{ .d = d, .m = m }, Ctx.body);
            }
        }

        fn jkCombine(self: *const Self, hop_atoms: []Buf(T), hop_w: []const T, m_jk: []T, na: usize, dh: usize, depth: usize) void {
            const Ctx = struct {
                m_jk: []T,
                hop_atoms: []const Buf(T),
                hop_w: []const T,
                dh: usize,
                depth: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    for (lo..hi) |a| {
                        const dst = c.m_jk[a * c.dh ..][0..c.dh];
                        @memset(dst, 0);
                        for (0..c.depth) |t| {
                            const ha = c.hop_atoms[t].data[a * c.dh ..][0..c.dh];
                            const hw = c.hop_w[t * c.dh ..][0..c.dh];
                            for (dst, ha, hw) |*o, hv, w| o.* += hv * w;
                        }
                    }
                }
            };
            self.rows(na, Ctx{ .m_jk = m_jk, .hop_atoms = hop_atoms, .hop_w = hop_w, .dh = dh, .depth = depth }, Ctx.body);
        }

        fn mpForwardJk(self: *const Self, p: []const T, g: Graph, cache: *Cache(T), h0: []const T, h0_act: []const T, a_out: []T, drop: bool, dsite: rng.Dropout) !void {
            const a = self.arch;
            const l = self.layout;
            const gpa = cache.gpa;
            const ne = g.n_edges;
            const na = g.n_atoms;
            const dh = a.d_h;

            var hcur = h0_act;
            const hat0 = try cache.hop_atoms[0].get(gpa, na * dh);
            self.gatherSum(hat0, hcur, g.in_start, g.in_list, dh);

            for (1..a.depth) |t| {
                const msg = try cache.msg[t].get(gpa, ne * dh);
                self.edgeDiffFromMv(msg, cache.hop_atoms[t - 1].data[0 .. na * dh], hcur, g.src, g.rev, ne, dh);
                const z = try cache.z[t].get(gpa, ne * dh);
                try self.gemm(cache, Out.of(z, ne, dh), Op.of(msg, ne, dh), Op.transposeOf(p[l.w_h..][0 .. dh * dh], dh, dh), .zero, if (l.b_h) |o| p[o..][0..dh] else null);
                const hnext = try cache.h[t].get(gpa, ne * dh);
                const mask = if (drop) try cache.drop_h[t].get(gpa, ne * dh) else null;
                self.actDropResidual(p, hnext, z, h0, mask, if (drop) dsite.at(0, 1 + t) else null);
                hcur = hnext;
                const hat = try cache.hop_atoms[t].get(gpa, na * dh);
                self.gatherSum(hat, hcur, g.in_start, g.in_list, dh);
            }

            const hop_w = try cache.hop_w.get(gpa, a.depth * dh);
            arch_ops.hopSoftmaxFwd(T, p[l.hop_logits.?..][0 .. a.depth * dh], hop_w, a.depth, dh);
            const m_jk = try cache.m_jk.get(gpa, na * dh);
            self.jkCombine(cache.hop_atoms, hop_w, m_jk, na, dh, a.depth);

            const wo_in = a.d_v + 2 * dh;
            const cm = try cache.cm.get(gpa, na * wo_in);
            const h0_a = cache.hop_atoms[0].data[0 .. na * dh];
            {
                const Ctx = struct {
                    cm: []T,
                    V: []const f32,
                    h0a: []const T,
                    mjk: []const T,
                    dv: usize,
                    dh: usize,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        const w = c.dv + 2 * c.dh;
                        for (lo..hi) |i| {
                            const row = c.cm[i * w ..][0..w];
                            for (row[0..c.dv], c.V[i * c.dv ..][0..c.dv]) |*o, v| o.* = @floatCast(v);
                            @memcpy(row[c.dv .. c.dv + c.dh], c.h0a[i * c.dh ..][0..c.dh]);
                            @memcpy(row[c.dv + c.dh .. w], c.mjk[i * c.dh ..][0..c.dh]);
                        }
                    }
                };
                self.rows(na, Ctx{ .cm = cm, .V = g.V, .h0a = h0_a, .mjk = m_jk, .dv = a.d_v, .dh = dh }, Ctx.body);
            }
            const a_pre = try cache.a_pre.get(gpa, na * dh);
            try self.gemm(cache, Out.of(a_pre, na, dh), Op.of(cm, na, wo_in), Op.transposeOf(p[l.w_o..][0 .. dh * wo_in], dh, wo_in), .zero, p[l.b_o..][0..dh]);
            const amask = if (drop) try cache.drop_a.get(gpa, na * dh) else null;
            self.applyReadoutNoAct(a_out, a_pre, amask, dsite, 100);
        }

        fn mpBackwardJk(self: *const Self, p: []const T, grad: []T, g: Graph, cache: *Cache(T), d_ao: []T, d_h0: []T, drop: bool) !T {
            const a = self.arch;
            const l = self.layout;
            const gpa = cache.gpa;
            const ne = g.n_edges;
            const na = g.n_atoms;
            const dh = a.d_h;
            const wo_in = a.d_v + 2 * dh;
            var prelu_grad: T = 0;

            self.maskBackwardOnly(d_ao, if (drop) cache.drop_a.data[0 .. na * dh] else null);
            const cm = cache.cm.data[0 .. na * wo_in];
            try self.gemmB(cache, Out.of(grad[l.w_o..][0 .. dh * wo_in], dh, wo_in), Op.transposeOf(d_ao, na, dh), Op.of(cm, na, wo_in), .zero, null);
            self.colSum(grad[l.b_o..][0..dh], d_ao, na, dh);

            const d_h0a = try cache.d_mv.get(gpa, na * dh);
            const d_mjk = try cache.d_mjk.get(gpa, na * dh);
            const wo_h0: Op = .{ .data = p[l.w_o + a.d_v ..], .rows = dh, .cols = dh, .ld = wo_in };
            const wo_mjk: Op = .{ .data = p[l.w_o + a.d_v + dh ..], .rows = dh, .cols = dh, .ld = wo_in };
            try self.gemmB(cache, Out.of(d_h0a, na, dh), Op.of(d_ao, na, dh), wo_h0, .zero, null);
            try self.gemmB(cache, Out.of(d_mjk, na, dh), Op.of(d_ao, na, dh), wo_mjk, .zero, null);

            const hop_w = cache.hop_w.data[0 .. a.depth * dh];
            const d_hop_w = try cache.d_hop_w.get(gpa, a.depth * dh);
            @memset(d_hop_w, 0);
            const n_chunks = @max((na + row_grain - 1) / row_grain, 1);
            const parts = try cache.norm_parts.get(gpa, n_chunks * dh);
            for (0..a.depth) |t| {
                @memset(parts, 0);
                const hat = cache.hop_atoms[t].data[0 .. na * dh];
                const Ctx = struct {
                    dm: []const T,
                    hat: []const T,
                    parts: []T,
                    dh: usize,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        const dst = c.parts[(lo / row_grain) * c.dh ..][0..c.dh];
                        for (lo..hi) |i| {
                            for (dst, c.dm[i * c.dh ..][0..c.dh], c.hat[i * c.dh ..][0..c.dh]) |*o, u, v| o.* += u * v;
                        }
                    }
                };
                self.rows(na, Ctx{ .dm = d_mjk, .hat = hat, .parts = parts, .dh = dh }, Ctx.body);
                const dw_t = d_hop_w[t * dh ..][0..dh];
                for (0..n_chunks) |c| {
                    for (dw_t, parts[c * dh ..][0..dh]) |*o, v| o.* += v;
                }
            }
            arch_ops.hopSoftmaxBwd(T, d_hop_w, hop_w, grad[l.hop_logits.?..][0 .. a.depth * dh], a.depth, dh);

            var dh_cur = try cache.d_e1.get(gpa, ne * dh);
            @memset(dh_cur, 0);
            var t = a.depth;
            while (t > 1) {
                t -= 1;
                const ds = try cache.d_atoms.get(gpa, na * dh);
                const hw_t = hop_w[t * dh ..][0..dh];
                {
                    const Ctx = struct {
                        ds: []T,
                        dm: []const T,
                        hw: []const T,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            for (lo..hi) |i| {
                                for (c.ds[i * c.dh ..][0..c.dh], c.dm[i * c.dh ..][0..c.dh], c.hw) |*o, v, w| o.* = v * w;
                            }
                        }
                    };
                    self.rows(na, Ctx{ .ds = ds, .dm = d_mjk, .hw = hw_t, .dh = dh }, Ctx.body);
                }
                self.addAtomsToEdges(dh_cur, ds, g.dst, ne, dh);

                const z = cache.z[t].data[0 .. ne * dh];
                const hpost = cache.h[t].data[0 .. ne * dh];
                prelu_grad += try self.actBackwardInto(p, cache, dh_cur, z, hpost, if (drop) cache.drop_h[t].data[0 .. ne * dh] else null, d_h0);
                const dz = dh_cur;
                const msg = cache.msg[t].data[0 .. ne * dh];
                try self.gemmB(cache, Out.of(grad[l.w_h..][0 .. dh * dh], dh, dh), Op.transposeOf(dz, ne, dh), Op.of(msg, ne, dh), .accumulate, null);
                if (l.b_h) |o| self.colSumAdd(grad[o..][0..dh], dz, ne, dh);
                const dm = if (dh_cur.ptr == cache.d_e1.data.ptr) try cache.d_e2.get(gpa, ne * dh) else try cache.d_e1.get(gpa, ne * dh);
                try self.gemmB(cache, Out.of(dm, ne, dh), Op.of(dz, ne, dh), Op.of(p[l.w_h..][0 .. dh * dh], dh, dh), .zero, null);
                const ds_back = try cache.d_atoms.get(gpa, na * dh);
                const dhin = dz;
                self.atomSums(dhin, ds_back, dm, g.out_start, g.out_list, g.in_start, g.in_list, g.rev, dh);
                dh_cur = dhin;
            }
            const ds0 = try cache.d_atoms.get(gpa, na * dh);
            const hw_0 = hop_w[0..dh];
            {
                const Ctx = struct {
                    ds: []T,
                    dh0a: []const T,
                    dm: []const T,
                    hw: []const T,
                    dh: usize,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        for (lo..hi) |i| {
                            const o = c.ds[i * c.dh ..][0..c.dh];
                            const d0 = c.dh0a[i * c.dh ..][0..c.dh];
                            const dm = c.dm[i * c.dh ..][0..c.dh];
                            for (o, d0, dm, c.hw) |*x, u, v, w| x.* = u + v * w;
                        }
                    }
                };
                self.rows(na, Ctx{ .ds = ds0, .dh0a = d_h0a, .dm = d_mjk, .hw = hw_0, .dh = dh }, Ctx.body);
            }
            self.addAtomsToEdges(dh_cur, ds0, g.dst, ne, dh);
            prelu_grad += try self.actBackwardInto(p, cache, dh_cur, cache.h0.data[0 .. ne * dh], cache.h[0].data[0 .. ne * dh], null, d_h0);
            return prelu_grad;
        }

        fn mpForwardVn(self: *const Self, p: []const T, g: Graph, cache: *Cache(T), h0: []const T, h0_act: []const T, a_out: []T, drop: bool, dsite: rng.Dropout) !void {
            const a = self.arch;
            const l = self.layout;
            const gpa = cache.gpa;
            const ne = g.n_edges;
            const na = g.n_atoms;
            const nm = g.n_mols;
            const dh = a.d_h;

            var hcur = h0_act;
            const g0 = try cache.vn_g[0].get(gpa, nm * dh);
            {
                const init_v = p[l.vn_init.?..][0..dh];
                for (0..nm) |m| @memcpy(g0[m * dh ..][0..dh], init_v);
            }

            for (1..a.depth) |t| {
                const step = t - 1;
                const mv = try cache.hop_atoms[step].get(gpa, na * dh);
                self.gatherSum(mv, hcur, g.in_start, g.in_list, dh);
                const msg = try cache.msg[t].get(gpa, ne * dh);
                self.edgeDiffFromMv(msg, mv, hcur, g.src, g.rev, ne, dh);

                const vin = try cache.vn_in[step].get(gpa, nm * dh);
                self.atomMeansByMol(vin, mv, g.mol_start, nm, dh);
                const g_prev = cache.vn_g[step].data[0 .. nm * dh];
                for (vin, g_prev) |*o, gp| o.* += gp;
                const vnorm = try cache.vn_normed[step].get(gpa, nm * dh);
                const vrrms = try cache.vn_rrms[step].get(gpa, nm);
                self.rmsNormFwdNet(vin, p[l.vn_norm_w.?..][0..dh], vnorm, vrrms, nm, dh);
                const mpre = try cache.vn_mlp_pre[step].get(gpa, nm * dh);
                try self.gemm(cache, Out.of(mpre, nm, dh), Op.of(vnorm, nm, dh), Op.transposeOf(p[l.vn_mlp_w1.?..][0 .. dh * dh], dh, dh), .zero, p[l.vn_mlp_b1.?..][0..dh]);
                const mact = try cache.vn_mlp_act[step].get(gpa, nm * dh);
                self.actDrop(p, mact, mpre, null, null);
                const g_next = try cache.vn_g[step + 1].get(gpa, nm * dh);
                @memcpy(g_next, g_prev);
                try self.gemm(cache, Out.of(g_next, nm, dh), Op.of(mact, nm, dh), Op.transposeOf(p[l.vn_mlp_w2.?..][0 .. dh * dh], dh, dh), .accumulate, p[l.vn_mlp_b2.?..][0..dh]);

                const bc = try cache.vn_bc.get(gpa, nm * dh);
                try self.gemm(cache, Out.of(bc, nm, dh), Op.of(g_next, nm, dh), Op.transposeOf(p[l.vn_to_edge.?..][0 .. dh * dh], dh, dh), .zero, null);

                const z = try cache.z[t].get(gpa, ne * dh);
                try self.gemm(cache, Out.of(z, ne, dh), Op.of(msg, ne, dh), Op.transposeOf(p[l.w_h..][0 .. dh * dh], dh, dh), .zero, if (l.b_h) |o| p[o..][0..dh] else null);
                self.addAtomsToEdges(z, bc, g.edge_batch, ne, dh);

                const hnext = try cache.h[t].get(gpa, ne * dh);
                const mask = if (drop) try cache.drop_h[t].get(gpa, ne * dh) else null;
                self.actDropResidual(p, hnext, z, h0, mask, if (drop) dsite.at(0, 1 + t) else null);
                hcur = hnext;
            }

            const s = try cache.s_atoms.get(gpa, na * dh);
            self.gatherSum(s, hcur, g.in_start, g.in_list, dh);
            const g_final = cache.vn_g[a.depth - 1].data[0 .. nm * dh];
            const wo_in = a.d_v + 2 * dh;
            const cm = try cache.cm.get(gpa, na * wo_in);
            {
                const Ctx = struct {
                    cm: []T,
                    V: []const f32,
                    s: []const T,
                    gf: []const T,
                    batch: []const u32,
                    dv: usize,
                    dh: usize,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        const w = c.dv + 2 * c.dh;
                        for (lo..hi) |i| {
                            const row = c.cm[i * w ..][0..w];
                            for (row[0..c.dv], c.V[i * c.dv ..][0..c.dv]) |*o, v| o.* = @floatCast(v);
                            @memcpy(row[c.dv .. c.dv + c.dh], c.s[i * c.dh ..][0..c.dh]);
                            @memcpy(row[c.dv + c.dh .. w], c.gf[c.batch[i] * c.dh ..][0..c.dh]);
                        }
                    }
                };
                self.rows(na, Ctx{ .cm = cm, .V = g.V, .s = s, .gf = g_final, .batch = g.batch, .dv = a.d_v, .dh = dh }, Ctx.body);
            }
            const a_pre = try cache.a_pre.get(gpa, na * dh);
            try self.gemm(cache, Out.of(a_pre, na, dh), Op.of(cm, na, wo_in), Op.transposeOf(p[l.w_o..][0 .. dh * wo_in], dh, wo_in), .zero, p[l.b_o..][0..dh]);
            const amask = if (drop) try cache.drop_a.get(gpa, na * dh) else null;
            self.applyReadoutNoAct(a_out, a_pre, amask, dsite, 100);
        }

        fn sumAtomsByMol(self: *const Self, out: []T, atoms: []const T, mol_start: []const u32, nm: usize, dh: usize) void {
            const Ctx = struct {
                out: []T,
                atoms: []const T,
                ms: []const u32,
                dh: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    for (lo..hi) |m| {
                        const o = c.out[m * c.dh ..][0..c.dh];
                        @memset(o, 0);
                        for (c.ms[m]..c.ms[m + 1]) |a| {
                            for (o, c.atoms[a * c.dh ..][0..c.dh]) |*d, v| d.* += v;
                        }
                    }
                }
            };
            self.rows(nm, Ctx{ .out = out, .atoms = atoms, .ms = mol_start, .dh = dh }, Ctx.body);
        }

        fn sumEdgesByMol(self: *const Self, out: []T, edges: []const T, g: Graph, dh: usize) void {
            const Ctx = struct {
                out: []T,
                edges: []const T,
                ms: []const u32,
                os: []const u32,
                ol: []const u32,
                dh: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    for (lo..hi) |m| {
                        const o = c.out[m * c.dh ..][0..c.dh];
                        @memset(o, 0);
                        for (c.ms[m]..c.ms[m + 1]) |a| {
                            for (c.ol[c.os[a]..c.os[a + 1]]) |e| {
                                for (o, c.edges[e * c.dh ..][0..c.dh]) |*d, v| d.* += v;
                            }
                        }
                    }
                }
            };
            self.rows(g.n_mols, Ctx{ .out = out, .edges = edges, .ms = g.mol_start, .os = g.out_start, .ol = g.out_list, .dh = dh }, Ctx.body);
        }

        fn addMolMeanToAtomGrad(self: *const Self, ds: []T, d_mol: []const T, g: Graph, dh: usize) void {
            const Ctx = struct {
                ds: []T,
                dm: []const T,
                ms: []const u32,
                dh: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    for (lo..hi) |m| {
                        const n = c.ms[m + 1] - c.ms[m];
                        if (n == 0) continue;
                        const cnt: T = @floatFromInt(n);
                        const src = c.dm[m * c.dh ..][0..c.dh];
                        for (c.ms[m]..c.ms[m + 1]) |a| {
                            for (c.ds[a * c.dh ..][0..c.dh], src) |*o, v| o.* += v / cnt;
                        }
                    }
                }
            };
            self.rows(g.n_mols, Ctx{ .ds = ds, .dm = d_mol, .ms = g.mol_start, .dh = dh }, Ctx.body);
        }

        fn mpBackwardVn(self: *const Self, p: []const T, grad: []T, g: Graph, cache: *Cache(T), d_ao: []T, d_h0: []T, drop: bool) !T {
            const a = self.arch;
            const l = self.layout;
            const gpa = cache.gpa;
            const ne = g.n_edges;
            const na = g.n_atoms;
            const nm = g.n_mols;
            const dh = a.d_h;
            const wo_in = a.d_v + 2 * dh;
            var prelu_grad: T = 0;

            self.maskBackwardOnly(d_ao, if (drop) cache.drop_a.data[0 .. na * dh] else null);
            const cm = cache.cm.data[0 .. na * wo_in];
            try self.gemmB(cache, Out.of(grad[l.w_o..][0 .. dh * wo_in], dh, wo_in), Op.transposeOf(d_ao, na, dh), Op.of(cm, na, wo_in), .zero, null);
            self.colSum(grad[l.b_o..][0..dh], d_ao, na, dh);

            const d_mv = try cache.d_mv.get(gpa, na * dh);
            const d_ga = try cache.d_atoms.get(gpa, na * dh);
            const wo_s: Op = .{ .data = p[l.w_o + a.d_v ..], .rows = dh, .cols = dh, .ld = wo_in };
            const wo_g: Op = .{ .data = p[l.w_o + a.d_v + dh ..], .rows = dh, .cols = dh, .ld = wo_in };
            try self.gemmB(cache, Out.of(d_mv, na, dh), Op.of(d_ao, na, dh), wo_s, .zero, null);
            try self.gemmB(cache, Out.of(d_ga, na, dh), Op.of(d_ao, na, dh), wo_g, .zero, null);

            const d_g = try cache.d_vn_m.get(gpa, nm * dh);
            self.sumAtomsByMol(d_g, d_ga, g.mol_start, nm, dh);

            var dh_cur = try cache.d_e1.get(gpa, ne * dh);
            self.scatterAtomsToEdges(dh_cur, d_mv, g.dst, ne, dh);

            var t = a.depth;
            while (t > 1) {
                t -= 1;
                const step = t - 1;
                const z = cache.z[t].data[0 .. ne * dh];
                const hpost = cache.h[t].data[0 .. ne * dh];
                prelu_grad += try self.actBackwardInto(p, cache, dh_cur, z, hpost, if (drop) cache.drop_h[t].data[0 .. ne * dh] else null, d_h0);
                const dz = dh_cur;
                const msg = cache.msg[t].data[0 .. ne * dh];
                try self.gemmB(cache, Out.of(grad[l.w_h..][0 .. dh * dh], dh, dh), Op.transposeOf(dz, ne, dh), Op.of(msg, ne, dh), .accumulate, null);
                if (l.b_h) |o| self.colSumAdd(grad[o..][0..dh], dz, ne, dh);

                const d_em = try cache.d_edge_mol.get(gpa, nm * dh);
                self.sumEdgesByMol(d_em, dz, g, dh);
                const g_next = cache.vn_g[step + 1].data[0 .. nm * dh];
                try self.gemmB(cache, Out.of(grad[l.vn_to_edge.?..][0 .. dh * dh], dh, dh), Op.transposeOf(d_em, nm, dh), Op.of(g_next, nm, dh), .accumulate, null);
                try self.gemmB(cache, Out.of(d_g, nm, dh), Op.of(d_em, nm, dh), Op.of(p[l.vn_to_edge.?..][0 .. dh * dh], dh, dh), .accumulate, null);

                const mact = cache.vn_mlp_act[step].data[0 .. nm * dh];
                try self.gemmB(cache, Out.of(grad[l.vn_mlp_w2.?..][0 .. dh * dh], dh, dh), Op.transposeOf(d_g, nm, dh), Op.of(mact, nm, dh), .accumulate, null);
                self.colSumAdd(grad[l.vn_mlp_b2.?..][0..dh], d_g, nm, dh);
                const d_mact = try cache.d_vn_act.get(gpa, nm * dh);
                try self.gemmB(cache, Out.of(d_mact, nm, dh), Op.of(d_g, nm, dh), Op.of(p[l.vn_mlp_w2.?..][0 .. dh * dh], dh, dh), .zero, null);
                prelu_grad += try self.actBackward(p, cache, d_mact, cache.vn_mlp_pre[step].data[0 .. nm * dh], mact, null);
                const vnorm = cache.vn_normed[step].data[0 .. nm * dh];
                try self.gemmB(cache, Out.of(grad[l.vn_mlp_w1.?..][0 .. dh * dh], dh, dh), Op.transposeOf(d_mact, nm, dh), Op.of(vnorm, nm, dh), .accumulate, null);
                self.colSumAdd(grad[l.vn_mlp_b1.?..][0..dh], d_mact, nm, dh);
                const d_vnorm = try cache.d_vn_norm.get(gpa, nm * dh);
                try self.gemmB(cache, Out.of(d_vnorm, nm, dh), Op.of(d_mact, nm, dh), Op.of(p[l.vn_mlp_w1.?..][0 .. dh * dh], dh, dh), .zero, null);
                const d_vin = try cache.d_vn_in.get(gpa, nm * dh);
                try self.rmsNormBwdNet(cache, d_vnorm, cache.vn_in[step].data[0 .. nm * dh], p[l.vn_norm_w.?..][0..dh], cache.vn_rrms[step].data[0..nm], d_vin, grad[l.vn_norm_w.?..][0..dh], nm, dh);
                for (d_g, d_vin) |*o, v| o.* += v;

                const dm = if (dh_cur.ptr == cache.d_e1.data.ptr) try cache.d_e2.get(gpa, ne * dh) else try cache.d_e1.get(gpa, ne * dh);
                try self.gemmB(cache, Out.of(dm, ne, dh), Op.of(dz, ne, dh), Op.of(p[l.w_h..][0 .. dh * dh], dh, dh), .zero, null);
                const ds = try cache.d_atoms.get(gpa, na * dh);
                self.gatherSum(ds, dm, g.out_start, g.out_list, dh);
                self.addMolMeanToAtomGrad(ds, d_vin, g, dh);
                const dhin = dz;
                {
                    const Ctx = struct {
                        out: []T,
                        ds: []const T,
                        dm: []const T,
                        dst: []const u32,
                        rev: []const u32,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            for (lo..hi) |e| {
                                const row = c.out[e * c.dh ..][0..c.dh];
                                const a_d = c.ds[c.dst[e] * c.dh ..][0..c.dh];
                                const mr = c.dm[c.rev[e] * c.dh ..][0..c.dh];
                                for (row, a_d, mr) |*o, u, v| o.* = u - v;
                            }
                        }
                    };
                    self.rows(ne, Ctx{ .out = dhin, .ds = ds, .dm = dm, .dst = g.dst, .rev = g.rev, .dh = dh }, Ctx.body);
                }
                dh_cur = dhin;
            }
            self.colSum(grad[l.vn_init.?..][0..dh], d_g, nm, dh);
            prelu_grad += try self.actBackwardInto(p, cache, dh_cur, cache.h0.data[0 .. ne * dh], cache.h[0].data[0 .. ne * dh], null, d_h0);
            return prelu_grad;
        }

        fn mpForwardModern(self: *const Self, p: []const T, g: Graph, cache: *Cache(T), h0: []const T, h0_act: []const T, a_out: []T, drop: bool, dsite: rng.Dropout) !void {
            const a = self.arch;
            const l = self.layout;
            const gpa = cache.gpa;
            const ne = g.n_edges;
            const na = g.n_atoms;
            const nm = g.n_mols;
            const dh = a.d_h;
            const use_vn = a.usesVn();

            var hcur = h0_act;
            const hat0 = try cache.hop_atoms[0].get(gpa, na * dh);
            self.gatherSum(hat0, hcur, g.in_start, g.in_list, dh);
            if (use_vn) {
                const g0 = try cache.vn_g[0].get(gpa, nm * dh);
                const init_v = p[l.vn_init.?..][0..dh];
                for (0..nm) |m| @memcpy(g0[m * dh ..][0..dh], init_v);
            }

            for (0..a.depth - 1) |step| {
                const t = step + 1;
                const mv = cache.hop_atoms[step].data[0 .. na * dh];
                const me = try cache.msg[t].get(gpa, ne * dh);
                self.edgeDiffFromMv(me, mv, hcur, g.src, g.rev, ne, dh);

                const mnorm = try cache.mod_normed[step].get(gpa, ne * dh);
                const mrrms = try cache.mod_rrms[step].get(gpa, ne);
                self.rmsNormFwdNet(me, p[l.hop_norm_w[step]..][0..dh], mnorm, mrrms, ne, dh);
                const mact = try cache.mod_act[step].get(gpa, ne * dh);
                self.actDrop(p, mact, mnorm, null, null);

                const upd = try cache.z[t].get(gpa, ne * dh);
                try self.gemm(cache, Out.of(upd, ne, dh), Op.of(mact, ne, dh), Op.transposeOf(p[l.hop_wh[step]..][0 .. dh * dh], dh, dh), .zero, p[l.hop_bh[step]..][0..dh]);
                try self.gemm(cache, Out.of(upd, ne, dh), Op.of(h0, ne, dh), Op.transposeOf(p[l.hop_w0[step]..][0 .. dh * dh], dh, dh), .accumulate, null);

                if (use_vn) {
                    const vin = try cache.vn_in[step].get(gpa, nm * dh);
                    self.atomMeansByMol(vin, mv, g.mol_start, nm, dh);
                    const g_prev = cache.vn_g[step].data[0 .. nm * dh];
                    for (vin, g_prev) |*o, gp| o.* += gp;
                    const vnorm = try cache.vn_normed[step].get(gpa, nm * dh);
                    const vrrms = try cache.vn_rrms[step].get(gpa, nm);
                    self.rmsNormFwdNet(vin, p[l.vn_norms_w[step]..][0..dh], vnorm, vrrms, nm, dh);
                    const mpre = try cache.vn_mlp_pre[step].get(gpa, nm * dh);
                    try self.gemm(cache, Out.of(mpre, nm, dh), Op.of(vnorm, nm, dh), Op.transposeOf(p[l.vn_mlps_w1[step]..][0 .. dh * dh], dh, dh), .zero, p[l.vn_mlps_b1[step]..][0..dh]);
                    const vact = try cache.vn_mlp_act[step].get(gpa, nm * dh);
                    self.actDrop(p, vact, mpre, null, null);
                    const g_next = try cache.vn_g[step + 1].get(gpa, nm * dh);
                    @memcpy(g_next, g_prev);
                    try self.gemm(cache, Out.of(g_next, nm, dh), Op.of(vact, nm, dh), Op.transposeOf(p[l.vn_mlps_w2[step]..][0 .. dh * dh], dh, dh), .accumulate, p[l.vn_mlps_b2[step]..][0..dh]);
                    const bc = try cache.vn_bc.get(gpa, nm * dh);
                    try self.gemm(cache, Out.of(bc, nm, dh), Op.of(g_next, nm, dh), Op.transposeOf(p[l.vn_to_edges[step]..][0 .. dh * dh], dh, dh), .zero, null);
                    self.addAtomsToEdges(upd, bc, g.edge_batch, ne, dh);
                }

                const h_upd = try cache.mod_upd[step].get(gpa, ne * dh);
                const mask = if (drop) try cache.drop_h[t].get(gpa, ne * dh) else null;
                self.actDrop(p, h_upd, upd, mask, if (drop) dsite.at(0, 1 + t) else null);
                const h_next = try cache.h[t].get(gpa, ne * dh);
                const CtxAdd = struct {
                    dst: []T,
                    a: []const T,
                    b: []const T,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        for (c.dst[lo..hi], c.a[lo..hi], c.b[lo..hi]) |*o, u, v| o.* = u + v;
                    }
                };
                self.elems(ne * dh, CtxAdd{ .dst = h_next, .a = hcur, .b = h_upd }, CtxAdd.body);
                hcur = h_next;
                const hat = try cache.hop_atoms[t].get(gpa, na * dh);
                self.gatherSum(hat, hcur, g.in_start, g.in_list, dh);
            }

            const hop_w = try cache.hop_w.get(gpa, a.depth * dh);
            arch_ops.hopSoftmaxFwd(T, p[l.hop_logits.?..][0 .. a.depth * dh], hop_w, a.depth, dh);
            const m_jk = try cache.m_jk.get(gpa, na * dh);
            self.jkCombine(cache.hop_atoms, hop_w, m_jk, na, dh, a.depth);

            const wo_in = a.mpOutIn();
            const cm = try cache.cm.get(gpa, na * wo_in);
            const h0_a = cache.hop_atoms[0].data[0 .. na * dh];
            const g_fin: ?[]const T = if (use_vn) cache.vn_g[a.depth - 1].data[0 .. nm * dh] else null;
            {
                const Ctx = struct {
                    cm: []T,
                    V: []const f32,
                    h0a: []const T,
                    mjk: []const T,
                    gf: ?[]const T,
                    batch: []const u32,
                    dv: usize,
                    dh: usize,
                    wo_in: usize,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        for (lo..hi) |i| {
                            const row = c.cm[i * c.wo_in ..][0..c.wo_in];
                            for (row[0..c.dv], c.V[i * c.dv ..][0..c.dv]) |*o, v| o.* = @floatCast(v);
                            @memcpy(row[c.dv .. c.dv + c.dh], c.h0a[i * c.dh ..][0..c.dh]);
                            @memcpy(row[c.dv + c.dh .. c.dv + 2 * c.dh], c.mjk[i * c.dh ..][0..c.dh]);
                            if (c.gf) |gf| @memcpy(row[c.dv + 2 * c.dh .. c.wo_in], gf[c.batch[i] * c.dh ..][0..c.dh]);
                        }
                    }
                };
                self.rows(na, Ctx{ .cm = cm, .V = g.V, .h0a = h0_a, .mjk = m_jk, .gf = g_fin, .batch = g.batch, .dv = a.d_v, .dh = dh, .wo_in = wo_in }, Ctx.body);
            }
            const onorm = try cache.out_normed.get(gpa, na * wo_in);
            const orrms = try cache.out_rrms.get(gpa, na);
            self.rmsNormFwdNet(cm, p[l.out_norm_w.?..][0..wo_in], onorm, orrms, na, wo_in);
            const a_pre = try cache.a_pre.get(gpa, na * dh);
            try self.gemm(cache, Out.of(a_pre, na, dh), Op.of(onorm, na, wo_in), Op.transposeOf(p[l.w_o..][0 .. dh * wo_in], dh, wo_in), .zero, p[l.b_o..][0..dh]);
            const amask = if (drop) try cache.drop_a.get(gpa, na * dh) else null;
            self.applyReadoutNoAct(a_out, a_pre, amask, dsite, 100);
        }

        fn mpBackwardModern(self: *const Self, p: []const T, grad: []T, g: Graph, cache: *Cache(T), d_ao: []T, d_h0: []T, drop: bool) !T {
            const a = self.arch;
            const l = self.layout;
            const gpa = cache.gpa;
            const ne = g.n_edges;
            const na = g.n_atoms;
            const nm = g.n_mols;
            const dh = a.d_h;
            const use_vn = a.usesVn();
            const wo_in = a.mpOutIn();
            var prelu_grad: T = 0;

            self.maskBackwardOnly(d_ao, if (drop) cache.drop_a.data[0 .. na * dh] else null);
            const onorm = cache.out_normed.data[0 .. na * wo_in];
            try self.gemmB(cache, Out.of(grad[l.w_o..][0 .. dh * wo_in], dh, wo_in), Op.transposeOf(d_ao, na, dh), Op.of(onorm, na, wo_in), .zero, null);
            self.colSum(grad[l.b_o..][0..dh], d_ao, na, dh);

            const d_onorm = try cache.d_out_cm.get(gpa, na * wo_in);
            try self.gemmB(cache, Out.of(d_onorm, na, wo_in), Op.of(d_ao, na, dh), Op.of(p[l.w_o..][0 .. dh * wo_in], dh, wo_in), .zero, null);
            const d_cm = try cache.d_e2.get(gpa, na * wo_in);
            try self.rmsNormBwdNet(cache, d_onorm, cache.cm.data[0 .. na * wo_in], p[l.out_norm_w.?..][0..wo_in], cache.out_rrms.data[0..na], d_cm, grad[l.out_norm_w.?..][0..wo_in], na, wo_in);

            const d_h0a = try cache.d_mv.get(gpa, na * dh);
            const d_mjk = try cache.d_mjk.get(gpa, na * dh);
            const d_g: []T = if (use_vn) try cache.d_vn_m.get(gpa, nm * dh) else &.{};
            {
                const Ctx = struct {
                    dcm: []const T,
                    dh0a: []T,
                    dmjk: []T,
                    dga: ?[]T,
                    dv: usize,
                    dh: usize,
                    wo_in: usize,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        for (lo..hi) |i| {
                            const row = c.dcm[i * c.wo_in ..][0..c.wo_in];
                            @memcpy(c.dh0a[i * c.dh ..][0..c.dh], row[c.dv .. c.dv + c.dh]);
                            @memcpy(c.dmjk[i * c.dh ..][0..c.dh], row[c.dv + c.dh .. c.dv + 2 * c.dh]);
                            if (c.dga) |ga| @memcpy(ga[i * c.dh ..][0..c.dh], row[c.dv + 2 * c.dh .. c.wo_in]);
                        }
                    }
                };
                const d_ga_opt: ?[]T = if (use_vn) try cache.d_atoms.get(gpa, na * dh) else null;
                self.rows(na, Ctx{ .dcm = d_cm, .dh0a = d_h0a, .dmjk = d_mjk, .dga = d_ga_opt, .dv = a.d_v, .dh = dh, .wo_in = wo_in }, Ctx.body);
                if (d_ga_opt) |dga| self.sumAtomsByMol(d_g, dga, g.mol_start, nm, dh);
            }

            const hop_w = cache.hop_w.data[0 .. a.depth * dh];
            const d_hop_w = try cache.d_hop_w.get(gpa, a.depth * dh);
            @memset(d_hop_w, 0);
            const n_chunks = @max((na + row_grain - 1) / row_grain, 1);
            const parts = try cache.norm_parts.get(gpa, n_chunks * dh);
            for (0..a.depth) |t| {
                @memset(parts, 0);
                const hat = cache.hop_atoms[t].data[0 .. na * dh];
                const Ctx = struct {
                    dm: []const T,
                    hat: []const T,
                    parts: []T,
                    dh: usize,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        const dst = c.parts[(lo / row_grain) * c.dh ..][0..c.dh];
                        for (lo..hi) |i| {
                            for (dst, c.dm[i * c.dh ..][0..c.dh], c.hat[i * c.dh ..][0..c.dh]) |*o, u, v| o.* += u * v;
                        }
                    }
                };
                self.rows(na, Ctx{ .dm = d_mjk, .hat = hat, .parts = parts, .dh = dh }, Ctx.body);
                const dw_t = d_hop_w[t * dh ..][0..dh];
                for (0..n_chunks) |c| {
                    for (dw_t, parts[c * dh ..][0..dh]) |*o, v| o.* += v;
                }
            }
            arch_ops.hopSoftmaxBwd(T, d_hop_w, hop_w, grad[l.hop_logits.?..][0 .. a.depth * dh], a.depth, dh);

            const dh_acc = try cache.d_e1.get(gpa, ne * dh);
            @memset(dh_acc, 0);
            const h0 = cache.h0.data[0 .. ne * dh];

            var step_rev = a.depth - 1;
            while (step_rev > 0) {
                step_rev -= 1;
                const t = step_rev + 1;
                const ds = try cache.d_atoms.get(gpa, na * dh);
                const hw_t = hop_w[t * dh ..][0..dh];
                {
                    const Ctx = struct {
                        ds: []T,
                        dm: []const T,
                        hw: []const T,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            for (lo..hi) |i| {
                                for (c.ds[i * c.dh ..][0..c.dh], c.dm[i * c.dh ..][0..c.dh], c.hw) |*o, v, w| o.* = v * w;
                            }
                        }
                    };
                    self.rows(na, Ctx{ .ds = ds, .dm = d_mjk, .hw = hw_t, .dh = dh }, Ctx.body);
                }
                self.addAtomsToEdges(dh_acc, ds, g.dst, ne, dh);

                const d_upd = try cache.d_mod_upd.get(gpa, ne * dh);
                @memcpy(d_upd, dh_acc);
                prelu_grad += try self.actBackward(p, cache, d_upd, cache.z[t].data[0 .. ne * dh], cache.mod_upd[step_rev].data[0 .. ne * dh], if (drop) cache.drop_h[t].data[0 .. ne * dh] else null);

                try self.gemmB(cache, Out.of(grad[l.hop_wh[step_rev]..][0 .. dh * dh], dh, dh), Op.transposeOf(d_upd, ne, dh), Op.of(cache.mod_act[step_rev].data[0 .. ne * dh], ne, dh), .zero, null);
                self.colSum(grad[l.hop_bh[step_rev]..][0..dh], d_upd, ne, dh);
                try self.gemmB(cache, Out.of(grad[l.hop_w0[step_rev]..][0 .. dh * dh], dh, dh), Op.transposeOf(d_upd, ne, dh), Op.of(h0, ne, dh), .zero, null);
                try self.gemmB(cache, Out.of(d_h0, ne, dh), Op.of(d_upd, ne, dh), Op.of(p[l.hop_w0[step_rev]..][0 .. dh * dh], dh, dh), .accumulate, null);

                var d_vin_ptr: ?[]const T = null;
                if (use_vn) {
                    const d_em = try cache.d_edge_mol.get(gpa, nm * dh);
                    self.sumEdgesByMol(d_em, d_upd, g, dh);
                    const g_next = cache.vn_g[step_rev + 1].data[0 .. nm * dh];
                    try self.gemmB(cache, Out.of(grad[l.vn_to_edges[step_rev]..][0 .. dh * dh], dh, dh), Op.transposeOf(d_em, nm, dh), Op.of(g_next, nm, dh), .zero, null);
                    try self.gemmB(cache, Out.of(d_g, nm, dh), Op.of(d_em, nm, dh), Op.of(p[l.vn_to_edges[step_rev]..][0 .. dh * dh], dh, dh), .accumulate, null);

                    const vact = cache.vn_mlp_act[step_rev].data[0 .. nm * dh];
                    try self.gemmB(cache, Out.of(grad[l.vn_mlps_w2[step_rev]..][0 .. dh * dh], dh, dh), Op.transposeOf(d_g, nm, dh), Op.of(vact, nm, dh), .zero, null);
                    self.colSum(grad[l.vn_mlps_b2[step_rev]..][0..dh], d_g, nm, dh);
                    const d_vact = try cache.d_vn_act.get(gpa, nm * dh);
                    try self.gemmB(cache, Out.of(d_vact, nm, dh), Op.of(d_g, nm, dh), Op.of(p[l.vn_mlps_w2[step_rev]..][0 .. dh * dh], dh, dh), .zero, null);
                    prelu_grad += try self.actBackward(p, cache, d_vact, cache.vn_mlp_pre[step_rev].data[0 .. nm * dh], vact, null);
                    const vnorm = cache.vn_normed[step_rev].data[0 .. nm * dh];
                    try self.gemmB(cache, Out.of(grad[l.vn_mlps_w1[step_rev]..][0 .. dh * dh], dh, dh), Op.transposeOf(d_vact, nm, dh), Op.of(vnorm, nm, dh), .zero, null);
                    self.colSum(grad[l.vn_mlps_b1[step_rev]..][0..dh], d_vact, nm, dh);
                    const d_vnorm = try cache.d_vn_norm.get(gpa, nm * dh);
                    try self.gemmB(cache, Out.of(d_vnorm, nm, dh), Op.of(d_vact, nm, dh), Op.of(p[l.vn_mlps_w1[step_rev]..][0 .. dh * dh], dh, dh), .zero, null);
                    const d_vin = try cache.d_vn_in.get(gpa, nm * dh);
                    try self.rmsNormBwdNet(cache, d_vnorm, cache.vn_in[step_rev].data[0 .. nm * dh], p[l.vn_norms_w[step_rev]..][0..dh], cache.vn_rrms[step_rev].data[0..nm], d_vin, grad[l.vn_norms_w[step_rev]..][0..dh], nm, dh);
                    for (d_g, d_vin) |*o, v| o.* += v;
                    d_vin_ptr = d_vin;
                }

                const d_mact = try cache.d_mod_act.get(gpa, ne * dh);
                try self.gemmB(cache, Out.of(d_mact, ne, dh), Op.of(d_upd, ne, dh), Op.of(p[l.hop_wh[step_rev]..][0 .. dh * dh], dh, dh), .zero, null);
                prelu_grad += try self.actBackward(p, cache, d_mact, cache.mod_normed[step_rev].data[0 .. ne * dh], cache.mod_act[step_rev].data[0 .. ne * dh], null);
                const d_me = try cache.d_mod_me.get(gpa, ne * dh);
                try self.rmsNormBwdNet(cache, d_mact, cache.msg[t].data[0 .. ne * dh], p[l.hop_norm_w[step_rev]..][0..dh], cache.mod_rrms[step_rev].data[0..ne], d_me, grad[l.hop_norm_w[step_rev]..][0..dh], ne, dh);

                const ds_back = try cache.d_atoms.get(gpa, na * dh);
                self.gatherSum(ds_back, d_me, g.out_start, g.out_list, dh);
                if (d_vin_ptr) |d_vin| self.addMolMeanToAtomGrad(ds_back, d_vin, g, dh);
                {
                    const Ctx = struct {
                        acc: []T,
                        ds: []const T,
                        dme: []const T,
                        dst: []const u32,
                        rev: []const u32,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            for (lo..hi) |e| {
                                const row = c.acc[e * c.dh ..][0..c.dh];
                                const a_d = c.ds[c.dst[e] * c.dh ..][0..c.dh];
                                const mr = c.dme[c.rev[e] * c.dh ..][0..c.dh];
                                for (row, a_d, mr) |*o, u, v| o.* += u - v;
                            }
                        }
                    };
                    self.rows(ne, Ctx{ .acc = dh_acc, .ds = ds_back, .dme = d_me, .dst = g.dst, .rev = g.rev, .dh = dh }, Ctx.body);
                }
            }

            if (use_vn) self.colSum(grad[l.vn_init.?..][0..dh], d_g, nm, dh);
            const ds0 = try cache.d_atoms.get(gpa, na * dh);
            const hw_0 = hop_w[0..dh];
            {
                const Ctx = struct {
                    ds: []T,
                    dh0a: []const T,
                    dm: []const T,
                    hw: []const T,
                    dh: usize,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        for (lo..hi) |i| {
                            for (c.ds[i * c.dh ..][0..c.dh], c.dh0a[i * c.dh ..][0..c.dh], c.dm[i * c.dh ..][0..c.dh], c.hw) |*o, u, v, w| o.* = u + v * w;
                        }
                    }
                };
                self.rows(na, Ctx{ .ds = ds0, .dh0a = d_h0a, .dm = d_mjk, .hw = hw_0, .dh = dh }, Ctx.body);
            }
            self.addAtomsToEdges(dh_acc, ds0, g.dst, ne, dh);
            prelu_grad += try self.actBackwardInto(p, cache, dh_acc, h0, cache.h[0].data[0 .. ne * dh], null, d_h0);
            return prelu_grad;
        }

        fn learnedAggForward(self: *const Self, p: []const T, g: Graph, cache: *Cache(T), gm: []T, a_out: []const T) !void {
            const a = self.arch;
            const l = self.layout;
            const gpa = cache.gpa;
            const nm = g.n_mols;
            const na = g.n_atoms;
            const dh = a.d_h;
            const mult = a.aggregation.pnaFeatMult();
            const feat = try cache.agg_feat.get(gpa, nm * mult * dh);

            const sum_buf = try cache.agg_sum.get(gpa, nm * dh);
            const mean_buf = try cache.agg_mean.get(gpa, nm * dh);
            const need_pna_stats = switch (a.aggregation) {
                .pna_sum, .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced => true,
                else => false,
            };
            const max_buf: []T = if (need_pna_stats) try cache.agg_max.get(gpa, nm * dh) else &.{};
            const sd_buf: []T = if (need_pna_stats) try cache.agg_sd.get(gpa, nm * dh) else &.{};

            {
                const Ctx = struct {
                    a_out: []const T,
                    ms: []const u32,
                    sum_b: []T,
                    mean_b: []T,
                    max_b: []T,
                    sd_b: []T,
                    need_pna: bool,
                    dh: usize,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        for (lo..hi) |m| {
                            const lo_a = c.ms[m];
                            const hi_a = c.ms[m + 1];
                            const n = hi_a - lo_a;
                            const cnt: f64 = @floatFromInt(@max(n, 1));
                            const inv_cnt: f64 = 1.0 / cnt;
                            const s_row = c.sum_b[m * c.dh ..][0..c.dh];
                            const m_row = c.mean_b[m * c.dh ..][0..c.dh];
                            @memset(s_row, 0);
                            for (lo_a..hi_a) |i| {
                                for (s_row, c.a_out[i * c.dh ..][0..c.dh]) |*o, v| o.* += v;
                            }
                            for (m_row, s_row) |*o, sv| o.* = @floatCast(@as(f64, @floatCast(sv)) * inv_cnt);
                            if (c.need_pna) {
                                const mx_row = c.max_b[m * c.dh ..][0..c.dh];
                                const sd_row = c.sd_b[m * c.dh ..][0..c.dh];
                                if (n == 0) {
                                    @memset(mx_row, 0);
                                    for (sd_row) |*o| o.* = @sqrt(1e-5);
                                } else {
                                    @memcpy(mx_row, c.a_out[lo_a * c.dh ..][0..c.dh]);
                                    for (lo_a + 1..hi_a) |i| {
                                        for (mx_row, c.a_out[i * c.dh ..][0..c.dh]) |*o, v| {
                                            if (v > o.*) o.* = v;
                                        }
                                    }
                                    for (0..c.dh) |j| {
                                        const mu: f64 = @floatCast(m_row[j]);
                                        var sq: f64 = 0;
                                        for (lo_a..hi_a) |i| {
                                            const d = @as(f64, @floatCast(c.a_out[i * c.dh + j])) - mu;
                                            sq += d * d;
                                        }
                                        sd_row[j] = @floatCast(@sqrt(@max(sq * inv_cnt, 0.0) + 1e-5));
                                    }
                                }
                            }
                        }
                    }
                };
                self.rows(nm, Ctx{
                    .a_out = a_out,
                    .ms = g.mol_start,
                    .sum_b = sum_buf,
                    .mean_b = mean_buf,
                    .max_b = max_buf,
                    .sd_b = sd_buf,
                    .need_pna = need_pna_stats,
                    .dh = dh,
                }, Ctx.body);
            }

            switch (a.aggregation) {
                .mean_sum => {
                    const Ctx = struct {
                        feat: []T,
                        mean_b: []const T,
                        sum_b: []const T,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            const w = 2 * c.dh;
                            for (lo..hi) |m| {
                                const dst = c.feat[m * w ..][0..w];
                                @memcpy(dst[0..c.dh], c.mean_b[m * c.dh ..][0..c.dh]);
                                for (dst[c.dh..w], c.sum_b[m * c.dh ..][0..c.dh]) |*o, sv| o.* = sv / 20.0;
                            }
                        }
                    };
                    self.rows(nm, Ctx{ .feat = feat, .mean_b = mean_buf, .sum_b = sum_buf, .dh = dh }, Ctx.body);
                },
                .pna_sum => {
                    const Ctx = struct {
                        feat: []T,
                        mean_b: []const T,
                        sum_b: []const T,
                        max_b: []const T,
                        sd_b: []const T,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            const w = 4 * c.dh;
                            for (lo..hi) |m| {
                                const dst = c.feat[m * w ..][0..w];
                                @memcpy(dst[0..c.dh], c.mean_b[m * c.dh ..][0..c.dh]);
                                for (dst[c.dh .. 2 * c.dh], c.sum_b[m * c.dh ..][0..c.dh]) |*o, sv| o.* = sv / 20.0;
                                @memcpy(dst[2 * c.dh .. 3 * c.dh], c.max_b[m * c.dh ..][0..c.dh]);
                                @memcpy(dst[3 * c.dh .. 4 * c.dh], c.sd_b[m * c.dh ..][0..c.dh]);
                            }
                        }
                    };
                    self.rows(nm, Ctx{ .feat = feat, .mean_b = mean_buf, .sum_b = sum_buf, .max_b = max_buf, .sd_b = sd_buf, .dh = dh }, Ctx.body);
                },
                .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced => {
                    const mn = try cache.agg_ln_mean_out.get(gpa, nm * dh);
                    const mr = try cache.agg_ln_mean_r.get(gpa, nm);
                    const ms = try cache.agg_ln_mean_std.get(gpa, nm);
                    self.layerNormFwdNet(mean_buf, p[l.agg_ln_mean_w.?..][0..dh], p[l.agg_ln_mean_b.?..][0..dh], mn, mr, ms, nm, dh);

                    const mxn = try cache.d_agg_max.get(gpa, nm * dh);
                    const mxr = try cache.agg_ln_max_r.get(gpa, nm);
                    const mxs = try cache.agg_ln_max_std.get(gpa, nm);
                    self.layerNormFwdNet(max_buf, p[l.agg_ln_max_w.?..][0..dh], p[l.agg_ln_max_b.?..][0..dh], mxn, mxr, mxs, nm, dh);

                    const sdn = try cache.d_agg_sd.get(gpa, nm * dh);
                    const sdr = try cache.agg_ln_std_r.get(gpa, nm);
                    const sds = try cache.agg_ln_std_std.get(gpa, nm);
                    self.layerNormFwdNet(sd_buf, p[l.agg_ln_std_w.?..][0..dh], p[l.agg_ln_std_b.?..][0..dh], sdn, sdr, sds, nm, dh);

                    var lns_out: []const T = &.{};
                    if (a.aggregation == .pna_dual_balanced) {
                        const lsin = try cache.agg_ln_sum_in.get(gpa, nm * dh);
                        for (lsin, sum_buf) |*o, sv| o.* = arch_ops.asinh(T, sv / 40.0);
                        const lsout = try cache.d_agg_ln_sum_in.get(gpa, nm * dh);
                        const lsr = try cache.agg_ln_sum_r.get(gpa, nm);
                        const lss = try cache.agg_ln_sum_std.get(gpa, nm);
                        self.layerNormFwdNet(lsin, p[l.agg_ln_sum_w.?..][0..dh], p[l.agg_ln_sum_b.?..][0..dh], lsout, lsr, lss, nm, dh);
                        lns_out = lsout;
                    }

                    const Ctx = struct {
                        feat: []T,
                        mn: []const T,
                        mxn: []const T,
                        sdn: []const T,
                        sum_b: []const T,
                        lns: []const T,
                        ms: []const u32,
                        agg: Aggregation,
                        mult: usize,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            const inv_log26: f64 = 1.0 / @log(26.0);
                            const inv_asinh1: f64 = 1.0 / std.math.asinh(@as(f64, 1.0));
                            const w = c.mult * c.dh;
                            for (lo..hi) |m| {
                                const cnt: f64 = @floatFromInt(@max(c.ms[m + 1] - c.ms[m], 1));
                                const log_scale: f64 = std.math.log1p(cnt) * inv_log26;
                                const dst = c.feat[m * w ..][0..w];
                                const m_row = c.mn[m * c.dh ..][0..c.dh];
                                @memcpy(dst[0..c.dh], m_row);
                                for (dst[c.dh .. 2 * c.dh], m_row) |*o, mv| o.* = @floatCast(@as(f64, @floatCast(mv)) * log_scale);
                                switch (c.agg) {
                                    .pna_log => {
                                        @memcpy(dst[2 * c.dh .. 3 * c.dh], c.mxn[m * c.dh ..][0..c.dh]);
                                        @memcpy(dst[3 * c.dh .. 4 * c.dh], c.sdn[m * c.dh ..][0..c.dh]);
                                    },
                                    .pna_dual => {
                                        for (dst[2 * c.dh .. 3 * c.dh], c.sum_b[m * c.dh ..][0..c.dh]) |*o, sv| o.* = sv / 20.0;
                                        @memcpy(dst[3 * c.dh .. 4 * c.dh], c.mxn[m * c.dh ..][0..c.dh]);
                                        @memcpy(dst[4 * c.dh .. 5 * c.dh], c.sdn[m * c.dh ..][0..c.dh]);
                                    },
                                    .pna_dual_smooth => {
                                        for (dst[2 * c.dh .. 3 * c.dh], c.sum_b[m * c.dh ..][0..c.dh]) |*o, sv| o.* = 2.0 * arch_ops.asinh(T, sv / 40.0);
                                        @memcpy(dst[3 * c.dh .. 4 * c.dh], c.mxn[m * c.dh ..][0..c.dh]);
                                        @memcpy(dst[4 * c.dh .. 5 * c.dh], c.sdn[m * c.dh ..][0..c.dh]);
                                    },
                                    .pna_dual_balanced => {
                                        const asinh_scale: f64 = std.math.asinh(cnt / 25.0) * inv_asinh1;
                                        for (dst[2 * c.dh .. 3 * c.dh], c.lns[m * c.dh ..][0..c.dh]) |*o, lv| {
                                            o.* = @floatCast(0.5 * @as(f64, @floatCast(lv)) * asinh_scale);
                                        }
                                        @memcpy(dst[3 * c.dh .. 4 * c.dh], c.mxn[m * c.dh ..][0..c.dh]);
                                        @memcpy(dst[4 * c.dh .. 5 * c.dh], c.sdn[m * c.dh ..][0..c.dh]);
                                    },
                                    else => unreachable,
                                }
                            }
                        }
                    };
                    self.rows(nm, Ctx{
                        .feat = feat,
                        .mn = mn,
                        .mxn = mxn,
                        .sdn = sdn,
                        .sum_b = sum_buf,
                        .lns = lns_out,
                        .ms = g.mol_start,
                        .agg = a.aggregation,
                        .mult = mult,
                        .dh = dh,
                    }, Ctx.body);
                },
                .gated_attn_sum => {
                    const d_mid = dh / 2;
                    const gpre = try cache.agg_gate_pre.get(gpa, na * d_mid);
                    try self.gemm(cache, Out.of(gpre, na, d_mid), Op.of(a_out, na, dh), Op.transposeOf(p[l.agg_gate_w1.?..][0 .. d_mid * dh], d_mid, dh), .zero, p[l.agg_gate_b1.?..][0..d_mid]);
                    const gact = try cache.agg_gate_act.get(gpa, na * d_mid);
                    {
                        const CtxS = struct {
                            dst: []T,
                            src: []const T,
                            fn body(c: @This(), lo: usize, hi: usize) void {
                                for (c.dst[lo..hi], c.src[lo..hi]) |*o, v| o.* = arch_ops.silu(T, v);
                            }
                        };
                        self.elems(na * d_mid, CtxS{ .dst = gact, .src = gpre }, CtxS.body);
                    }
                    const scores = try cache.agg_scores.get(gpa, na * 4);
                    try self.gemm(cache, Out.of(scores, na, 4), Op.of(gact, na, d_mid), Op.transposeOf(p[l.agg_gate_w2.?..][0 .. 4 * d_mid], 4, d_mid), .zero, p[l.agg_gate_b2.?..][0..4]);
                    const val = try cache.agg_val.get(gpa, na * dh);
                    try self.gemm(cache, Out.of(val, na, dh), Op.of(a_out, na, dh), Op.transposeOf(p[l.agg_val_w.?..][0 .. dh * dh], dh, dh), .zero, p[l.agg_val_b.?..][0..dh]);
                    const alpha = try cache.agg_alpha.get(gpa, na * 4);
                    const smax = try cache.agg_score_max.get(gpa, nm * 4);

                    const Ctx = struct {
                        feat: []T,
                        sum_b: []const T,
                        scores: []const T,
                        alpha: []T,
                        val: []const T,
                        smax: []T,
                        ms: []const u32,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            const head_dim = c.dh / 4;
                            const w = 2 * c.dh;
                            for (lo..hi) |m| {
                                const dst = c.feat[m * w ..][0..w];
                                @memset(dst[0..c.dh], 0);
                                for (dst[c.dh..w], c.sum_b[m * c.dh ..][0..c.dh]) |*o, sv| o.* = sv / 20.0;
                                const lo_a = c.ms[m];
                                const hi_a = c.ms[m + 1];
                                if (lo_a == hi_a) continue;
                                for (0..4) |h| {
                                    var mx: f64 = @floatCast(c.scores[lo_a * 4 + h]);
                                    for (lo_a + 1..hi_a) |i| {
                                        const sv: f64 = @floatCast(c.scores[i * 4 + h]);
                                        if (sv > mx) mx = sv;
                                    }
                                    c.smax[m * 4 + h] = @floatCast(mx);
                                    var s_exp: f64 = 0;
                                    for (lo_a..hi_a) |i| {
                                        const diff = std.math.clamp(@as(f64, @floatCast(c.scores[i * 4 + h])) - mx, -20.0, 20.0);
                                        const e = @exp(diff);
                                        c.alpha[i * 4 + h] = @floatCast(e);
                                        s_exp += e;
                                    }
                                    const inv_e = 1.0 / @max(s_exp, 1e-8);
                                    for (lo_a..hi_a) |i| {
                                        const wt = @as(f64, @floatCast(c.alpha[i * 4 + h])) * inv_e;
                                        c.alpha[i * 4 + h] = @floatCast(wt);
                                        const p_dst = dst[h * head_dim ..][0..head_dim];
                                        const v_src = c.val[i * c.dh + h * head_dim ..][0..head_dim];
                                        for (p_dst, v_src) |*o, vv| o.* += @floatCast(@as(f64, @floatCast(vv)) * wt);
                                    }
                                }
                            }
                        }
                    };
                    self.rows(nm, Ctx{ .feat = feat, .sum_b = sum_buf, .scores = scores, .alpha = alpha, .val = val, .smax = smax, .ms = g.mol_start, .dh = dh }, Ctx.body);
                },
                .gem_sum => {
                    const pl = p[l.agg_p_logit.?..][0..dh];
                    const sp = try cache.agg_gem_sp.get(gpa, na * dh);
                    const msp = try cache.agg_gem_msp.get(gpa, nm * dh);
                    const gem_out = try cache.agg_gem_out.get(gpa, nm * dh);
                    const Ctx = struct {
                        feat: []T,
                        a_out: []const T,
                        sum_b: []const T,
                        pl: []const T,
                        sp: []T,
                        msp: []T,
                        gem_out: []T,
                        ms: []const u32,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            const w = 2 * c.dh;
                            for (lo..hi) |m| {
                                const lo_a = c.ms[m];
                                const hi_a = c.ms[m + 1];
                                const cnt: f64 = @floatFromInt(@max(hi_a - lo_a, 1));
                                const dst = c.feat[m * w ..][0..w];
                                for (dst[c.dh..w], c.sum_b[m * c.dh ..][0..c.dh]) |*o, sv| o.* = sv / 20.0;
                                for (0..c.dh) |j| {
                                    const sig = 1.0 / (1.0 + @exp(-@as(f64, @floatCast(c.pl[j]))));
                                    const pv = 1.0 + 4.0 * sig;
                                    const inv_p = 1.0 / pv;
                                    var sum_sp: f64 = 0;
                                    for (lo_a..hi_a) |i| {
                                        const hv: f64 = @floatCast(c.a_out[i * c.dh + j]);
                                        const sgn: f64 = if (hv > 0) 1.0 else if (hv < 0) -1.0 else 0.0;
                                        const sv = sgn * std.math.pow(f64, @abs(hv) + 1e-4, pv);
                                        c.sp[i * c.dh + j] = @floatCast(sv);
                                        sum_sp += sv;
                                    }
                                    const msv = sum_sp / cnt;
                                    c.msp[m * c.dh + j] = @floatCast(msv);
                                    const msgn: f64 = if (msv > 0) 1.0 else if (msv < 0) -1.0 else 0.0;
                                    const gv = msgn * std.math.pow(f64, @abs(msv) + 1e-6, inv_p);
                                    c.gem_out[m * c.dh + j] = @floatCast(gv);
                                    dst[j] = @floatCast(gv);
                                }
                            }
                        }
                    };
                    self.rows(nm, Ctx{ .feat = feat, .a_out = a_out, .sum_b = sum_buf, .pl = pl, .sp = sp, .msp = msp, .gem_out = gem_out, .ms = g.mol_start, .dh = dh }, Ctx.body);
                },
                else => unreachable,
            }

            const proj_in = mult * dh;
            try self.gemm(cache, Out.of(gm, nm, dh), Op.of(feat, nm, proj_in), Op.transposeOf(p[l.agg_proj_w.?..][0 .. dh * proj_in], dh, proj_in), .zero, p[l.agg_proj_b.?..][0..dh]);
        }

        fn learnedAggBackward(self: *const Self, p: []const T, grad: []T, g: Graph, cache: *Cache(T), dg: []const T, d_ao: []T) !T {
            const a = self.arch;
            const l = self.layout;
            const gpa = cache.gpa;
            const nm = g.n_mols;
            const na = g.n_atoms;
            const dh = a.d_h;
            const mult = a.aggregation.pnaFeatMult();
            const proj_in = mult * dh;

            const feat = cache.agg_feat.data[0 .. nm * proj_in];
            try self.gemmB(cache, Out.of(grad[l.agg_proj_w.?..][0 .. dh * proj_in], dh, proj_in), Op.transposeOf(dg, nm, dh), Op.of(feat, nm, proj_in), .zero, null);
            self.colSum(grad[l.agg_proj_b.?..][0..dh], dg, nm, dh);

            const d_feat = try cache.d_agg_feat.get(gpa, nm * proj_in);
            try self.gemmB(cache, Out.of(d_feat, nm, proj_in), Op.of(dg, nm, dh), Op.of(p[l.agg_proj_w.?..][0 .. dh * proj_in], dh, proj_in), .zero, null);

            switch (a.aggregation) {
                .mean_sum => {
                    const Ctx = struct {
                        d_ao: []T,
                        df: []const T,
                        ms: []const u32,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            const w = 2 * c.dh;
                            for (lo..hi) |m| {
                                const cnt: f64 = @floatFromInt(@max(c.ms[m + 1] - c.ms[m], 1));
                                const dm = c.df[m * w ..][0..c.dh];
                                const ds = c.df[m * w + c.dh ..][0..c.dh];
                                for (c.ms[m]..c.ms[m + 1]) |i| {
                                    const o = c.d_ao[i * c.dh ..][0..c.dh];
                                    for (o, dm, ds) |*dst, um, us| dst.* = @floatCast(@as(f64, @floatCast(um)) / cnt + @as(f64, @floatCast(us)) / 20.0);
                                }
                            }
                        }
                    };
                    self.rows(nm, Ctx{ .d_ao = d_ao, .df = d_feat, .ms = g.mol_start, .dh = dh }, Ctx.body);
                },
                .pna_sum => {
                    const Ctx = struct {
                        d_ao: []T,
                        a_out: []const T,
                        df: []const T,
                        mean_b: []const T,
                        max_b: []const T,
                        sd_b: []const T,
                        ms: []const u32,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            const w = 4 * c.dh;
                            for (lo..hi) |m| {
                                const lo_a = c.ms[m];
                                const hi_a = c.ms[m + 1];
                                const cnt: f64 = @floatFromInt(@max(hi_a - lo_a, 1));
                                const dm = c.df[m * w ..][0..c.dh];
                                const ds = c.df[m * w + c.dh ..][0..c.dh];
                                const dmx = c.df[m * w + 2 * c.dh ..][0..c.dh];
                                const dsd = c.df[m * w + 3 * c.dh ..][0..c.dh];
                                const m_row = c.mean_b[m * c.dh ..][0..c.dh];
                                const mx_row = c.max_b[m * c.dh ..][0..c.dh];
                                const sd_row = c.sd_b[m * c.dh ..][0..c.dh];
                                for (0..c.dh) |j| {
                                    var ties: usize = 0;
                                    for (lo_a..hi_a) |i| {
                                        if (c.a_out[i * c.dh + j] == mx_row[j]) ties += 1;
                                    }
                                    const mx_g: f64 = if (ties > 0) @as(f64, @floatCast(dmx[j])) / @as(f64, @floatFromInt(ties)) else 0;
                                    const base: f64 = @as(f64, @floatCast(dm[j])) / cnt + @as(f64, @floatCast(ds[j])) / 20.0;
                                    const sd_coef: f64 = @as(f64, @floatCast(dsd[j])) / (cnt * @as(f64, @floatCast(sd_row[j])));
                                    const mu: f64 = @floatCast(m_row[j]);
                                    for (lo_a..hi_a) |i| {
                                        const hv: f64 = @floatCast(c.a_out[i * c.dh + j]);
                                        const tie_part: f64 = if (c.a_out[i * c.dh + j] == mx_row[j]) mx_g else 0;
                                        c.d_ao[i * c.dh + j] = @floatCast(base + tie_part + sd_coef * (hv - mu));
                                    }
                                }
                            }
                        }
                    };
                    self.rows(nm, Ctx{
                        .d_ao = d_ao,
                        .a_out = cache.a_out.data[0 .. na * dh],
                        .df = d_feat,
                        .mean_b = cache.agg_mean.data[0 .. nm * dh],
                        .max_b = cache.agg_max.data[0 .. nm * dh],
                        .sd_b = cache.agg_sd.data[0 .. nm * dh],
                        .ms = g.mol_start,
                        .dh = dh,
                    }, Ctx.body);
                },
                .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced => {
                    const d_mn_tot = try cache.d_agg_mn.get(gpa, nm * dh);
                    const d_mxn = try cache.d_agg_max.get(gpa, nm * dh);
                    const d_sdn = try cache.d_agg_sd.get(gpa, nm * dh);
                    const d_sum = try cache.d_agg_sum.get(gpa, nm * dh);
                    const d_lns_tmp: []T = if (a.aggregation == .pna_dual_balanced) try cache.d_agg_ln_sum_in.get(gpa, nm * dh) else &.{};
                    const sum_buf = cache.agg_sum.data[0 .. nm * dh];
                    {
                        const Ctx = struct {
                            df: []const T,
                            dmn: []T,
                            dmx: []T,
                            dsd: []T,
                            dsum: []T,
                            dlns: []T,
                            sbuf: []const T,
                            ms: []const u32,
                            agg: Aggregation,
                            mult: usize,
                            dh: usize,
                            fn body(c: @This(), lo: usize, hi: usize) void {
                                const inv_log26: f64 = 1.0 / @log(26.0);
                                const inv_asinh1: f64 = 1.0 / std.math.asinh(@as(f64, 1.0));
                                const w = c.mult * c.dh;
                                for (lo..hi) |m| {
                                    const cnt: f64 = @floatFromInt(@max(c.ms[m + 1] - c.ms[m], 1));
                                    const log_scale: f64 = std.math.log1p(cnt) * inv_log26;
                                    const f_row = c.df[m * w ..][0..w];
                                    const off_mx = if (c.agg == .pna_log) 2 * c.dh else 3 * c.dh;
                                    for (0..c.dh) |j| {
                                        c.dmn[m * c.dh + j] = @floatCast(@as(f64, @floatCast(f_row[j])) + @as(f64, @floatCast(f_row[c.dh + j])) * log_scale);
                                        c.dmx[m * c.dh + j] = f_row[off_mx + j];
                                        c.dsd[m * c.dh + j] = f_row[off_mx + c.dh + j];
                                    }
                                    switch (c.agg) {
                                        .pna_log => @memset(c.dsum[m * c.dh ..][0..c.dh], 0),
                                        .pna_dual => {
                                            for (c.dsum[m * c.dh ..][0..c.dh], f_row[2 * c.dh .. 3 * c.dh]) |*o, v| o.* = v / 20.0;
                                        },
                                        .pna_dual_smooth => {
                                            for (c.dsum[m * c.dh ..][0..c.dh], f_row[2 * c.dh .. 3 * c.dh], c.sbuf[m * c.dh ..][0..c.dh]) |*o, dv, sv| {
                                                const u = @as(f64, @floatCast(sv)) / 40.0;
                                                o.* = @floatCast(@as(f64, @floatCast(dv)) / (20.0 * @sqrt(1.0 + u * u)));
                                            }
                                        },
                                        .pna_dual_balanced => {
                                            const asinh_scale: f64 = std.math.asinh(cnt / 25.0) * inv_asinh1;
                                            for (c.dlns[m * c.dh ..][0..c.dh], f_row[2 * c.dh .. 3 * c.dh]) |*o, dv| {
                                                o.* = @floatCast(@as(f64, @floatCast(dv)) * 0.5 * asinh_scale);
                                            }
                                        },
                                        else => unreachable,
                                    }
                                }
                            }
                        };
                        self.rows(nm, Ctx{
                            .df = d_feat,
                            .dmn = d_mn_tot,
                            .dmx = d_mxn,
                            .dsd = d_sdn,
                            .dsum = d_sum,
                            .dlns = d_lns_tmp,
                            .sbuf = sum_buf,
                            .ms = g.mol_start,
                            .agg = a.aggregation,
                            .mult = mult,
                            .dh = dh,
                        }, Ctx.body);
                    }

                    const d_mean = try cache.d_agg_mean.get(gpa, nm * dh);
                    try self.layerNormBwdNet(cache, d_mn_tot, cache.agg_mean.data[0 .. nm * dh], p[l.agg_ln_mean_w.?..][0..dh], cache.agg_ln_mean_r.data[0..nm], cache.agg_ln_mean_std.data[0..nm], d_mean, grad[l.agg_ln_mean_w.?..][0..dh], grad[l.agg_ln_mean_b.?..][0..dh], nm, dh);

                    const d_mx = try cache.d_mv.get(gpa, nm * dh);
                    try self.layerNormBwdNet(cache, d_mxn, cache.agg_max.data[0 .. nm * dh], p[l.agg_ln_max_w.?..][0..dh], cache.agg_ln_max_r.data[0..nm], cache.agg_ln_max_std.data[0..nm], d_mx, grad[l.agg_ln_max_w.?..][0..dh], grad[l.agg_ln_max_b.?..][0..dh], nm, dh);

                    const d_sd = try cache.d_vn_in.get(gpa, nm * dh);
                    try self.layerNormBwdNet(cache, d_sdn, cache.agg_sd.data[0 .. nm * dh], p[l.agg_ln_std_w.?..][0..dh], cache.agg_ln_std_r.data[0..nm], cache.agg_ln_std_std.data[0..nm], d_sd, grad[l.agg_ln_std_w.?..][0..dh], grad[l.agg_ln_std_b.?..][0..dh], nm, dh);

                    if (a.aggregation == .pna_dual_balanced) {
                        const d_asinh = try cache.d_vn_norm.get(gpa, nm * dh);
                        try self.layerNormBwdNet(cache, d_lns_tmp, cache.agg_ln_sum_in.data[0 .. nm * dh], p[l.agg_ln_sum_w.?..][0..dh], cache.agg_ln_sum_r.data[0..nm], cache.agg_ln_sum_std.data[0..nm], d_asinh, grad[l.agg_ln_sum_w.?..][0..dh], grad[l.agg_ln_sum_b.?..][0..dh], nm, dh);
                        for (d_sum, d_asinh, sum_buf) |*o, da, sv| {
                            const u = @as(f64, @floatCast(sv)) / 40.0;
                            o.* = @floatCast(@as(f64, @floatCast(da)) / (40.0 * @sqrt(1.0 + u * u)));
                        }
                    }

                    const CtxCombine = struct {
                        d_ao: []T,
                        a_out: []const T,
                        mean_b: []const T,
                        max_b: []const T,
                        sd_b: []const T,
                        d_mean: []const T,
                        d_sum: []const T,
                        d_mx: []const T,
                        d_sd: []const T,
                        ms: []const u32,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            for (lo..hi) |m| {
                                const lo_a = c.ms[m];
                                const hi_a = c.ms[m + 1];
                                const cnt: f64 = @floatFromInt(@max(hi_a - lo_a, 1));
                                const dm = c.d_mean[m * c.dh ..][0..c.dh];
                                const ds = c.d_sum[m * c.dh ..][0..c.dh];
                                const dmx = c.d_mx[m * c.dh ..][0..c.dh];
                                const dsd = c.d_sd[m * c.dh ..][0..c.dh];
                                const m_row = c.mean_b[m * c.dh ..][0..c.dh];
                                const mx_row = c.max_b[m * c.dh ..][0..c.dh];
                                const sd_row = c.sd_b[m * c.dh ..][0..c.dh];
                                for (0..c.dh) |j| {
                                    var ties: usize = 0;
                                    for (lo_a..hi_a) |i| {
                                        if (c.a_out[i * c.dh + j] == mx_row[j]) ties += 1;
                                    }
                                    const mx_g: f64 = if (ties > 0) @as(f64, @floatCast(dmx[j])) / @as(f64, @floatFromInt(ties)) else 0;
                                    const base: f64 = @as(f64, @floatCast(dm[j])) / cnt + @as(f64, @floatCast(ds[j]));
                                    const sd_coef: f64 = @as(f64, @floatCast(dsd[j])) / (cnt * @as(f64, @floatCast(sd_row[j])));
                                    const mu: f64 = @floatCast(m_row[j]);
                                    for (lo_a..hi_a) |i| {
                                        const hv: f64 = @floatCast(c.a_out[i * c.dh + j]);
                                        const tie_part: f64 = if (c.a_out[i * c.dh + j] == mx_row[j]) mx_g else 0;
                                        c.d_ao[i * c.dh + j] = @floatCast(base + tie_part + sd_coef * (hv - mu));
                                    }
                                }
                            }
                        }
                    };
                    self.rows(nm, CtxCombine{
                        .d_ao = d_ao,
                        .a_out = cache.a_out.data[0 .. na * dh],
                        .mean_b = cache.agg_mean.data[0 .. nm * dh],
                        .max_b = cache.agg_max.data[0 .. nm * dh],
                        .sd_b = cache.agg_sd.data[0 .. nm * dh],
                        .d_mean = d_mean,
                        .d_sum = d_sum,
                        .d_mx = d_mx,
                        .d_sd = d_sd,
                        .ms = g.mol_start,
                        .dh = dh,
                    }, CtxCombine.body);
                },
                .gated_attn_sum => {
                    const d_mid = dh / 2;
                    const alpha = cache.agg_alpha.data[0 .. na * 4];
                    const scores = cache.agg_scores.data[0 .. na * 4];
                    const smax = cache.agg_score_max.data[0 .. nm * 4];
                    const val = cache.agg_val.data[0 .. na * dh];
                    const d_val = try cache.d_agg_val.get(gpa, na * dh);
                    const d_scores = try cache.d_agg_scores.get(gpa, na * 4);
                    {
                        const Ctx = struct {
                            df: []const T,
                            alpha: []const T,
                            scores: []const T,
                            smax: []const T,
                            val: []const T,
                            d_val: []T,
                            d_scores: []T,
                            ms: []const u32,
                            dh: usize,
                            fn body(c: @This(), lo: usize, hi: usize) void {
                                const head_dim = c.dh / 4;
                                const w = 2 * c.dh;
                                for (lo..hi) |m| {
                                    const lo_a = c.ms[m];
                                    const hi_a = c.ms[m + 1];
                                    if (lo_a == hi_a) continue;
                                    const dp = c.df[m * w ..][0..c.dh];
                                    for (0..4) |h| {
                                        var dot: f64 = 0;
                                        for (lo_a..hi_a) |i| {
                                            const al: f64 = @floatCast(c.alpha[i * 4 + h]);
                                            const d_v = c.d_val[i * c.dh + h * head_dim ..][0..head_dim];
                                            const dp_h = dp[h * head_dim ..][0..head_dim];
                                            const v_row = c.val[i * c.dh + h * head_dim ..][0..head_dim];
                                            var d_al: f64 = 0;
                                            for (d_v, dp_h, v_row) |*dv, p_g, vv| {
                                                dv.* = @floatCast(@as(f64, @floatCast(p_g)) * al);
                                                d_al += @as(f64, @floatCast(p_g)) * @as(f64, @floatCast(vv));
                                            }
                                            dot += al * d_al;
                                            c.d_scores[i * 4 + h] = @floatCast(d_al);
                                        }
                                        const mx: f64 = @floatCast(c.smax[m * 4 + h]);
                                        for (lo_a..hi_a) |i| {
                                            const diff = @as(f64, @floatCast(c.scores[i * 4 + h])) - mx;
                                            if (diff >= -20.0 and diff <= 20.0) {
                                                const al: f64 = @floatCast(c.alpha[i * 4 + h]);
                                                const d_al: f64 = @floatCast(c.d_scores[i * 4 + h]);
                                                c.d_scores[i * 4 + h] = @floatCast(al * (d_al - dot));
                                            } else {
                                                c.d_scores[i * 4 + h] = 0;
                                            }
                                        }
                                    }
                                }
                            }
                        };
                        self.rows(nm, Ctx{ .df = d_feat, .alpha = alpha, .scores = scores, .smax = smax, .val = val, .d_val = d_val, .d_scores = d_scores, .ms = g.mol_start, .dh = dh }, Ctx.body);
                    }
                    const a_out = cache.a_out.data[0 .. na * dh];
                    try self.gemmB(cache, Out.of(grad[l.agg_val_w.?..][0 .. dh * dh], dh, dh), Op.transposeOf(d_val, na, dh), Op.of(a_out, na, dh), .zero, null);
                    self.colSum(grad[l.agg_val_b.?..][0..dh], d_val, na, dh);
                    try self.gemmB(cache, Out.of(d_ao, na, dh), Op.of(d_val, na, dh), Op.of(p[l.agg_val_w.?..][0 .. dh * dh], dh, dh), .zero, null);

                    const gact = cache.agg_gate_act.data[0 .. na * d_mid];
                    try self.gemmB(cache, Out.of(grad[l.agg_gate_w2.?..][0 .. 4 * d_mid], 4, d_mid), Op.transposeOf(d_scores, na, 4), Op.of(gact, na, d_mid), .zero, null);
                    self.colSum(grad[l.agg_gate_b2.?..][0..4], d_scores, na, 4);
                    const d_gate = try cache.d_agg_gate.get(gpa, na * d_mid);
                    try self.gemmB(cache, Out.of(d_gate, na, d_mid), Op.of(d_scores, na, 4), Op.of(p[l.agg_gate_w2.?..][0 .. 4 * d_mid], 4, d_mid), .zero, null);
                    {
                        const CtxSG = struct {
                            dg: []T,
                            pre: []const T,
                            fn body(c: @This(), lo: usize, hi: usize) void {
                                for (c.dg[lo..hi], c.pre[lo..hi]) |*o, x| o.* *= arch_ops.siluGrad(T, x);
                            }
                        };
                        self.elems(na * d_mid, CtxSG{ .dg = d_gate, .pre = cache.agg_gate_pre.data[0 .. na * d_mid] }, CtxSG.body);
                    }
                    try self.gemmB(cache, Out.of(grad[l.agg_gate_w1.?..][0 .. d_mid * dh], d_mid, dh), Op.transposeOf(d_gate, na, d_mid), Op.of(a_out, na, dh), .zero, null);
                    self.colSum(grad[l.agg_gate_b1.?..][0..d_mid], d_gate, na, d_mid);
                    try self.gemmB(cache, Out.of(d_ao, na, dh), Op.of(d_gate, na, d_mid), Op.of(p[l.agg_gate_w1.?..][0 .. d_mid * dh], d_mid, dh), .accumulate, null);

                    const CtxSum = struct {
                        d_ao: []T,
                        df: []const T,
                        ms: []const u32,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            const w = 2 * c.dh;
                            for (lo..hi) |m| {
                                const ds = c.df[m * w + c.dh ..][0..c.dh];
                                for (c.ms[m]..c.ms[m + 1]) |i| {
                                    for (c.d_ao[i * c.dh ..][0..c.dh], ds) |*o, v| o.* += v / 20.0;
                                }
                            }
                        }
                    };
                    self.rows(nm, CtxSum{ .d_ao = d_ao, .df = d_feat, .ms = g.mol_start, .dh = dh }, CtxSum.body);
                },
                .gem_sum => {
                    const pl = p[l.agg_p_logit.?..][0..dh];
                    const n_chunks = @max((nm + row_grain - 1) / row_grain, 1);
                    const parts = try cache.norm_parts.get(gpa, n_chunks * dh);
                    @memset(parts, 0);
                    const Ctx = struct {
                        d_ao: []T,
                        a_out: []const T,
                        df: []const T,
                        pl: []const T,
                        sp: []const T,
                        msp: []const T,
                        gem: []const T,
                        parts: []T,
                        ms: []const u32,
                        dh: usize,
                        fn body(c: @This(), lo: usize, hi: usize) void {
                            const w = 2 * c.dh;
                            const d_pl = c.parts[(lo / row_grain) * c.dh ..][0..c.dh];
                            for (lo..hi) |m| {
                                const lo_a = c.ms[m];
                                const hi_a = c.ms[m + 1];
                                const cnt: f64 = @floatFromInt(@max(hi_a - lo_a, 1));
                                const d_gem = c.df[m * w ..][0..c.dh];
                                const ds = c.df[m * w + c.dh ..][0..c.dh];
                                for (0..c.dh) |j| {
                                    const sig = 1.0 / (1.0 + @exp(-@as(f64, @floatCast(c.pl[j]))));
                                    const pv = 1.0 + 4.0 * sig;
                                    const inv_p = 1.0 / pv;
                                    const dp_logit_scale = 4.0 * sig * (1.0 - sig);
                                    const dgm: f64 = @floatCast(d_gem[j]);
                                    const msv: f64 = @floatCast(c.msp[m * c.dh + j]);
                                    const sm = @abs(msv) + 1e-6;
                                    const gv: f64 = @floatCast(c.gem[m * c.dh + j]);
                                    var dp: f64 = dgm * gv * @log(sm) * (-inv_p * inv_p);
                                    const d_msp: f64 = if (msv == 0) 0 else dgm * inv_p * std.math.pow(f64, sm, inv_p - 1.0);
                                    const d_sp_scale = d_msp / cnt;
                                    const sum_g = @as(f64, @floatCast(ds[j])) / 20.0;
                                    for (lo_a..hi_a) |i| {
                                        const hv: f64 = @floatCast(c.a_out[i * c.dh + j]);
                                        const sa = @abs(hv) + 1e-4;
                                        dp += d_sp_scale * @as(f64, @floatCast(c.sp[i * c.dh + j])) * @log(sa);
                                        const d_h = if (hv != 0) d_sp_scale * pv * std.math.pow(f64, sa, pv - 1.0) else 0;
                                        c.d_ao[i * c.dh + j] = @floatCast(sum_g + d_h);
                                    }
                                    d_pl[j] += @floatCast(dp * dp_logit_scale);
                                }
                            }
                        }
                    };
                    self.rows(nm, Ctx{
                        .d_ao = d_ao,
                        .a_out = cache.a_out.data[0 .. na * dh],
                        .df = d_feat,
                        .pl = pl,
                        .sp = cache.agg_gem_sp.data[0 .. na * dh],
                        .msp = cache.agg_gem_msp.data[0 .. nm * dh],
                        .gem = cache.agg_gem_out.data[0 .. nm * dh],
                        .parts = parts,
                        .ms = g.mol_start,
                        .dh = dh,
                    }, Ctx.body);
                    const g_pl = grad[l.agg_p_logit.?..][0..dh];
                    for (0..n_chunks) |c| {
                        for (g_pl, parts[c * dh ..][0..dh]) |*o, v| o.* += v;
                    }
                },
                else => unreachable,
            }
            return 0;
        }

        /// `d` (gradient of the activation's dropped output) becomes the
        /// gradient of its input, in place. Returns the PReLU weight's
        /// share: summed per fixed chunk, then over the chunks in order.
        fn actBackward(self: *const Self, p: []const T, cache: *Cache(T), d: []T, pre: []const T, post: []const T, mask: ?[]const T) !T {
            return self.actBackwardInto(p, cache, d, pre, post, mask, null);
        }

        /// `actBackward`, then `acc = d + acc` when `acc` is given (the
        /// residual's gradient, in the same pass).
        fn actBackwardInto(self: *const Self, p: []const T, cache: *Cache(T), d: []T, pre: []const T, post: []const T, mask: ?[]const T, acc: ?[]T) !T {
            const is_prelu = self.arch.activation == .prelu;
            const n_chunks = (d.len + elem_grain - 1) / elem_grain;
            const parts: []T = if (is_prelu) try cache.prelu_parts.get(cache.gpa, n_chunks) else &.{};
            const Ctx = struct {
                tag: ActTag,
                q: T,
                d: []T,
                pre: []const T,
                post: []const T,
                mask: ?[]const T,
                parts: []T,
                acc: ?[]T,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    defer if (c.acc) |a| for (a[lo..hi], c.d[lo..hi]) |*o, v| {
                        o.* = v + o.*;
                    };
                    if (c.mask) |m| for (c.d[lo..hi], m[lo..hi]) |*g, f| {
                        g.* = g.* * f;
                    };
                    if (c.parts.len > 0) {
                        var s: T = 0;
                        for (c.d[lo..hi], c.pre[lo..hi]) |g, x| {
                            if (!(x > 0)) s += x * g;
                        }
                        c.parts[lo / elem_grain] = s;
                    }
                    switch (c.tag) {
                        inline else => |tag| {
                            if (c.mask != null and (tag == .elu or tag == .tanh)) {
                                // The output before dropout.
                                for (c.d[lo..hi], c.pre[lo..hi]) |*g, x| {
                                    g.* = g.* * gradOf(tag, c.q, x, actOf(tag, c.q, x));
                                }
                            } else {
                                for (c.d[lo..hi], c.pre[lo..hi], c.post[lo..hi]) |*g, x, y| {
                                    g.* = g.* * gradOf(tag, c.q, x, y);
                                }
                            }
                        },
                    }
                }
            };
            self.elems(d.len, Ctx{ .tag = self.arch.activation, .q = self.actParam(p), .d = d, .pre = pre, .post = post, .mask = mask, .parts = parts, .acc = acc }, Ctx.body);
            var s: T = 0;
            for (parts) |x| s += x;
            return s;
        }

        fn batchNormBackward(self: *const Self, p: []const T, grad: []T, cache: *Cache(T), dy: []const T, dx_out: []T, n: usize) void {
            const dh = self.arch.d_h;
            const gamma = p[self.layout.bn_w.?..][0..dh];
            const xhat = cache.bn_xhat.data[0 .. n * dh];
            const inv = cache.bn_inv.data[0..dh];
            const gw = grad[self.layout.bn_w.?..][0..dh];
            const gb = grad[self.layout.bn_b.?..][0..dh];
            const nf: T = @floatFromInt(n);
            for (0..dh) |j| {
                var sw: T = 0;
                var sb: T = 0;
                for (0..n) |i| {
                    sw += dy[i * dh + j] * xhat[i * dh + j];
                    sb += dy[i * dh + j];
                }
                gw[j] = sw;
                gb[j] = sb;
                // dx = gamma * dy; d x_in = inv * (dx - mean(dx) - xhat * mean(dx * xhat))
                const mean_dx = gamma[j] * sb / nf;
                const mean_dxx = gamma[j] * sw / nf;
                for (0..n) |i| {
                    const dxv = gamma[j] * dy[i * dh + j];
                    dx_out[i * dh + j] = inv[j] * (dxv - mean_dx - xhat[i * dh + j] * mean_dxx);
                }
            }
        }

        fn colSum(self: *const Self, out: []T, m: []const T, n: usize, w: usize) void {
            @memset(out, 0);
            self.colSumAdd(out, m, n, w);
        }

        /// `out[j] += sum over rows of m[:, j]`, rows in order.
        fn colSumAdd(self: *const Self, out: []T, m: []const T, n: usize, w: usize) void {
            const Ctx = struct {
                out: []T,
                m: []const T,
                n: usize,
                w: usize,
                fn body(c: @This(), lo: usize, hi: usize) void {
                    // Columns lo..hi; one running sum per column.
                    for (0..c.n) |i| {
                        for (c.out[lo..hi], c.m[i * c.w + lo ..][0 .. hi - lo]) |*o, v| o.* += v;
                    }
                }
            };
            const tasks_grain = 32;
            if (self.team) |t| {
                if (n * w > 1 << 16) return t.ranges(w, tasks_grain, Ctx{ .out = out, .m = m, .n = n, .w = w }, Ctx.body);
            }
            Ctx.body(.{ .out = out, .m = m, .n = n, .w = w }, 0, w);
        }
    };
}

const testing = std.testing;

/// A small random batch: `n_mols` molecules, chains with a ring closure
/// when long enough, random features.
const TestGraph = struct {
    V: []f32,
    E: []f32,
    src: []u32,
    dst: []u32,
    rev: []u32,
    batch: []u32,
    index: GraphIndex = .{},
    n_mols: usize,

    fn init(gpa: Allocator, r: std.Random, sizes: []const usize, d_v: usize, d_e: usize) !TestGraph {
        var V: std.ArrayList(f32) = .empty;
        var E: std.ArrayList(f32) = .empty;
        var src: std.ArrayList(u32) = .empty;
        var dst: std.ArrayList(u32) = .empty;
        var rev: std.ArrayList(u32) = .empty;
        var batch: std.ArrayList(u32) = .empty;
        var base: u32 = 0;
        for (sizes, 0..) |n, m| {
            for (0..n * d_v) |_| try V.append(gpa, if (r.boolean()) 1 else r.float(f32));
            for (0..n) |_| try batch.append(gpa, @intCast(m));
            var bonds: std.ArrayList([2]u32) = .empty;
            defer bonds.deinit(gpa);
            for (1..n) |i| try bonds.append(gpa, .{ @intCast(i - 1), @intCast(i) });
            if (n >= 5) try bonds.append(gpa, .{ 0, @intCast(n - 1) });
            if (n >= 4) try bonds.append(gpa, .{ 1, @intCast(n - 2) });
            for (bonds.items) |b| {
                const e0: u32 = @intCast(src.items.len);
                try src.appendSlice(gpa, &.{ base + b[0], base + b[1] });
                try dst.appendSlice(gpa, &.{ base + b[1], base + b[0] });
                try rev.appendSlice(gpa, &.{ e0 + 1, e0 });
                for (0..2 * d_e) |_| try E.append(gpa, if (r.boolean()) 1 else 0);
            }
            base += @intCast(n);
        }
        var g: TestGraph = .{
            .V = try V.toOwnedSlice(gpa),
            .E = try E.toOwnedSlice(gpa),
            .src = try src.toOwnedSlice(gpa),
            .dst = try dst.toOwnedSlice(gpa),
            .rev = try rev.toOwnedSlice(gpa),
            .batch = try batch.toOwnedSlice(gpa),
            .n_mols = sizes.len,
        };
        try g.index.build(gpa, g.n_mols, g.batch, g.src, g.dst);
        return g;
    }

    fn deinit(self: *TestGraph, gpa: Allocator) void {
        gpa.free(self.V);
        gpa.free(self.E);
        gpa.free(self.src);
        gpa.free(self.dst);
        gpa.free(self.rev);
        gpa.free(self.batch);
        self.index.deinit(gpa);
    }

    fn graph(self: *const TestGraph) Graph {
        return self.index.graph(self.n_mols, self.V, self.E, self.src, self.dst, self.rev);
    }
};

fn gradCheck(arch: Arch, seed: u64) !void {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    var tg = try TestGraph.init(gpa, r, &.{ 3, 6, 1, 5, 2 }, arch.d_v, arch.d_e);
    defer tg.deinit(gpa);
    const g = tg.graph();
    var layout = try Layout.init(gpa, arch);
    defer layout.deinit(gpa);
    const p = try gpa.alloc(f64, layout.total);
    defer gpa.free(p);
    for (p) |*x| x.* = (r.float(f64) - 0.5) * 0.8;
    if (layout.prelu) |o| p[o] = 0.3;
    if (layout.bn_w) |o| for (p[o..][0..arch.d_h]) |*x| {
        x.* = 0.5 + r.float(f64);
    };
    const grad = try gpa.alloc(f64, layout.total);
    defer gpa.free(grad);
    var cache = try Cache(f64).init(gpa, arch, 1);
    defer cache.deinit();
    const net: Net(f64) = .{ .arch = arch, .layout = layout, .team = null };
    const bn_mean = try gpa.alloc(f64, arch.d_h);
    defer gpa.free(bn_mean);
    const bn_var = try gpa.alloc(f64, arch.d_h);
    defer gpa.free(bn_var);
    @memset(bn_mean, 0);
    @memset(bn_var, 1);
    var bn: BnState(f64) = .{ .mean = bn_mean, .variance = bn_var };
    const opt: Net(f64).Options = .{ .mode = .train, .dropout = if (arch.dropout > 0) rng.Dropout.init(7).at(3, 0) else null };
    const n_out = g.n_mols * arch.nOut();
    const weights = try gpa.alloc(f64, n_out);
    defer gpa.free(weights);
    for (weights) |*x| x.* = r.float(f64) - 0.5;
    const Loss = struct {
        fn f(out: []const f64, w: []const f64) f64 {
            // A non-linear function of the outputs: sum w * out + 0.1 * out^2.
            var s: f64 = 0;
            for (out, w) |o, ww| s += ww * o + 0.1 * o * o;
            return s;
        }
    };
    const out = try net.forward(p, &bn, g, &cache, opt);
    const d_out = try gpa.alloc(f64, n_out);
    defer gpa.free(d_out);
    for (d_out, out, weights) |*d, o, w| d.* = w + 0.2 * o;
    try net.backward(p, grad, g, &cache, d_out, opt);
    // Central differences on a sample of parameters.
    var checked: usize = 0;
    var worst: f64 = 0;
    var i: usize = 0;
    while (i < layout.total) : (i += 1) {
        const old = p[i];
        const h = 1e-6;
        p[i] = old + h;
        const lp = Loss.f(try net.forward(p, &bn, g, &cache, opt), weights);
        p[i] = old - h;
        const lm = Loss.f(try net.forward(p, &bn, g, &cache, opt), weights);
        p[i] = old;
        const num = (lp - lm) / (2 * h);
        const err = @abs(num - grad[i]) / @max(1e-3, @abs(num) + @abs(grad[i]));
        worst = @max(worst, err);
        if (err > 1e-5) {
            std.debug.print("param {d}: numeric {e} analytic {e}\n", .{ i, num, grad[i] });
            return error.GradientMismatch;
        }
        checked += 1;
    }
    try testing.expectEqual(layout.total, checked);
}

test "gradients of the network match finite differences" {
    const base: Arch = .{ .d_v = 5, .d_e = 3, .d_h = 7, .depth = 3, .ffn_hidden = &.{6}, .task = .regression, .n_tasks = 2 };
    try gradCheck(base, 1);
    var a = base;
    a.depth = 1;
    try gradCheck(a, 2);
    a = base;
    a.message_bias = true;
    a.undirected = true;
    a.depth = 4;
    try gradCheck(a, 3);
    a = base;
    a.aggregation = .mean;
    a.ffn_hidden = &.{ 6, 4 };
    try gradCheck(a, 4);
    a = base;
    a.aggregation = .sum;
    a.ffn_hidden = &.{};
    try gradCheck(a, 5);
    a = base;
    a.batch_norm = true;
    try gradCheck(a, 6);
    a = base;
    a.dropout = 0.3;
    a.ffn_hidden = &.{ 6, 5 };
    try gradCheck(a, 7);
    inline for (.{ Activation{ .leaky_relu = 0.01 }, Activation{ .elu = 1.0 }, Activation.tanh, Activation.prelu, Activation.silu, Activation.gelu }) |act| {
        a = base;
        a.activation = act;
        a.dropout = 0.2;
        a.ffn_hidden = &.{ 6, 5 };
        try gradCheck(a, 8);
    }
    a = base;
    a.task = .multiclass;
    a.n_classes = 3;
    try gradCheck(a, 9);
}

test "gradients of baby-chemeleon backbones, readouts, and activations match finite differences" {
    const base: Arch = .{ .d_v = 5, .d_e = 3, .d_h = 8, .depth = 3, .ffn_hidden = &.{6}, .task = .regression, .n_tasks = 2 };
    for ([_]MpType{ .jk_dmpnn, .vn_dmpnn, .modern_dmpnn, .modern_novn }, 0..) |mp, idx| {
        var a = base;
        a.mp_type = mp;
        a.activation = .silu;
        a.aggregation = .pna_log;
        try gradCheck(a, 100 + idx);

        // Depth 1 edge case + GELU
        a.depth = 1;
        a.activation = .gelu;
        a.aggregation = .mean;
        try gradCheck(a, 110 + idx);
    }
    for ([_]Aggregation{
        .mean_sum,
        .pna_sum,
        .pna_log,
        .pna_dual,
        .pna_dual_smooth,
        .pna_dual_balanced,
        .gated_attn_sum,
        .gem_sum,
    }, 0..) |agg, idx| {
        var a = base;
        a.mp_type = .jk_dmpnn;
        a.aggregation = agg;
        a.activation = .silu;
        try gradCheck(a, 200 + idx);
    }
    // ModernDMPNN + pna_dual_balanced + prelu + dropout
    var m = base;
    m.mp_type = .modern_dmpnn;
    m.aggregation = .pna_dual_balanced;
    m.activation = .prelu;
    m.dropout = 0.2;
    try gradCheck(m, 300);
}

test "forward and backward are bit-identical across 1 vs 4 threads on new architectures" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(42);
    const r = prng.random();
    const arch: Arch = .{
        .d_v = 5,
        .d_e = 3,
        .d_h = 8,
        .depth = 3,
        .mp_type = .modern_dmpnn,
        .activation = .gelu,
        .aggregation = .pna_dual_balanced,
        .ffn_hidden = &.{6},
        .task = .regression,
        .n_tasks = 2,
    };
    // >64 molecules and >64 atoms/edges to exercise chunking across worker threads.
    var sizes: [80]usize = undefined;
    for (&sizes, 0..) |*s, i| s.* = 2 + (i % 5);
    var tg = try TestGraph.init(gpa, r, &sizes, arch.d_v, arch.d_e);
    defer tg.deinit(gpa);
    const g = tg.graph();

    var layout = try Layout.init(gpa, arch);
    defer layout.deinit(gpa);
    const p = try gpa.alloc(f32, layout.total);
    defer gpa.free(p);
    initParams(arch, layout, p, 99);

    const g1 = try gpa.alloc(f32, layout.total);
    defer gpa.free(g1);
    const g4 = try gpa.alloc(f32, layout.total);
    defer gpa.free(g4);
    const n_out = g.n_mols * arch.nOut();
    const d_out = try gpa.alloc(f32, n_out);
    defer gpa.free(d_out);
    for (d_out) |*d| d.* = r.float(f32) - 0.5;

    var c1 = try Cache(f32).init(gpa, arch, 1);
    defer c1.deinit();
    const net1: Net(f32) = .{ .arch = arch, .layout = layout, .team = null };
    const out1 = try net1.forward(p, null, g, &c1, .{ .mode = .train });
    try net1.backward(p, g1, g, &c1, d_out, .{ .mode = .train });

    const team = try Team.init(gpa, testing.io, 4);
    defer team.deinit();
    var c4 = try Cache(f32).init(gpa, arch, 4);
    defer c4.deinit();
    const net4: Net(f32) = .{ .arch = arch, .layout = layout, .team = team };
    const out4 = try net4.forward(p, null, g, &c4, .{ .mode = .train });
    try net4.backward(p, g4, g, &c4, d_out, .{ .mode = .train });

    try testing.expectEqualSlices(f32, out1, out4);
    try testing.expectEqualSlices(f32, g1, g4);
}
