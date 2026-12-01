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

/// chemprop's `--activation` choices that zchemprop trains.
pub const Activation = union(enum) {
    relu,
    leaky_relu: f32,
    elu: f32,
    tanh,
    /// `nn.PReLU()`: one learned slope, shared by every place the
    /// activation is used (the CLI passes one module to the message
    /// passing and the FFN).
    prelu,
};

pub const Aggregation = enum { mean, sum, norm };

pub const Task = enum { regression, classification, multiclass };

pub const Arch = struct {
    d_v: usize,
    d_e: usize,
    d_h: usize = 300,
    depth: usize = 3,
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
        var off: usize = 0;
        var l: Layout = undefined;
        const take = struct {
            fn f(o: *usize, n: usize) usize {
                const at = o.*;
                o.* += n;
                return at;
            }
        }.f;
        l.w_i = take(&off, a.d_h * (a.d_v + a.d_e));
        l.b_i = if (a.message_bias) take(&off, a.d_h) else null;
        l.w_h = take(&off, a.d_h * a.d_h);
        l.b_h = if (a.message_bias) take(&off, a.d_h) else null;
        l.w_o = take(&off, a.d_h * (a.d_v + a.d_h));
        l.b_o = take(&off, a.d_h);
        l.prelu = if (a.activation == .prelu) take(&off, 1) else null;
        l.bn_w = if (a.batch_norm) take(&off, a.d_h) else null;
        l.bn_b = if (a.batch_norm) take(&off, a.d_h) else null;
        const n_layers = a.ffn_hidden.len + 1;
        l.ffn_w = try gpa.alloc(usize, n_layers);
        errdefer gpa.free(l.ffn_w);
        l.ffn_b = try gpa.alloc(usize, n_layers);
        errdefer gpa.free(l.ffn_b);
        l.ffn_in = try gpa.alloc(usize, n_layers);
        errdefer gpa.free(l.ffn_in);
        l.ffn_out = try gpa.alloc(usize, n_layers);
        for (0..n_layers) |k| {
            const in = if (k == 0) a.d_h else a.ffn_hidden[k - 1];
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
    const dv_de = a.d_v + a.d_e;
    rng.linearInit(&g, params[l.w_i..][0 .. a.d_h * dv_de], if (l.b_i) |o| params[o..][0..a.d_h] else null, dv_de);
    rng.linearInit(&g, params[l.w_h..][0 .. a.d_h * a.d_h], if (l.b_h) |o| params[o..][0..a.d_h] else null, a.d_h);
    rng.linearInit(&g, params[l.w_o..][0 .. a.d_h * (a.d_v + a.d_h)], params[l.b_o..][0..a.d_h], a.d_v + a.d_h);
    if (l.prelu) |o| params[o] = 0.25;
    if (l.bn_w) |o| @memset(params[o..][0..a.d_h], 1);
    if (l.bn_b) |o| @memset(params[o..][0..a.d_h], 0);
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
};

/// Builds the index lists of a `Graph` from a batch's edge arrays.
pub const GraphIndex = struct {
    mol_start: std.ArrayList(u32) = .empty,
    in_start: std.ArrayList(u32) = .empty,
    in_list: std.ArrayList(u32) = .empty,
    out_start: std.ArrayList(u32) = .empty,
    out_list: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *GraphIndex, gpa: Allocator) void {
        self.mol_start.deinit(gpa);
        self.in_start.deinit(gpa);
        self.in_list.deinit(gpa);
        self.out_start.deinit(gpa);
        self.out_list.deinit(gpa);
    }

    /// `batch[a]` is the molecule of atom `a` (non-decreasing).
    pub fn build(self: *GraphIndex, gpa: Allocator, n_mols: usize, batch: []const u32, src: []const u32, dst: []const u32) !void {
        const n_atoms = batch.len;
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
            };
            errdefer self.deinit();
            inline for (.{ "h_in", "msg", "z", "h", "drop_h" }) |f| {
                @field(self, f) = try gpa.alloc(Buf(T), a.depth);
                for (@field(self, f)) |*b| b.* = .{};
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
                .relu, .tanh => 0,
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
            };
        }

        /// d act / d x from the input `x` and the output `y`.
        inline fn gradOf(comptime tag: ActTag, q: T, x: T, y: T) T {
            return switch (tag) {
                .relu => if (x > 0) 1 else 0,
                .leaky_relu, .prelu => if (x > 0) 1 else q,
                .elu => if (x > 0) 1 else y + q,
                .tanh => 1 - y * y,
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
                // S = sum of H into each atom; M = S[src] - H[rev].
                const s = try cache.s_atoms.get(gpa, na * dh);
                const msg = try cache.msg[t].get(gpa, ne * dh);
                self.atomSums(msg, s, hin, g.in_start, g.in_list, g.out_start, g.out_list, g.rev, dh);
                // Z = H_0 + W_h(M)
                const z = try cache.z[t].get(gpa, ne * dh);
                try self.gemm(cache, Out.of(z, ne, dh), Op.of(msg, ne, dh), Op.transposeOf(p[l.w_h..][0 .. dh * dh], dh, dh), .zero, if (l.b_h) |o| p[o..][0..dh] else null);
                hcur = try cache.h[t].get(gpa, ne * dh);
                const mask = if (drop) try cache.drop_h[t].get(gpa, ne * dh) else null;
                self.actDropResidual(p, hcur, z, h0, mask, if (drop) dsite.at(0, 1 + t) else null);
            }

            // Readout: M_v = sum of H into each atom; tau(W_o [V | M_v]).
            const cm = try cache.cm.get(gpa, na * (a.d_v + dh));
            const s = try cache.s_atoms.get(gpa, na * dh);
            self.gatherSum(s, hcur, g.in_start, g.in_list, dh);
            {
                const Ctx = struct {
                    cm: []T,
                    s: []const T,
                    V: []const f32,
                    dv: usize,
                    dh: usize,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        const w = c.dv + c.dh;
                        for (lo..hi) |i| {
                            for (c.cm[i * w ..][0..c.dv], c.V[i * c.dv ..][0..c.dv]) |*o, v| o.* = @floatCast(v);
                            @memcpy(c.cm[i * w + c.dv ..][0..c.dh], c.s[i * c.dh ..][0..c.dh]);
                        }
                    }
                };
                self.rows(na, Ctx{ .cm = cm, .s = s, .V = g.V, .dv = a.d_v, .dh = dh }, Ctx.body);
            }
            const a_pre = try cache.a_pre.get(gpa, na * dh);
            try self.gemm(cache, Out.of(a_pre, na, dh), Op.of(cm, na, a.d_v + dh), Op.transposeOf(p[l.w_o..][0 .. dh * (a.d_v + dh)], dh, a.d_v + dh), .zero, p[l.b_o..][0..dh]);
            const a_out = try cache.a_out.get(gpa, na * dh);
            const amask = if (drop) try cache.drop_a.get(gpa, na * dh) else null;
            self.actDrop(p, a_out, a_pre, amask, if (drop) dsite.at(0, 100) else null);

            // Aggregation.
            const gm = try cache.g.get(gpa, nm * dh);
            self.aggregate(gm, a_out, g.mol_start, dh);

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
            {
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
                                }
                            }
                        }
                    }
                };
                self.rows(nm, Ctx{ .out = d_ao, .dg = dg, .ms = g.mol_start, .dh = dh, .agg = a.aggregation, .norm = @floatCast(a.aggregation_norm) }, Ctx.body);
            }
            // Readout activation and dropout.
            prelu_grad += try self.actBackward(p, cache, d_ao, cache.a_pre.data[0 .. na * dh], cache.a_out.data[0 .. na * dh], if (drop) cache.drop_a.data[0 .. na * dh] else null);
            const cm = cache.cm.data[0 .. na * (a.d_v + dh)];
            try self.gemmB(cache, Out.of(grad[l.w_o..][0 .. dh * (a.d_v + dh)], dh, a.d_v + dh), Op.transposeOf(d_ao, na, dh), Op.of(cm, na, a.d_v + dh), .zero, null);
            self.colSum(grad[l.b_o..][0..dh], d_ao, na, dh);
            // d M_v = d A_pre * W_o[:, d_v:]
            const d_mv = try cache.d_mv.get(gpa, na * dh);
            const wo_m: Op = .{ .data = p[l.w_o + a.d_v ..], .rows = dh, .cols = dh, .ld = a.d_v + dh };
            try self.gemmB(cache, Out.of(d_mv, na, dh), Op.of(d_ao, na, dh), wo_m, .zero, null);
            // d H (final) [e] = d M_v[dst e]
            var dh_cur = try cache.d_e1.get(gpa, ne * dh);
            {
                const Ctx = struct {
                    out: []T,
                    src: []const T,
                    idx: []const u32,
                    dh: usize,
                    fn body(c: @This(), lo: usize, hi: usize) void {
                        for (lo..hi) |e| @memcpy(c.out[e * c.dh ..][0..c.dh], c.src[c.idx[e] * c.dh ..][0..c.dh]);
                    }
                };
                self.rows(ne, Ctx{ .out = dh_cur, .src = d_mv, .idx = g.dst, .dh = dh }, Ctx.body);
            }
            const d_h0 = try cache.d_h0.get(gpa, ne * dh);
            @memset(d_h0, 0);
            const h0 = cache.h0.data[0 .. ne * dh];
            var t = a.depth;
            while (t > 1) {
                t -= 1;
                // Through dropout and tau: d Z.
                const z = cache.z[t].data[0 .. ne * dh];
                const hpost = cache.h[t].data[0 .. ne * dh];
                prelu_grad += try self.actBackwardInto(p, cache, dh_cur, z, hpost, if (drop) cache.drop_h[t].data[0 .. ne * dh] else null, d_h0);
                const dz = dh_cur;
                const msg = cache.msg[t].data[0 .. ne * dh];
                try self.gemmB(cache, Out.of(grad[l.w_h..][0 .. dh * dh], dh, dh), Op.transposeOf(dz, ne, dh), Op.of(msg, ne, dh), .accumulate, null);
                if (l.b_h) |o| self.colSumAdd(grad[o..][0..dh], dz, ne, dh);
                // d M = d Z W_h
                const dm = if (dh_cur.ptr == cache.d_e1.data.ptr) try cache.d_e2.get(gpa, ne * dh) else try cache.d_e1.get(gpa, ne * dh);
                try self.gemmB(cache, Out.of(dm, ne, dh), Op.of(dz, ne, dh), Op.of(p[l.w_h..][0 .. dh * dh], dh, dh), .zero, null);
                // d S[a] = sum of d M over the edges out of a; d H_in[e] =
                // d S[dst e] - d M[rev e] (dz is free now: d H_in goes there).
                const ds = try cache.d_atoms.get(gpa, na * dh);
                const dhin = dz;
                self.atomSums(dhin, ds, dm, g.out_start, g.out_list, g.in_start, g.in_list, g.rev, dh);
                if (a.undirected) {
                    // H_in = (H + H[rev]) / 2: d H = (d H_in + d H_in[rev]) / 2.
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
            // The first activation (no dropout): H = tau(H_0).
            prelu_grad += try self.actBackwardInto(p, cache, dh_cur, h0, cache.h[0].data[0 .. ne * dh], null, d_h0);
            const x = cache.x.data[0 .. ne * dvde];
            try self.gemmB(cache, Out.of(grad[l.w_i..][0 .. dh * dvde], dh, dvde), Op.transposeOf(d_h0, ne, dh), Op.of(x, ne, dvde), .zero, null);
            if (l.b_i) |o| self.colSum(grad[o..][0..dh], d_h0, ne, dh);
            if (l.prelu) |o| grad[o] = prelu_grad;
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
    inline for (.{ Activation{ .leaky_relu = 0.01 }, Activation{ .elu = 1.0 }, Activation.tanh, Activation.prelu }) |act| {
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
