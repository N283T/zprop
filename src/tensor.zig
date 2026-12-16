//! Dense row-major f32 matrices and the primitives of the forward pass.
//!
//! Every operation is a plain function of explicit inputs and outputs (no
//! autograd, no hidden state). The matrix products are `gemm.zig`'s, the
//! same as training's (`net.zig`), so a model gives the same bits in
//! training's evaluation and in `predict`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const gemm = @import("gemm.zig");
const arch_ops = @import("arch_ops.zig");

/// A row-major view: `data.len == rows * cols`. Does not own its memory.
pub const Matrix = struct {
    rows: usize,
    cols: usize,
    data: []f32,

    pub fn init(data: []f32, rows: usize, cols: usize) Matrix {
        std.debug.assert(data.len == rows * cols);
        return .{ .rows = rows, .cols = cols, .data = data };
    }

    pub fn row(self: Matrix, i: usize) []f32 {
        return self.data[i * self.cols ..][0..self.cols];
    }

    pub fn constRow(self: Matrix, i: usize) []const f32 {
        return self.data[i * self.cols ..][0..self.cols];
    }
};

/// Growable storage reused across batches: `matrix` returns a view of the
/// requested shape, reallocating only when it needs more room.
pub const Buffer = struct {
    data: []f32 = &.{},

    pub fn matrix(self: *Buffer, gpa: Allocator, rows: usize, cols: usize) Allocator.Error!Matrix {
        const n = std.math.mul(usize, rows, cols) catch return error.OutOfMemory;
        if (self.data.len < n) {
            gpa.free(self.data);
            self.data = &.{};
            self.data = try gpa.alloc(f32, n + n / 4);
        }
        return Matrix.init(self.data[0..n], rows, cols);
    }

    pub fn deinit(self: *Buffer, gpa: Allocator) void {
        gpa.free(self.data);
        self.* = .{};
    }
};

/// `c = a * b (+ bias on every row)` for a row-major `a` (`n x k`) and
/// `b` (`k x m`): `gemm.zig`'s product, single-threaded, with a workspace of
/// its own (for tests and one-off products).
pub fn matmul(gpa: Allocator, c: Matrix, a: Matrix, b: Matrix, bias: ?[]const f32) Allocator.Error!void {
    var ws = try gemm.Workspace(f32).init(gpa, 1);
    defer ws.deinit();
    try gemm.gemm(f32, null, &ws, .of(c.data, c.rows, c.cols), .of(a.data, a.rows, a.cols), .of(b.data, b.rows, b.cols), .zero, bias);
}

/// A fully connected layer as torch's `nn.Linear`: `weight` is
/// `out x in`, `y = x * weight^T + bias`.
pub const Linear = struct {
    in_features: usize,
    out_features: usize,
    weight: []f32,
    bias: ?[]f32,

    /// Takes ownership of `weight` and `bias`.
    pub fn init(gpa: Allocator, in_features: usize, out_features: usize, weight: []f32, bias: ?[]f32) Allocator.Error!Linear {
        _ = gpa;
        std.debug.assert(weight.len == in_features * out_features);
        if (bias) |b| std.debug.assert(b.len == out_features);
        return .{ .in_features = in_features, .out_features = out_features, .weight = weight, .bias = bias };
    }

    pub fn deinit(self: *Linear, gpa: Allocator) void {
        gpa.free(self.weight);
        if (self.bias) |b| gpa.free(b);
        self.* = undefined;
    }

    /// `y = x weight^T + bias`, the same product (and bits) as training's.
    pub fn forward(self: *const Linear, ws: *gemm.Workspace(f32), y: Matrix, x: Matrix) Allocator.Error!void {
        std.debug.assert(x.cols == self.in_features and y.cols == self.out_features);
        try gemm.gemm(f32, null, ws, .of(y.data, y.rows, y.cols), .of(x.data, x.rows, x.cols), .transposeOf(self.weight, self.out_features, self.in_features), .zero, self.bias);
    }
};

pub const LayerNorm = struct {
    dim: usize,
    weight: []f32,
    bias: []f32,
    eps: f64 = 1e-5,

    pub fn deinit(self: *LayerNorm, gpa: Allocator) void {
        gpa.free(self.weight);
        gpa.free(self.bias);
        self.* = undefined;
    }

    pub fn apply(self: *const LayerNorm, out: Matrix, x: Matrix) void {
        std.debug.assert(x.cols == self.dim and out.cols == self.dim and x.rows == out.rows);
        arch_ops.layerNormFwd(f32, x.data, self.weight, self.bias, out.data, null, null, x.rows, self.dim, self.eps);
    }
};

pub const RmsNorm = struct {
    dim: usize,
    weight: []f32,
    eps: f64 = 1e-6,

    pub fn deinit(self: *RmsNorm, gpa: Allocator) void {
        gpa.free(self.weight);
        self.* = undefined;
    }

    pub fn apply(self: *const RmsNorm, out: Matrix, x: Matrix) void {
        std.debug.assert(x.cols == self.dim and out.cols == self.dim and x.rows == out.rows);
        arch_ops.rmsNormFwd(f32, x.data, self.weight, out.data, null, x.rows, self.dim, self.eps);
    }
};

/// chemprop's activations (`chemprop.nn.utils.get_activation_function`)
/// and the torch modules a checkpoint may carry instead of a name.
pub const Activation = union(enum) {
    relu,
    /// `nn.LeakyReLU(negative_slope)`; chemprop's "leakyrelu" is 0.1.
    leaky_relu: f32,
    /// `nn.PReLU`: one slope, or one per column.
    prelu: []const f32,
    tanh,
    /// `nn.ELU(alpha)`.
    elu: f32,
    selu,
    silu,
    gelu,

    pub fn apply(self: Activation, x: Matrix) void {
        switch (self) {
            .relu => for (x.data) |*v| {
                v.* = @max(v.*, 0);
            },
            .leaky_relu => |s| for (x.data) |*v| {
                if (v.* < 0) v.* *= s;
            },
            .prelu => |w| {
                for (0..x.rows) |i| {
                    for (x.row(i), 0..) |*v, j| {
                        const s = if (w.len == 1) w[0] else w[j];
                        if (v.* < 0) v.* *= s;
                    }
                }
            },
            .tanh => for (x.data) |*v| {
                v.* = std.math.tanh(v.*);
            },
            .elu => |alpha| for (x.data) |*v| {
                if (v.* <= 0) v.* = alpha * expm1(v.*);
            },
            .selu => for (x.data) |*v| {
                const scale: f32 = 1.0507009873554804934193349852946;
                const alpha: f32 = 1.6732632423543772848170429916717;
                v.* = if (v.* > 0) scale * v.* else scale * alpha * expm1(v.*);
            },
            .silu => for (x.data) |*v| {
                v.* = arch_ops.silu(f32, v.*);
            },
            .gelu => for (x.data) |*v| {
                v.* = arch_ops.gelu(f32, v.*);
            },
        }
    }
};

fn expm1(x: f32) f32 {
    return std.math.expm1(x);
}

/// torch's `F.softplus` (beta 1, threshold 20).
pub fn softplus(x: f32) f32 {
    if (x > 20) return x;
    return std.math.log1p(@exp(x));
}

pub fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

/// Softmax over a slice, in place, with the maximum subtracted first.
pub fn softmax(x: []f32) void {
    var mx: f32 = -std.math.inf(f32);
    for (x) |v| mx = @max(mx, v);
    var s: f32 = 0;
    for (x) |*v| {
        v.* = @exp(v.* - mx);
        s += v.*;
    }
    for (x) |*v| v.* /= s;
}

const testing = std.testing;

test "matmul against the f64 product" {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(1);
    const r = prng.random();
    for ([_][3]usize{ .{ 1, 1, 1 }, .{ 5, 7, 3 }, .{ 9, 13, 37 }, .{ 33, 70, 300 } }) |dims| {
        const n, const k, const m = dims;
        const a = try gpa.alloc(f32, n * k);
        defer gpa.free(a);
        const b = try gpa.alloc(f32, k * m);
        defer gpa.free(b);
        const bias = try gpa.alloc(f32, m);
        defer gpa.free(bias);
        const c = try gpa.alloc(f32, n * m);
        defer gpa.free(c);
        for (a) |*v| v.* = r.float(f32) - 0.5;
        for (b) |*v| v.* = r.float(f32) - 0.5;
        for (bias) |*v| v.* = r.float(f32) - 0.5;
        try matmul(gpa, Matrix.init(c, n, m), Matrix.init(a, n, k), Matrix.init(b, k, m), bias);
        for (0..n) |i| for (0..m) |j| {
            var s: f64 = bias[j];
            for (0..k) |t| s += @as(f64, a[i * k + t]) * b[t * m + j];
            try testing.expectApproxEqAbs(s, c[i * m + j], 1e-4);
        };
    }
}

test "softplus and softmax" {
    try testing.expectApproxEqAbs(@as(f32, 0.6931472), softplus(0), 1e-7);
    try testing.expectEqual(@as(f32, 25), softplus(25));
    var x = [_]f32{ 1, 2, 3 };
    softmax(&x);
    try testing.expectApproxEqAbs(@as(f32, 1), x[0] + x[1] + x[2], 1e-6);
}
