//! Dense row-major f32 matrices and the primitives of the forward pass.
//!
//! Every operation is a plain function of explicit inputs and outputs, so
//! that the backward passes of a later training stage can be written next
//! to them (no autograd, no hidden state).

const std = @import("std");
const Allocator = std.mem.Allocator;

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

const vlen = std.simd.suggestVectorLength(f32) orelse 4;
const Vec = @Vector(vlen, f32);

/// `c = a * b (+ bias on every row)`: `a` is `n x k`, `b` is `k x m`, `c`
/// is `n x m`. Each output is accumulated over `k` in order.
pub fn matmul(c: Matrix, a: Matrix, b: Matrix, bias: ?[]const f32) void {
    std.debug.assert(a.cols == b.rows and c.rows == a.rows and c.cols == b.cols);
    if (bias) |bb| std.debug.assert(bb.len == c.cols);
    const n = a.rows;
    const m = b.cols;
    var i: usize = 0;
    while (i < n) : (i += 4) {
        const rows = @min(4, n - i);
        var j: usize = 0;
        while (j + 4 * vlen <= m) : (j += 4 * vlen) block(4, c, a, b, bias, i, rows, j);
        while (j + vlen <= m) : (j += vlen) block(1, c, a, b, bias, i, rows, j);
        while (j < m) : (j += 1) {
            for (0..rows) |r| {
                const ar = a.constRow(i + r);
                var s: f32 = if (bias) |bb| bb[j] else 0;
                for (ar, 0..) |x, k| s += x * b.data[k * m + j];
                c.data[(i + r) * m + j] = s;
            }
        }
    }
}

/// Four rows (some of them repeats when `rows < 4`) by `nv` vectors of
/// columns starting at `j`.
inline fn block(comptime nv: usize, c: Matrix, a: Matrix, b: Matrix, bias: ?[]const f32, i: usize, rows: usize, j: usize) void {
    const m = b.cols;
    const kk = a.cols;
    var ap: [4][*]const f32 = undefined;
    inline for (0..4) |r| ap[r] = a.data.ptr + (i + @min(r, rows - 1)) * kk;
    var acc: [4][nv]Vec = undefined;
    inline for (0..nv) |v| {
        const init: Vec = if (bias) |bb| bb[j + v * vlen ..][0..vlen].* else @splat(0);
        inline for (0..4) |r| acc[r][v] = init;
    }
    var bp = b.data.ptr + j;
    for (0..kk) |k| {
        var bv: [nv]Vec = undefined;
        inline for (0..nv) |v| bv[v] = bp[v * vlen ..][0..vlen].*;
        inline for (0..4) |r| {
            const s: Vec = @splat(ap[r][k]);
            inline for (0..nv) |v| acc[r][v] = @mulAdd(Vec, s, bv[v], acc[r][v]);
        }
        bp += m;
    }
    inline for (0..4) |r| {
        if (r < rows) {
            inline for (0..nv) |v| c.data[(i + r) * m + j + v * vlen ..][0..vlen].* = acc[r][v];
        }
    }
}

/// `out = transpose(x)`.
pub fn transpose(out: Matrix, x: Matrix) void {
    std.debug.assert(out.rows == x.cols and out.cols == x.rows);
    for (0..x.rows) |i| for (0..x.cols) |j| {
        out.data[j * out.cols + i] = x.data[i * x.cols + j];
    };
}

/// A fully connected layer as torch's `nn.Linear`: `weight` is
/// `out x in`, `y = x * weight^T + bias`. `weight_t` is the transposed copy
/// the forward kernel reads.
pub const Linear = struct {
    in_features: usize,
    out_features: usize,
    weight: []f32,
    weight_t: []f32,
    bias: ?[]f32,

    /// Takes ownership of `weight` and `bias`.
    pub fn init(gpa: Allocator, in_features: usize, out_features: usize, weight: []f32, bias: ?[]f32) Allocator.Error!Linear {
        std.debug.assert(weight.len == in_features * out_features);
        if (bias) |b| std.debug.assert(b.len == out_features);
        const wt = try gpa.alloc(f32, weight.len);
        transpose(Matrix.init(wt, in_features, out_features), Matrix.init(weight, out_features, in_features));
        return .{ .in_features = in_features, .out_features = out_features, .weight = weight, .weight_t = wt, .bias = bias };
    }

    pub fn deinit(self: *Linear, gpa: Allocator) void {
        gpa.free(self.weight);
        gpa.free(self.weight_t);
        if (self.bias) |b| gpa.free(b);
        self.* = undefined;
    }

    pub fn forward(self: *const Linear, y: Matrix, x: Matrix) void {
        std.debug.assert(x.cols == self.in_features and y.cols == self.out_features);
        matmul(y, x, Matrix.init(self.weight_t, self.in_features, self.out_features), self.bias);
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

test "matmul against the naive product" {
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
        matmul(Matrix.init(c, n, m), Matrix.init(a, n, k), Matrix.init(b, k, m), bias);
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
