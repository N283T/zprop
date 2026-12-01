//! chemprop's training losses (`chemprop/nn/metrics.py`): mean squared
//! error for regression, binary cross-entropy on logits for
//! classification, cross-entropy for multiclass, each as
//!
//!     loss = sum_bt l_bt * w_b * tw_t * mask_bt / N,   N = sum mask
//!
//! where `w_b` is the row weight, `tw_t` the task weight and `mask` marks
//! present targets. `N` counts present targets, not weights.

const std = @import("std");
const net = @import("net.zig");

pub const Kind = enum {
    mse,
    bce,
    ce,

    pub fn forTask(t: net.Task) Kind {
        return switch (t) {
            .regression => .mse,
            .classification => .bce,
            .multiclass => .ce,
        };
    }

    pub fn name(self: Kind) []const u8 {
        return @tagName(self);
    }
};

/// The numerator (in f64) and `N` of a batch.
pub const Sum = struct {
    total: f64 = 0,
    count: usize = 0,

    pub fn add(self: *Sum, other: Sum) void {
        self.total += other.total;
        self.count += other.count;
    }

    /// The loss, NaN when no target is present (as chemprop's 0/0).
    pub fn value(self: Sum) f64 {
        if (self.count == 0) return std.math.nan(f64);
        return self.total / @as(f64, @floatFromInt(self.count));
    }
};

/// The loss of `out` (`n x nOut`, the FFN's output) against `y` (`n x
/// n_tasks`, NaN for a missing target; class indices for multiclass), and
/// its gradient into `d_out` when given (scaled by 1 / N of this batch).
/// A batch without targets has gradient 0.
pub fn compute(comptime T: type, kind: Kind, out: []const T, y: []const f32, row_w: []const f32, task_w: []const f32, n_classes: usize, d_out: ?[]T) Sum {
    const t = task_w.len;
    const n = row_w.len;
    var count: usize = 0;
    for (y) |v| count += @intFromBool(!std.math.isNan(v));
    var total: f64 = 0;
    const inv_n: T = if (count > 0) 1 / @as(T, @floatFromInt(count)) else 0;
    if (d_out) |d| @memset(d, 0);
    for (0..n) |b| {
        for (0..t) |k| {
            const target = y[b * t + k];
            if (std.math.isNan(target)) continue;
            const f: T = @as(T, row_w[b]) * @as(T, task_w[k]);
            switch (kind) {
                .mse => {
                    const z = out[b * t + k];
                    const diff = z - @as(T, target);
                    total += @as(f64, diff * diff * f);
                    if (d_out) |d| d[b * t + k] = 2 * diff * f * inv_n;
                },
                .bce => {
                    const z = out[b * t + k];
                    const yy: T = target;
                    // max(z, 0) - z y + log(1 + exp(-|z|))
                    const l = @max(z, 0) - z * yy + std.math.log1p(@exp(-@abs(z)));
                    total += @as(f64, l * f);
                    if (d_out) |d| d[b * t + k] = (sigmoid(T, z) - yy) * f * inv_n;
                },
                .ce => {
                    const row = out[(b * t + k) * n_classes ..][0..n_classes];
                    const c: usize = @intFromFloat(target);
                    var mx: T = -std.math.inf(T);
                    for (row) |v| mx = @max(mx, v);
                    var s: T = 0;
                    for (row) |v| s += @exp(v - mx);
                    const lse = mx + @log(s);
                    total += @as(f64, (lse - row[c]) * f);
                    if (d_out) |d| {
                        const dr = d[(b * t + k) * n_classes ..][0..n_classes];
                        for (dr, row, 0..) |*o, v, j| {
                            const sm = @exp(v - lse);
                            o.* = (sm - @as(T, if (j == c) 1 else 0)) * f * inv_n;
                        }
                    }
                },
            }
        }
    }
    return .{ .total = total, .count = count };
}

pub fn sigmoid(comptime T: type, x: T) T {
    return 1 / (1 + @exp(-x));
}

const testing = std.testing;

test "loss gradients match finite differences" {
    var prng: std.Random.DefaultPrng = .init(3);
    const r = prng.random();
    const n = 5;
    const t = 3;
    const K = 4;
    inline for (.{ Kind.mse, Kind.bce, Kind.ce }) |kind| {
        const width = if (kind == .ce) t * K else t;
        var out: [n * t * K]f64 = undefined;
        for (&out) |*x| x.* = (r.float(f64) - 0.5) * 4;
        var y: [n * t]f32 = undefined;
        for (&y, 0..) |*v, i| {
            v.* = switch (kind) {
                .mse => r.float(f32) * 2 - 1,
                .bce => if (r.boolean()) 1 else 0,
                .ce => @floatFromInt(r.uintLessThan(u32, K)),
            };
            if (i % 4 == 1) v.* = std.math.nan(f32);
        }
        const rw = [_]f32{ 1, 0.5, 2, 1.5, 0.25 };
        const tw = [_]f32{ 1, 2.5, 0.5 };
        var d: [n * t * K]f64 = undefined;
        const s = compute(f64, kind, out[0 .. n * width], &y, &rw, &tw, K, d[0 .. n * width]);
        for (0..n * width) |i| {
            const old = out[i];
            out[i] = old + 1e-6;
            const lp = compute(f64, kind, out[0 .. n * width], &y, &rw, &tw, K, null).value();
            out[i] = old - 1e-6;
            const lm = compute(f64, kind, out[0 .. n * width], &y, &rw, &tw, K, null).value();
            out[i] = old;
            try testing.expectApproxEqAbs((lp - lm) / 2e-6, d[i], 1e-7);
        }
        try testing.expect(s.count == n * t - 4);
    }
    // No present target: NaN loss, zero gradient.
    var o = [_]f64{ 0.3, 0.2 };
    var d = [_]f64{ 9, 9 };
    const nan = std.math.nan(f32);
    const s = compute(f64, .mse, &o, &.{ nan, nan }, &.{ 1, 1 }, &.{1}, 0, &d);
    try testing.expect(std.math.isNan(s.value()));
    try testing.expectEqualSlices(f64, &.{ 0, 0 }, &d);
}
