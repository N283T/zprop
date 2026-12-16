//! Elementwise activations, normalization layers, and hop softmax primitives
//! shared by CPU training (`net.zig`) and CPU inference (`model.zig`).

const std = @import("std");

// ── Error function (FDLIBM / musl IEEE-754 double precision) ──────────────────

const erx: f64 = 8.45062911510467529297e-01;
const efx8: f64 = 1.02703333676410069053e+00;
const pp0: f64 = 1.28379167095512558561e-01;
const pp1: f64 = -3.25042107247001499370e-01;
const pp2: f64 = -2.84817495755985104766e-02;
const pp3: f64 = -5.77027029648944159157e-03;
const pp4: f64 = -2.37630166566501626084e-05;
const qq1: f64 = 3.97917223959155352819e-01;
const qq2: f64 = 6.50222499887672944485e-02;
const qq3: f64 = 5.08130628187576562776e-03;
const qq4: f64 = 1.32494738004321644526e-04;
const qq5: f64 = -3.96022827877536812320e-06;

const pa0: f64 = -2.36211856075265944077e-03;
const pa1: f64 = 4.14856118683748331666e-01;
const pa2: f64 = -3.72207876035701323847e-01;
const pa3: f64 = 3.18346619901161753674e-01;
const pa4: f64 = -1.10894694282396677476e-01;
const pa5: f64 = 3.54783043256182359371e-02;
const pa6: f64 = -2.16637559486879084300e-03;
const qa1: f64 = 1.06420880400844228286e-01;
const qa2: f64 = 5.40397917702171048937e-01;
const qa3: f64 = 7.18286544141962662868e-02;
const qa4: f64 = 1.26171219808761642112e-01;
const qa5: f64 = 1.36370839120290507362e-02;
const qa6: f64 = 1.19844998467991074170e-02;

const ra0: f64 = -9.86494403484714822705e-03;
const ra1: f64 = -6.93858572707181764372e-01;
const ra2: f64 = -1.05586262253232909814e+01;
const ra3: f64 = -6.23753324503260060396e+01;
const ra4: f64 = -1.62396669462573470355e+02;
const ra5: f64 = -1.84605092906711035994e+02;
const ra6: f64 = -8.12874355063065934246e+01;
const ra7: f64 = -9.81432934416914548592e+00;
const sa1: f64 = 1.96512716674392571292e+01;
const sa2: f64 = 1.37657754143519042600e+02;
const sa3: f64 = 4.34565877475229228821e+02;
const sa4: f64 = 6.45387271733267880336e+02;
const sa5: f64 = 4.29008140027567833386e+02;
const sa6: f64 = 1.08635005541779435134e+02;
const sa7: f64 = 6.57024977031928170135e+00;
const sa8: f64 = -6.04244152148580987438e-02;

const rb0: f64 = -9.86494292470009928597e-03;
const rb1: f64 = -7.99283237680523006574e-01;
const rb2: f64 = -1.77579549177547519889e+01;
const rb3: f64 = -1.60636384855821916062e+02;
const rb4: f64 = -6.37566443368389627722e+02;
const rb5: f64 = -1.02509513161107724954e+03;
const rb6: f64 = -4.83519191608651397019e+02;
const sb1: f64 = 3.03380607434824582924e+01;
const sb2: f64 = 3.25792512996573918826e+02;
const sb3: f64 = 1.53672958608443695994e+03;
const sb4: f64 = 3.19985821950859553908e+03;
const sb5: f64 = 2.55305040643316442583e+03;
const sb6: f64 = 4.74528541206955367215e+02;
const sb7: f64 = -2.24409524465858183362e+01;

fn erfc1(x: f64) f64 {
    const s = @abs(x) - 1.0;
    const P = pa0 + s * (pa1 + s * (pa2 + s * (pa3 + s * (pa4 + s * (pa5 + s * pa6)))));
    const Q = 1.0 + s * (qa1 + s * (qa2 + s * (qa3 + s * (qa4 + s * (qa5 + s * qa6)))));
    return 1.0 - erx - P / Q;
}

fn erfc2(ix: u32, x_in: f64) f64 {
    if (ix < 0x3ff40000) return erfc1(x_in);
    const x = @abs(x_in);
    const s = 1.0 / (x * x);
    var R: f64 = undefined;
    var S: f64 = undefined;
    if (ix < 0x4006db6d) {
        R = ra0 + s * (ra1 + s * (ra2 + s * (ra3 + s * (ra4 + s * (ra5 + s * (ra6 + s * ra7))))));
        S = 1.0 + s * (sa1 + s * (sa2 + s * (sa3 + s * (sa4 + s * (sa5 + s * (sa6 + s * (sa7 + s * sa8)))))));
    } else {
        R = rb0 + s * (rb1 + s * (rb2 + s * (rb3 + s * (rb4 + s * (rb5 + s * rb6)))));
        S = 1.0 + s * (sb1 + s * (sb2 + s * (sb3 + s * (sb4 + s * (sb5 + s * (sb6 + s * sb7))))));
    }
    const z_bits = @as(u64, @bitCast(x)) & 0xffffffff_00000000;
    const z: f64 = @bitCast(z_bits);
    return @exp(-z * z - 0.5625) * @exp((z - x) * (z + x) + R / S) / x;
}

/// IEEE-754 double-precision error function erf(x).
pub fn erf(comptime T: type, x_in: T) T {
    const x: f64 = @floatCast(x_in);
    const bits: u64 = @bitCast(x);
    const sign = bits >> 63;
    const ix: u32 = @truncate((bits >> 32) & 0x7fffffff);
    if (ix >= 0x7ff00000) {
        const s_f: f64 = @floatFromInt(sign);
        return @floatCast((1.0 - 2.0 * s_f) + 1.0 / x);
    }
    if (ix < 0x3feb0000) {
        if (ix < 0x3e300000) {
            return @floatCast(0.125 * (8.0 * x + efx8 * x));
        }
        const z = x * x;
        const r = pp0 + z * (pp1 + z * (pp2 + z * (pp3 + z * pp4)));
        const s = 1.0 + z * (qq1 + z * (qq2 + z * (qq3 + z * (qq4 + z * qq5))));
        return @floatCast(x + x * (r / s));
    }
    const y = if (ix < 0x40180000) 1.0 - erfc2(ix, x) else 1.0 - 0x1p-1022;
    return @floatCast(if (sign != 0) -y else y);
}

pub inline fn asinh(comptime T: type, x: T) T {
    return std.math.asinh(x);
}

// ── Activations ───────────────────────────────────────────────────────────────

pub inline fn silu(comptime T: type, x: T) T {
    if (x >= 0) {
        const z = @exp(-x);
        return x / (1.0 + z);
    }
    const z = @exp(x);
    return x * z / (1.0 + z);
}

pub inline fn siluGrad(comptime T: type, x: T) T {
    if (!std.math.isFinite(x)) {
        if (std.math.isNan(x)) return x;
        return if (x > 0) 1 else 0;
    }
    const sig: T = if (x >= 0) blk: {
        const z = @exp(-x);
        break :blk 1.0 / (1.0 + z);
    } else blk: {
        const z = @exp(x);
        break :blk z / (1.0 + z);
    };
    return sig * (1.0 + x * (1.0 - sig));
}

const inv_sqrt2: f64 = 0.70710678118654752440;
const inv_sqrt2pi: f64 = 0.39894228040143267794;

pub inline fn gelu(comptime T: type, x_in: T) T {
    const x: f64 = @floatCast(x_in);
    return @floatCast(0.5 * x * (1.0 + erf(f64, x * inv_sqrt2)));
}

pub inline fn geluGrad(comptime T: type, x_in: T) T {
    const x: f64 = @floatCast(x_in);
    if (!std.math.isFinite(x)) {
        if (std.math.isNan(x)) return x_in;
        return if (x > 0) 1 else 0;
    }
    const cdf = 0.5 * (1.0 + erf(f64, x * inv_sqrt2));
    const pdf = inv_sqrt2pi * @exp(-0.5 * x * x);
    return @floatCast(cdf + x * pdf);
}

// ── LayerNorm & RMSNorm ───────────────────────────────────────────────────────

pub fn layerNormFwd(
    comptime T: type,
    x: []const T,
    gamma: []const T,
    beta: []const T,
    out: []T,
    mean_out: ?[]T,
    rstd_out: ?[]T,
    rows: usize,
    dim: usize,
    eps: f64,
) void {
    const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(dim));
    for (0..rows) |r| {
        const row = x[r * dim ..][0..dim];
        const dst = out[r * dim ..][0..dim];
        var sum: f64 = 0;
        for (row) |v| sum += @as(f64, @floatCast(v));
        const mu = sum * inv_d;
        var sq: f64 = 0;
        for (row) |v| {
            const diff = @as(f64, @floatCast(v)) - mu;
            sq += diff * diff;
        }
        const rstd = 1.0 / @sqrt(sq * inv_d + eps);
        if (mean_out) |m| m[r] = @floatCast(mu);
        if (rstd_out) |rs| rs[r] = @floatCast(rstd);
        for (0..dim) |j| {
            const xh = (@as(f64, @floatCast(row[j])) - mu) * rstd;
            dst[j] = @floatCast(xh * @as(f64, @floatCast(gamma[j])) + @as(f64, @floatCast(beta[j])));
        }
    }
}

/// LayerNorm backward. `dgamma` and `dbeta` are accumulated (`+=`); `dx` is overwritten.
pub fn layerNormBwd(
    comptime T: type,
    dy: []const T,
    x: []const T,
    gamma: []const T,
    mean: []const T,
    rstd: []const T,
    dx: []T,
    dgamma: []T,
    dbeta: []T,
    rows: usize,
    dim: usize,
) void {
    const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(dim));
    for (0..rows) |r| {
        const off = r * dim;
        const row_x = x[off..][0..dim];
        const row_dy = dy[off..][0..dim];
        const row_dx = dx[off..][0..dim];
        const mu: f64 = @floatCast(mean[r]);
        const rs: f64 = @floatCast(rstd[r]);
        var sum_g: f64 = 0;
        var sum_gxh: f64 = 0;
        for (0..dim) |j| {
            const g: f64 = @floatCast(row_dy[j]);
            const xh = (@as(f64, @floatCast(row_x[j])) - mu) * rs;
            const gg = g * @as(f64, @floatCast(gamma[j]));
            sum_g += gg;
            sum_gxh += gg * xh;
            dgamma[j] += @floatCast(g * xh);
            dbeta[j] += @floatCast(g);
        }
        const mean_g = sum_g * inv_d;
        const mean_gxh = sum_gxh * inv_d;
        for (0..dim) |j| {
            const xh = (@as(f64, @floatCast(row_x[j])) - mu) * rs;
            const gg = @as(f64, @floatCast(row_dy[j])) * @as(f64, @floatCast(gamma[j]));
            row_dx[j] = @floatCast(rs * (gg - mean_g - xh * mean_gxh));
        }
    }
}

pub fn rmsNormFwd(
    comptime T: type,
    x: []const T,
    weight: []const T,
    out: []T,
    rrms_out: ?[]T,
    rows: usize,
    dim: usize,
    eps: f64,
) void {
    const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(dim));
    for (0..rows) |r| {
        const row = x[r * dim ..][0..dim];
        const dst = out[r * dim ..][0..dim];
        var sq: f64 = 0;
        for (row) |v| {
            const vf: f64 = @floatCast(v);
            sq += vf * vf;
        }
        const rrms = 1.0 / @sqrt(sq * inv_d + eps);
        if (rrms_out) |rr| rr[r] = @floatCast(rrms);
        for (0..dim) |j| {
            dst[j] = @floatCast(@as(f64, @floatCast(row[j])) * rrms * @as(f64, @floatCast(weight[j])));
        }
    }
}

/// RMSNorm backward. `dweight` is accumulated (`+=`); `dx` is overwritten.
pub fn rmsNormBwd(
    comptime T: type,
    dy: []const T,
    x: []const T,
    weight: []const T,
    rrms: []const T,
    dx: []T,
    dweight: []T,
    rows: usize,
    dim: usize,
) void {
    const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(dim));
    for (0..rows) |r| {
        const off = r * dim;
        const row_x = x[off..][0..dim];
        const row_dy = dy[off..][0..dim];
        const row_dx = dx[off..][0..dim];
        const rr: f64 = @floatCast(rrms[r]);
        var dot: f64 = 0;
        for (0..dim) |j| {
            const g: f64 = @floatCast(row_dy[j]);
            const xh = @as(f64, @floatCast(row_x[j])) * rr;
            dot += g * @as(f64, @floatCast(weight[j])) * xh;
            dweight[j] += @floatCast(g * xh);
        }
        const c = dot * inv_d;
        for (0..dim) |j| {
            const xh = @as(f64, @floatCast(row_x[j])) * rr;
            const gg = @as(f64, @floatCast(row_dy[j])) * @as(f64, @floatCast(weight[j]));
            row_dx[j] = @floatCast(rr * (gg - xh * c));
        }
    }
}

// ── Hop-wise softmax over [depth, d_h] ────────────────────────────────────────

pub fn hopSoftmaxFwd(comptime T: type, logits: []const T, weights_out: []T, depth: usize, d_h: usize) void {
    for (0..d_h) |c| {
        var mx: f64 = @floatCast(logits[c]);
        for (1..depth) |t| {
            const v: f64 = @floatCast(logits[t * d_h + c]);
            if (v > mx) mx = v;
        }
        var sum: f64 = 0;
        for (0..depth) |t| {
            const e = @exp(@as(f64, @floatCast(logits[t * d_h + c])) - mx);
            weights_out[t * d_h + c] = @floatCast(e);
            sum += e;
        }
        const inv = 1.0 / sum;
        for (0..depth) |t| {
            weights_out[t * d_h + c] = @floatCast(@as(f64, @floatCast(weights_out[t * d_h + c])) * inv);
        }
    }
}

/// Hop softmax backward. `d_logits` is accumulated (`+=`).
pub fn hopSoftmaxBwd(comptime T: type, d_weights: []const T, weights: []const T, d_logits: []T, depth: usize, d_h: usize) void {
    for (0..d_h) |c| {
        var dot: f64 = 0;
        for (0..depth) |t| {
            dot += @as(f64, @floatCast(d_weights[t * d_h + c])) * @as(f64, @floatCast(weights[t * d_h + c]));
        }
        for (0..depth) |t| {
            const w: f64 = @floatCast(weights[t * d_h + c]);
            const dw: f64 = @floatCast(d_weights[t * d_h + c]);
            d_logits[t * d_h + c] += @floatCast(w * (dw - dot));
        }
    }
}

// ── Unit tests & finite-difference gradient checks ────────────────────────────

const testing = std.testing;

test "arch_ops erf matches CPython math.erf" {
    const vectors = [_]struct { x: f64, y: f64 }{
        .{ .x = 0.0, .y = 0.0 },
        .{ .x = 1e-10, .y = 1.1283791670955126e-10 },
        .{ .x = 0.25, .y = 0.2763263901682369 },
        .{ .x = 0.5, .y = 0.5204998778130465 },
        .{ .x = 0.84374, .y = 0.7672201241832406 },
        .{ .x = 0.84376, .y = 0.7672311981880058 },
        .{ .x = 1.0, .y = 0.8427007929497149 },
        .{ .x = 1.2499, .y = 0.922876473187532 },
        .{ .x = 1.2501, .y = 0.9229237774123564 },
        .{ .x = 2.0, .y = 0.9953222650189527 },
        .{ .x = 2.857, .y = 0.9999466417399131 },
        .{ .x = 2.858, .y = 0.9999469625944368 },
        .{ .x = 4.0, .y = 0.9999999845827421 },
        .{ .x = 5.99, .y = 1.0 },
        .{ .x = 6.01, .y = 1.0 },
        .{ .x = -0.5, .y = -0.5204998778130465 },
        .{ .x = -1.1, .y = -0.8802050695740817 },
        .{ .x = -2.5, .y = -0.999593047982555 },
        .{ .x = -6.5, .y = -1.0 },
    };
    for (vectors) |v| {
        const got = erf(f64, v.x);
        try testing.expectApproxEqAbs(v.y, got, 1e-15);
    }
    try testing.expectEqual(@as(f64, 1.0), erf(f64, std.math.inf(f64)));
    try testing.expectEqual(@as(f64, -1.0), erf(f64, -std.math.inf(f64)));
    try testing.expect(std.math.isNan(erf(f64, std.math.nan(f64))));
}

test "arch_ops silu and gelu finite differences" {
    const eps: f64 = 1e-6;
    const xs = [_]f64{ -3.5, -1.2, -0.3, 0.0, 0.4, 1.7, 4.0 };
    for (xs) |x| {
        const fd_s = (silu(f64, x + eps) - silu(f64, x - eps)) / (2.0 * eps);
        try testing.expectApproxEqAbs(fd_s, siluGrad(f64, x), 1e-8);
        const fd_g = (gelu(f64, x + eps) - gelu(f64, x - eps)) / (2.0 * eps);
        try testing.expectApproxEqAbs(fd_g, geluGrad(f64, x), 1e-8);
    }
}

test "arch_ops layerNorm, rmsNorm, hopSoftmax finite differences" {
    const rows = 3;
    const dim = 5;
    const x = [_]f64{
        0.2, -1.1, 0.5,  2.3,  -0.4,
        1.7, 0.1,  -0.8, 0.3,  -1.5,
        0.0, 0.4,  -0.2, 0.9,  1.2,
    };
    const dy = [_]f64{
        0.7,  -0.3, 1.2, 0.4, -0.9,
        -0.5, 0.8,  0.2, 1.1, -0.1,
        0.3,  0.6,  -1.0, 0.5, 0.2,
    };
    var gamma = [_]f64{ 1.1, 0.8, 1.4, 0.9, 1.2 };
    var beta = [_]f64{ -0.2, 0.3, 0.1, -0.5, 0.4 };
    var out: [rows * dim]f64 = undefined;
    var mean: [rows]f64 = undefined;
    var rstd: [rows]f64 = undefined;
    layerNormFwd(f64, &x, &gamma, &beta, &out, &mean, &rstd, rows, dim, 1e-5);

    var dx: [rows * dim]f64 = undefined;
    var dgamma: [dim]f64 = @splat(0);
    var dbeta: [dim]f64 = @splat(0);
    layerNormBwd(f64, &dy, &x, &gamma, &mean, &rstd, &dx, &dgamma, &dbeta, rows, dim);

    const eps: f64 = 1e-6;
    var x_p = x;
    var out_p: [rows * dim]f64 = undefined;
    var out_m: [rows * dim]f64 = undefined;
    for (0..rows * dim) |i| {
        const orig = x_p[i];
        x_p[i] = orig + eps;
        layerNormFwd(f64, &x_p, &gamma, &beta, &out_p, null, null, rows, dim, 1e-5);
        x_p[i] = orig - eps;
        layerNormFwd(f64, &x_p, &gamma, &beta, &out_m, null, null, rows, dim, 1e-5);
        x_p[i] = orig;
        var num: f64 = 0;
        for (0..rows * dim) |k| num += dy[k] * (out_p[k] - out_m[k]) / (2.0 * eps);
        try testing.expectApproxEqAbs(num, dx[i], 1e-7);
    }
    for (0..dim) |j| {
        const g0 = gamma[j];
        gamma[j] = g0 + eps;
        layerNormFwd(f64, &x, &gamma, &beta, &out_p, null, null, rows, dim, 1e-5);
        gamma[j] = g0 - eps;
        layerNormFwd(f64, &x, &gamma, &beta, &out_m, null, null, rows, dim, 1e-5);
        gamma[j] = g0;
        var num: f64 = 0;
        for (0..rows * dim) |k| num += dy[k] * (out_p[k] - out_m[k]) / (2.0 * eps);
        try testing.expectApproxEqAbs(num, dgamma[j], 1e-7);

        const b0 = beta[j];
        beta[j] = b0 + eps;
        layerNormFwd(f64, &x, &gamma, &beta, &out_p, null, null, rows, dim, 1e-5);
        beta[j] = b0 - eps;
        layerNormFwd(f64, &x, &gamma, &beta, &out_m, null, null, rows, dim, 1e-5);
        beta[j] = b0;
        num = 0;
        for (0..rows * dim) |k| num += dy[k] * (out_p[k] - out_m[k]) / (2.0 * eps);
        try testing.expectApproxEqAbs(num, dbeta[j], 1e-7);
    }

    // RMSNorm FD check
    var rrms: [rows]f64 = undefined;
    rmsNormFwd(f64, &x, &gamma, &out, &rrms, rows, dim, 1e-6);
    var drw: [dim]f64 = @splat(0);
    rmsNormBwd(f64, &dy, &x, &gamma, &rrms, &dx, &drw, rows, dim);
    for (0..rows * dim) |i| {
        const orig = x_p[i];
        x_p[i] = orig + eps;
        rmsNormFwd(f64, &x_p, &gamma, &out_p, null, rows, dim, 1e-6);
        x_p[i] = orig - eps;
        rmsNormFwd(f64, &x_p, &gamma, &out_m, null, rows, dim, 1e-6);
        x_p[i] = orig;
        var num: f64 = 0;
        for (0..rows * dim) |k| num += dy[k] * (out_p[k] - out_m[k]) / (2.0 * eps);
        try testing.expectApproxEqAbs(num, dx[i], 1e-7);
    }
    for (0..dim) |j| {
        const g0 = gamma[j];
        gamma[j] = g0 + eps;
        rmsNormFwd(f64, &x, &gamma, &out_p, null, rows, dim, 1e-6);
        gamma[j] = g0 - eps;
        rmsNormFwd(f64, &x, &gamma, &out_m, null, rows, dim, 1e-6);
        gamma[j] = g0;
        var num: f64 = 0;
        for (0..rows * dim) |k| num += dy[k] * (out_p[k] - out_m[k]) / (2.0 * eps);
        try testing.expectApproxEqAbs(num, drw[j], 1e-7);
    }

    // HopSoftmax FD check
    const depth = 4;
    const dh = 3;
    var logits = [_]f64{ 0.1, -0.3, 0.5, 0.2, 0.4, -0.1, -0.5, 0.0, 0.8, 0.3, -0.2, 0.1 };
    const d_w = [_]f64{ 0.4, -0.2, 0.7, -0.1, 0.5, 0.3, 0.2, -0.6, 0.1, -0.3, 0.8, 0.4 };
    var w: [depth * dh]f64 = undefined;
    hopSoftmaxFwd(f64, &logits, &w, depth, dh);
    var d_logits: [depth * dh]f64 = @splat(0);
    hopSoftmaxBwd(f64, &d_w, &w, &d_logits, depth, dh);
    var wp: [depth * dh]f64 = undefined;
    var wm: [depth * dh]f64 = undefined;
    for (0..depth * dh) |i| {
        const l0 = logits[i];
        logits[i] = l0 + eps;
        hopSoftmaxFwd(f64, &logits, &wp, depth, dh);
        logits[i] = l0 - eps;
        hopSoftmaxFwd(f64, &logits, &wm, depth, dh);
        logits[i] = l0;
        var num: f64 = 0;
        for (0..depth * dh) |k| num += d_w[k] * (wp[k] - wm[k]) / (2.0 * eps);
        try testing.expectApproxEqAbs(num, d_logits[i], 1e-8);
    }
}
