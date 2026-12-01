//! The random number generators chemprop's training draws from, bit for
//! bit, and the one zchemprop uses for dropout.
//!
//! - `Mt19937`: the Mersenne Twister with Matsumoto and Nishimura's
//!   `init_genrand` seeding. numpy's legacy `RandomState(seed)` (scikit-learn
//!   and astartes' random split) and torch's CPU generator
//!   (`torch.manual_seed`, the initial weights) both use it.
//! - `Pcg64`: numpy's `default_rng(seed)` (`SeedSequence` then PCG64 XSL-RR):
//!   chemprop's `SeededSampler` (batch order) and astartes' scaffold
//!   shuffle.
//! - `interval`, `shuffle`: numpy's bounded integers by masked rejection
//!   and its Fisher-Yates shuffle, shared by both generators.
//! - `torchUniform`: `Tensor.uniform_` on CPU (float32).
//! - `Dropout`: a counter-based generator (a hash of the seed, the step, the
//!   site and the element), so that masks do not depend on the order in
//!   which threads draw them. torch's dropout cannot be reproduced (it uses
//!   the global generator, which the data loader also draws from).

const std = @import("std");

pub const Mt19937 = struct {
    mt: [624]u32,
    pos: usize,

    pub fn init(seed: u32) Mt19937 {
        var g: Mt19937 = .{ .mt = undefined, .pos = 624 };
        g.mt[0] = seed;
        for (1..624) |i| {
            const p = g.mt[i - 1];
            g.mt[i] = 1812433253 *% (p ^ (p >> 30)) +% @as(u32, @intCast(i));
        }
        return g;
    }

    fn twist(self: *Mt19937) void {
        const mt = &self.mt;
        for (0..624) |i| {
            const y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7fffffff);
            var v = mt[(i + 397) % 624] ^ (y >> 1);
            if (y & 1 != 0) v ^= 0x9908b0df;
            mt[i] = v;
        }
        self.pos = 0;
    }

    pub fn next32(self: *Mt19937) u32 {
        if (self.pos == 624) self.twist();
        var y = self.mt[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680;
        y ^= (y << 15) & 0xefc60000;
        y ^= y >> 18;
        return y;
    }
};

/// numpy's `SeedSequence(seed).generate_state(4, uint64)` for a
/// non-negative seed.
pub fn seedSequenceWords(seed: u64) [4]u64 {
    const init_a: u32 = 0x43b0d7e5;
    const mult_a: u32 = 0x931e8875;
    const init_b: u32 = 0x8b51f9dd;
    const mult_b: u32 = 0x58f38ded;
    const mix_l: u32 = 0xca01f9dd;
    const mix_r: u32 = 0x4973f715;
    const xshift = 16;
    // The entropy as 32-bit words, least significant first.
    var ent: [2]u32 = .{ @truncate(seed), @truncate(seed >> 32) };
    const n_ent: usize = if (seed >> 32 == 0) 1 else 2;
    var hash_const: u32 = init_a;
    const H = struct {
        fn hashmix(v_in: u32, hc: *u32) u32 {
            var v = v_in ^ hc.*;
            hc.* *%= mult_a;
            v *%= hc.*;
            return v ^ (v >> xshift);
        }
        fn mix(x: u32, y: u32) u32 {
            const r = mix_l *% x -% mix_r *% y;
            return r ^ (r >> xshift);
        }
    };
    var pool: [4]u32 = undefined;
    for (0..4) |i| pool[i] = H.hashmix(if (i < n_ent) ent[i] else 0, &hash_const);
    for (0..4) |src| for (0..4) |dst| {
        if (src != dst) pool[dst] = H.mix(pool[dst], H.hashmix(pool[src], &hash_const));
    };
    _ = &ent;
    var hc: u32 = init_b;
    var out32: [8]u32 = undefined;
    for (0..8) |i| {
        var v = pool[i % 4];
        v ^= hc;
        hc *%= mult_b;
        v *%= hc;
        v ^= v >> xshift;
        out32[i] = v;
    }
    var out: [4]u64 = undefined;
    for (0..4) |i| out[i] = @as(u64, out32[2 * i]) | (@as(u64, out32[2 * i + 1]) << 32);
    return out;
}

pub const Pcg64 = struct {
    state: u128,
    inc: u128,
    has32: bool = false,
    buf32: u32 = 0,

    const mult: u128 = (2549297995355413924 << 64) | 4865540595714422341;

    /// `numpy.random.default_rng(seed)`.
    pub fn init(seed: u64) Pcg64 {
        const w = seedSequenceWords(seed);
        const initstate = (@as(u128, w[0]) << 64) | w[1];
        const initseq = (@as(u128, w[2]) << 64) | w[3];
        var g: Pcg64 = .{ .state = 0, .inc = (initseq << 1) | 1 };
        g.step();
        g.state +%= initstate;
        g.step();
        return g;
    }

    fn step(self: *Pcg64) void {
        self.state = self.state *% mult +% self.inc;
    }

    pub fn next64(self: *Pcg64) u64 {
        self.step();
        const hi: u64 = @truncate(self.state >> 64);
        const lo: u64 = @truncate(self.state);
        const rot: u6 = @truncate(self.state >> 122);
        return std.math.rotr(u64, hi ^ lo, rot);
    }

    /// numpy buffers the upper half of a 64-bit draw for the next call;
    /// the buffer carries over between shuffles.
    pub fn next32(self: *Pcg64) u32 {
        if (self.has32) {
            self.has32 = false;
            return self.buf32;
        }
        const n = self.next64();
        self.has32 = true;
        self.buf32 = @truncate(n >> 32);
        return @truncate(n);
    }
};

/// A uniform integer in `0..max` inclusive (numpy's `random_interval`,
/// 32-bit masked rejection; `max` below 2^32).
pub fn interval(g: anytype, max: u32) u32 {
    if (max == 0) return 0;
    const bits: u5 = @intCast(32 - @clz(max) - 1);
    const mask: u32 = (@as(u32, 2) << bits) -% 1;
    while (true) {
        const v = g.next32() & mask;
        if (v <= max) return v;
    }
}

/// numpy's in-place shuffle (Fisher-Yates from the end).
pub fn shuffle(g: anytype, comptime T: type, items: []T) void {
    if (items.len < 2) return;
    var i = items.len - 1;
    while (i > 0) : (i -= 1) {
        const j = interval(g, @intCast(i));
        std.mem.swap(T, &items[i], &items[j]);
    }
}

/// torch's CPU `uniform_(lo, hi)` on a float32 tensor: 24 random bits per
/// element, `r * (hi - lo) + lo` with one rounding (fused, as torch's
/// arm64 build computes it).
pub fn torchUniform(g: *Mt19937, out: []f32, lo: f32, hi: f32) void {
    const range = hi - lo;
    for (out) |*x| {
        const r: f32 = @as(f32, @floatFromInt(g.next32() & 0xffffff)) * 0x1p-24;
        x.* = @mulAdd(f32, r, range, lo);
    }
}

/// `nn.Linear`'s default initialization (`kaiming_uniform_(a=sqrt(5))`
/// for the weight, `U(-1/sqrt(fan_in), 1/sqrt(fan_in))` for the bias), the
/// weight first, row-major (`out x in`).
pub fn linearInit(g: *Mt19937, weight: []f32, bias: ?[]f32, fan_in: usize) void {
    const fi: f64 = @floatFromInt(fan_in);
    const a = std.math.sqrt(5.0);
    const gain = std.math.sqrt(2.0 / (1.0 + a * a));
    const bound_w = std.math.sqrt(3.0) * (gain / std.math.sqrt(fi));
    const bw: f32 = @floatCast(bound_w);
    torchUniform(g, weight, -bw, bw);
    if (bias) |b| {
        const bb: f32 = @floatCast(if (fan_in > 0) 1.0 / std.math.sqrt(fi) else 0.0);
        torchUniform(g, b, -bb, bb);
    }
}

/// Dropout masks from a hash of (seed, step, site, element): the same
/// mask whatever thread computes it.
pub const Dropout = struct {
    key: u64,

    pub fn init(seed: u64) Dropout {
        return .{ .key = splitmix(seed ^ 0x6a09e667f3bcc908) };
    }

    /// The generator of one dropout site at one optimizer step.
    pub fn at(self: Dropout, step: u64, site: u64) Dropout {
        return .{ .key = splitmix(splitmix(self.key ^ step) ^ (site *% 0x9e3779b97f4a7c15)) };
    }

    /// A uniform value in [0, 1) with 24 bits, for element `i`.
    pub fn uniform(self: Dropout, i: u64) f32 {
        const h = splitmix(self.key +% i *% 0xd1b54a32d192ed03);
        return @as(f32, @floatFromInt(h >> 40)) * 0x1p-24;
    }

    fn splitmix(x_in: u64) u64 {
        var x = x_in +% 0x9e3779b97f4a7c15;
        x = (x ^ (x >> 30)) *% 0xbf58476d1ce4e5b9;
        x = (x ^ (x >> 27)) *% 0x94d049bb133111eb;
        return x ^ (x >> 31);
    }
};

const testing = std.testing;

test "mt19937 reference outputs" {
    // The first outputs for seed 5489 (the reference implementation's
    // default) and numpy.random.RandomState(0).randint(0, 2**32, dtype=uint32).
    var g = Mt19937.init(5489);
    try testing.expectEqual(@as(u32, 3499211612), g.next32());
    try testing.expectEqual(@as(u32, 581869302), g.next32());
    var z = Mt19937.init(0);
    try testing.expectEqual(@as(u32, 2357136044), z.next32());
    try testing.expectEqual(@as(u32, 2546248239), z.next32());
}

test "dropout masks: keep rate, uniformity and independence" {
    const d = Dropout.init(42);
    const n: usize = 1 << 20;
    // Keep rate for p = 0.3 at two sites of two steps, and the agreement
    // between sites (independent masks agree on 0.7^2 + 0.3^2 = 0.58).
    const a = d.at(5, 1);
    const b = d.at(5, 2);
    const c = d.at(6, 1);
    var kept: [3]usize = .{ 0, 0, 0 };
    var same_ab: usize = 0;
    var same_ac: usize = 0;
    var buckets: [16]usize = @splat(0);
    for (0..n) |i| {
        const ua = a.uniform(i);
        const ka = ua >= 0.3;
        const kb = b.uniform(i) >= 0.3;
        const kc = c.uniform(i) >= 0.3;
        kept[0] += @intFromBool(ka);
        kept[1] += @intFromBool(kb);
        kept[2] += @intFromBool(kc);
        same_ab += @intFromBool(ka == kb);
        same_ac += @intFromBool(ka == kc);
        buckets[@intFromFloat(ua * 16)] += 1;
        try testing.expect(ua >= 0 and ua < 1);
    }
    const nf: f64 = @floatFromInt(n);
    // Binomial standard deviation sqrt(n p q) / n is 4.5e-4 here: allow 5x.
    for (kept) |k| try testing.expectApproxEqAbs(@as(f64, 0.7), @as(f64, @floatFromInt(k)) / nf, 2.5e-3);
    try testing.expectApproxEqAbs(@as(f64, 0.58), @as(f64, @floatFromInt(same_ab)) / nf, 2.5e-3);
    try testing.expectApproxEqAbs(@as(f64, 0.58), @as(f64, @floatFromInt(same_ac)) / nf, 2.5e-3);
    for (buckets) |x| try testing.expectApproxEqAbs(@as(f64, 1.0 / 16.0), @as(f64, @floatFromInt(x)) / nf, 2e-3);
    // The same (seed, step, site, element) gives the same value.
    try testing.expectEqual(Dropout.init(42).at(5, 1).uniform(777), a.uniform(777));
}
