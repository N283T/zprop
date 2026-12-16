//! Matrix products for the forward and backward passes: `C = op(A) op(B)`,
//! where each operand is read straight or transposed from row-major
//! storage (`Operand`), so that `X W^T` (a linear layer), `dY W` (its input
//! gradient) and `dY^T X` (its weight gradient) need no transposed copies.
//!
//! The usual blocked scheme: blocks of A and B are packed into
//! micro-panels (`MR` rows of A, `NR` columns of B, `KC` deep) and a
//! register-blocked micro-kernel accumulates an `MR x NR` tile of C.
//!
//! Every element of C is one chain of fused multiply-adds over `k` in
//! order, starting from zero, the bias or the old value of C: the k
//! blocks continue the chain (the kernel loads the partial sums back), so
//! the result does not depend on the block sizes, on how C is split into
//! tiles or on which thread computes a tile. A product therefore gives the
//! same bits for any thread count, and the same bits as the naive loop
//! `c = fma(a[k], b[k], c)` for `k = 0, 1, ...` (`reference`), which the
//! tests check.
//!
//! Two micro-kernels compute that chain: a SIMD one (`@Vector` fused
//! multiply-adds, any target) and, on Apple chips with the Scalable Matrix
//! Extension (M4 and later), one built on SME's outer-product instruction
//! `FMOPA` (f32), whose per-element fused multiply-add gives the same bits
//! as the SIMD kernel, many times faster. The choice is made at run time
//! (`sysctl hw.optional.arm.FEAT_SME` and a 512-bit streaming vector
//! length, read with `RDSVL`) and never changes a result.

const std = @import("std");
const builtin = @import("builtin");
const Team = @import("team.zig").Team;

/// Whether the target has fused multiply-add instructions. Without them
/// (`x86_64` baseline) the kernel multiplies and adds separately, because
/// `@mulAdd` would be a software call per element; results then differ
/// from FMA machines in the last bits.
pub const has_fma = switch (builtin.cpu.arch) {
    .aarch64, .aarch64_be => true,
    .x86_64 => builtin.cpu.has(.x86, .fma),
    else => false,
};

inline fn madd(comptime V: type, a: V, b: V, c: V) V {
    return if (has_fma) @mulAdd(V, a, b, c) else a * b + c;
}

/// A matrix operand: element `(r, c)` is `data[r * ld + c]`, or
/// `data[c * ld + r]` when `trans` (the transpose of a row-major matrix
/// with leading dimension `ld`).
pub fn Operand(comptime T: type) type {
    return struct {
        data: []const T,
        rows: usize,
        cols: usize,
        ld: usize,
        trans: bool = false,

        const Self = @This();

        /// A row-major `rows x cols` matrix.
        pub fn of(data: []const T, rows: usize, cols: usize) Self {
            std.debug.assert(data.len >= rows * cols);
            return .{ .data = data, .rows = rows, .cols = cols, .ld = cols };
        }

        /// The transpose of a row-major `rows x cols` matrix (so the
        /// operand is `cols x rows`).
        pub fn transposeOf(data: []const T, rows: usize, cols: usize) Self {
            std.debug.assert(data.len >= rows * cols);
            return .{ .data = data, .rows = cols, .cols = rows, .ld = cols, .trans = true };
        }

        inline fn at(self: Self, r: usize, c: usize) T {
            return if (self.trans) self.data[c * self.ld + r] else self.data[r * self.ld + c];
        }
    };
}

/// What C starts from.
pub const Init = enum { zero, accumulate };

pub const Variant = enum { simd, sme };

/// Targets the SME kernel is built for (Apple aarch64; the kernel is
/// inline assembly and never compiled elsewhere).
const sme_target = builtin.cpu.arch == .aarch64 and builtin.os.tag == .macos;

/// Whether this process may use the SME kernel: an Apple aarch64 build
/// on a chip that has SME (f32 only).
pub fn smeAvailable() bool {
    if (comptime !sme_target) return false;
    if (sme_disabled) return false;
    const S = struct {
        var state: std.atomic.Value(u8) = .init(0); // 0 unknown, 1 no, 2 yes
        extern "c" fn sysctlbyname(name: [*:0]const u8, oldp: ?*anyopaque, oldlenp: ?*usize, newp: ?*anyopaque, newlen: usize) c_int;
    };
    switch (S.state.load(.monotonic)) {
        1 => return false,
        2 => return true,
        else => {},
    }
    var v: u32 = 0;
    var len: usize = @sizeOf(u32);
    var ok = S.sysctlbyname("hw.optional.arm.FEAT_SME", &v, &len, null, 0) == 0 and v != 0;
    // The kernel is written for a 512-bit streaming vector length (16
    // floats per vector, 16 x 16 tiles), the M4's.
    if (ok) ok = streamingVectorBytes() == 64;
    S.state.store(if (ok) 2 else 1, .monotonic);
    return ok;
}

/// `RDSVL`: the streaming vector length in bytes (valid outside streaming
/// mode on a chip with SME).
fn streamingVectorBytes() usize {
    return asm volatile (
        \\ .arch_extension sme
        \\ rdsvl %[out], #1
        : [out] "=r" (-> usize),
    );
}

/// For tests and timings: use the SIMD kernel even where SME exists.
pub var sme_disabled: bool = false;

fn Kernel(comptime T: type, comptime variant: Variant) type {
    return struct {
        const vlen: usize = blk: {
            const bits: usize = switch (builtin.cpu.arch) {
                .x86_64 => if (builtin.cpu.has(.x86, .avx512f)) 512 else if (builtin.cpu.has(.x86, .avx)) 256 else 128,
                else => 128,
            };
            break :blk bits / (8 * @sizeOf(T));
        };
        const V = @Vector(vlen, T);
        /// Registers: MR * NV accumulators, NV for B, a few for A.
        const NV: usize = 2;
        const NR: usize = if (variant == .sme) 32 else NV * vlen;
        const MR: usize = if (variant == .sme) 32 else switch (builtin.cpu.arch) {
            .aarch64, .aarch64_be => 12,
            .x86_64 => if (builtin.cpu.has(.x86, .avx512f)) 12 else if (builtin.cpu.has(.x86, .avx)) 6 else 4,
            else => 4,
        };
        const KC: usize = if (variant == .sme) 512 else 256;
        const MC: usize = if (variant == .sme) MR * 4 else MR * 8;

        /// `acc += Ap * Bp` over `kc`, Ap packed `MR` wide, Bp `NR` wide.
        inline fn microStep(ap: [*]const T, bp: [*]const T, acc: *[MR][NV]V) void {
            var b: [NV]V = undefined;
            inline for (0..NV) |v| b[v] = bp[v * vlen ..][0..vlen].*;
            inline for (0..MR) |r| {
                const s: V = @splat(ap[r]);
                inline for (0..NV) |v| acc[r][v] = madd(V, s, b[v], acc[r][v]);
            }
        }

        inline fn micro(kc: usize, ap: [*]const T, bp: [*]const T, acc: *[MR][NV]V) void {
            @setEvalBranchQuota(4000);
            var a_ptr = ap;
            var b_ptr = bp;
            var k: usize = 0;
            while (k + 4 <= kc) : (k += 4) {
                inline for (0..4) |u| microStep(a_ptr + u * MR, b_ptr + u * NR, acc);
                a_ptr += 4 * MR;
                b_ptr += 4 * NR;
            }
            while (k < kc) : (k += 1) {
                microStep(a_ptr, b_ptr, acc);
                a_ptr += MR;
                b_ptr += NR;
            }
        }
    };
}

/// The output: `rows x cols` with leading dimension `ld`.
pub fn Out(comptime T: type) type {
    return struct {
        data: []T,
        rows: usize,
        cols: usize,
        ld: usize,

        pub fn of(data: []T, rows: usize, cols: usize) @This() {
            std.debug.assert(data.len >= rows * cols);
            return .{ .data = data, .rows = rows, .cols = cols, .ld = cols };
        }
    };
}

/// Packing buffers: one block of A per worker, and all of B (packed once
/// per product, shared by the workers).
pub fn Workspace(comptime T: type) type {
    return struct {
        a: [][]align(64) T,
        b: []align(64) T = &.{},
        gpa: std.mem.Allocator,

        const a_len = @max(Kernel(T, .simd).MC * Kernel(T, .simd).KC, Kernel(T, .sme).MC * Kernel(T, .sme).KC);

        pub fn init(gpa: std.mem.Allocator, workers: usize) !@This() {
            const a = try gpa.alloc([]align(64) T, workers);
            errdefer gpa.free(a);
            var done: usize = 0;
            errdefer for (a[0..done]) |x| gpa.free(x);
            for (a) |*x| {
                x.* = try gpa.alignedAlloc(T, .@"64", a_len);
                done += 1;
            }
            return .{ .a = a, .gpa = gpa };
        }

        pub fn deinit(self: *@This()) void {
            for (self.a) |x| self.gpa.free(x);
            self.gpa.free(self.a);
            self.gpa.free(self.b);
        }

        fn packedB(self: *@This(), n: usize) ![]align(64) T {
            if (self.b.len < n) {
                self.gpa.free(self.b);
                self.b = &.{};
                self.b = try self.gpa.alignedAlloc(T, .@"64", n + n / 4);
            }
            return self.b[0..n];
        }
    };
}

/// `C = init + op(A) op(B)`, plus `bias` on every row when given (added
/// first, so each element is `fma(..., fma(a0, b0, bias))`). Runs on
/// `team` when it is given and the product is large enough. Allocates
/// only to grow the shared buffer for B.
pub fn gemm(
    comptime T: type,
    team: ?*Team,
    ws: *Workspace(T),
    c: Out(T),
    a: Operand(T),
    b: Operand(T),
    init: Init,
    bias: ?[]const T,
) error{OutOfMemory}!void {
    if (T == f32 and sme_target and smeAvailable()) return gemmWith(T, .sme, team, ws, c, a, b, init, bias);
    return gemmWith(T, .simd, team, ws, c, a, b, init, bias);
}

fn gemmWith(
    comptime T: type,
    comptime variant: Variant,
    team: ?*Team,
    ws: *Workspace(T),
    c: Out(T),
    a: Operand(T),
    b: Operand(T),
    init: Init,
    bias: ?[]const T,
) error{OutOfMemory}!void {
    std.debug.assert(a.cols == b.rows and c.rows == a.rows and c.cols == b.cols);
    if (bias) |bb| std.debug.assert(bb.len == c.cols);
    const K = Kernel(T, variant);
    const n = c.rows;
    const m = c.cols;
    if (n == 0 or m == 0) return;
    const kk = a.cols;
    if (kk == 0) {
        startC(T, c, 0, n, 0, m, init, bias);
        return;
    }
    const panels = (m + K.NR - 1) / K.NR;
    const bp = try ws.packedB(panels * kk * K.NR);
    const flops = n * m * kk;
    const parallel: ?*Team = if (team) |t| (if (t.count() > 1 and flops >= 1 << 18) t else null) else null;

    // B, once: panel p holds columns p*NR.. for every k.
    const PackCtx = struct {
        b: Operand(T),
        bp: []T,
        kk: usize,
        fn task(ctx: @This(), _: usize, p: usize) void {
            const cols = @min(K.NR, ctx.b.cols - p * K.NR);
            packPanelB(T, variant, ctx.bp[p * ctx.kk * K.NR ..][0 .. ctx.kk * K.NR], ctx.b, p * K.NR, cols);
        }
    };
    const pack: PackCtx = .{ .b = b, .bp = bp, .kk = kk };
    if (parallel) |t| t.run(panels, pack, PackCtx.task) else for (0..panels) |p| PackCtx.task(pack, 0, p);

    const workers = if (parallel) |t| (if (variant == .sme) @min(t.count(), sme_threads) else t.count()) else 1;
    var mc: usize = K.MC;
    if (parallel != null) {
        while (mc > K.MR and ((n + mc - 1) / mc) * ((m + K.NR - 1) / K.NR) < 2 * workers) {
            mc = @max(K.MR, roundUp(mc / 2, K.MR));
        }
    }
    const row_tiles = (n + mc - 1) / mc;
    // Column tiles: narrower when there are few row tiles, so that a
    // product with a short C (a weight gradient) still has enough tasks.
    var nc: usize = roundUp(m, K.NR);
    if (parallel != null and row_tiles < 2 * workers) {
        const want = (2 * workers + row_tiles - 1) / row_tiles;
        nc = @max(K.NR, roundUp((m + want - 1) / want, K.NR));
    }
    const col_tiles = (m + nc - 1) / nc;
    const Ctx = struct {
        c: Out(T),
        a: Operand(T),
        bp: []const T,
        init: Init,
        bias: ?[]const T,
        ws: *Workspace(T),
        mc: usize,
        nc: usize,
        col_tiles: usize,
        fn task(ctx: @This(), worker: usize, i: usize) void {
            const ic = (i / ctx.col_tiles) * ctx.mc;
            const jc = (i % ctx.col_tiles) * ctx.nc;
            macroTile(T, variant, ctx, ctx.ws.a[worker], ic, jc);
        }
    };
    const ctx: Ctx = .{ .c = c, .a = a, .bp = bp, .init = init, .bias = bias, .ws = ws, .mc = mc, .nc = nc, .col_tiles = col_tiles };
    const tiles = row_tiles * col_tiles;
    const t = parallel orelse {
        for (0..tiles) |i| Ctx.task(ctx, 0, i);
        return;
    };
    if (variant == .sme and t.count() > sme_threads) {
        // A few threads saturate the chip's SME units; more only contend.
        // At most `sme_threads` workers take tiles from a shared counter
        // (which tile goes where never changes a result).
        const Shared = struct {
            ctx: Ctx,
            next: *std.atomic.Value(usize),
            tiles: usize,
            fn task(sh: @This(), worker: usize, _: usize) void {
                while (true) {
                    const i = sh.next.fetchAdd(1, .monotonic);
                    if (i >= sh.tiles) return;
                    Ctx.task(sh.ctx, worker, i);
                }
            }
        };
        var next: std.atomic.Value(usize) = .init(0);
        t.run(@min(sme_threads, tiles), Shared{ .ctx = ctx, .next = &next, .tiles = tiles }, Shared.task);
        return;
    }
    t.run(tiles, ctx, Ctx.task);
}

/// Workers that run SME products at the same time.
pub var sme_threads: usize = 4;

fn roundUp(x: usize, to: usize) usize {
    return (x + to - 1) / to * to;
}

fn startC(comptime T: type, c: Out(T), r0: usize, r1: usize, c0: usize, c1: usize, init: Init, bias: ?[]const T) void {
    for (r0..r1) |r| {
        const row = c.data[r * c.ld ..][c0..c1];
        switch (init) {
            .zero => if (bias) |bb| @memcpy(row, bb[c0..c1]) else @memset(row, 0),
            .accumulate => if (bias) |bb| for (row, bb[c0..c1]) |*x, y| {
                x.* += y;
            },
        }
    }
}

fn macroTile(comptime T: type, comptime variant: Variant, ctx: anytype, abuf: []T, ic: usize, jc: usize) void {
    const K = Kernel(T, variant);
    const c = ctx.c;
    const mc = @min(ctx.mc, c.rows - ic);
    const ncols = @min(ctx.nc, c.cols - jc);
    // Starting from zero, the first k block need not read C: the kernels
    // start their accumulators at zero (the same sums, without zeroing C
    // and loading it back).
    const from_zero = ctx.init == .zero and ctx.bias == null;
    if (!from_zero) startC(T, c, ic, ic + mc, jc, jc + ncols, ctx.init, ctx.bias);
    const kk = ctx.a.cols;
    var pc: usize = 0;
    while (pc < kk) : (pc += K.KC) {
        const kc = @min(K.KC, kk - pc);
        const load_c = !(from_zero and pc == 0);
        packA(T, variant, abuf, ctx.a, ic, mc, pc, kc);
        if (variant == .sme) {
            const na = (mc + K.MR - 1) / K.MR;
            const nb = (ncols + K.NR - 1) / K.NR;
            smeBlock(c.data.ptr + ic * c.ld + jc, c.ld, abuf.ptr, kc * K.MR * 4, na, mc - (na - 1) * K.MR, ctx.bp.ptr + (jc / K.NR) * kk * K.NR + pc * K.NR, kk * K.NR * 4, nb, ncols - (nb - 1) * K.NR, kc, load_c);
            continue;
        }
        var jr: usize = 0;
        while (jr < ncols) : (jr += K.NR) {
            const nr = @min(K.NR, ncols - jr);
            const bp = ctx.bp.ptr + ((jc + jr) / K.NR) * kk * K.NR + pc * K.NR;
            var ir: usize = 0;
            while (ir < mc) : (ir += K.MR) {
                const mr = @min(K.MR, mc - ir);
                const ap = abuf.ptr + (ir / K.MR) * kc * K.MR;
                tile(T, variant, c, ic + ir, mr, jc + jr, nr, kc, ap, bp, load_c);
            }
        }
    }
}

/// The SME kernel over a block of 32 x 32 tiles of C: `nb` panels of B
/// (stride `b_stride` bytes) times `na` panels of A (stride `a_stride`
/// bytes), `kc` deep, the tiles of C starting at `c` (row stride `ld`
/// floats); the last A panel has `rows_last` valid rows and the last B
/// panel `cols_last` valid columns (the packed panels are zero beyond).
/// One entry into streaming mode for the whole block. Every tile is loaded
/// (unless `load_c` is false: then it starts from zero) from C into the
/// four 16 x 16 tiles of ZA (rows 0-15: za0 and za1,
/// rows 16-31: za2 and za3; columns 0-15 and 16-31), gets `kc` outer
/// products and is stored back, with predicates and row counts that keep
/// every access inside C.
fn smeBlock(c: [*]f32, ld: usize, ap: [*]const f32, a_stride: usize, na: usize, rows_last: usize, bp: [*]const f32, b_stride: usize, nb: usize, cols_last: usize, kc: usize, load_c: bool) void {
    asm volatile (
        \\ .arch_extension sme
        \\ smstart
        \\ ptrue p0.s
        \\ lsl x14, %[ld], #2
        \\ mov x19, %[c]
        \\ mov x20, %[bp]
        \\ mov x21, %[nb]
        \\30:
        \\ mov x26, #32
        \\ cmp x21, #1
        \\ ubfx x17, %[pk], #32, #31
        \\ csel x26, x17, x26, eq
        \\ mov x27, #16
        \\ whilelt p1.s, xzr, x26
        \\ whilelt p2.s, x27, x26
        \\ mov x22, %[ap]
        \\ mov x23, x19
        \\ mov x24, %[na]
        \\31:
        \\ mov x25, #32
        \\ cmp x24, #1
        \\ and x17, %[pk], #0xffffffff
        \\ csel x25, x17, x25, eq
        \\ mov x27, #16
        \\ cmp x25, #16
        \\ csel x27, x25, x27, lt
        \\ sub x28, x25, x27
        \\ zero {za}
        \\ tbz %[pk], #63, 25f
        \\ mov x9, x23
        \\ mov w12, #0
        \\ cbz x27, 6f
        \\16:
        \\ ld1w {za0h.s[w12, 0]}, p1/z, [x9]
        \\ add x13, x9, #64
        \\ ld1w {za1h.s[w12, 0]}, p2/z, [x13]
        \\ add x9, x9, x14
        \\ add w12, w12, #1
        \\ cmp x12, x27
        \\ b.lt 16b
        \\6:
        \\ add x16, x23, x14, lsl #4
        \\ mov x9, x16
        \\ mov w12, #0
        \\ cbz x28, 7f
        \\17:
        \\ ld1w {za2h.s[w12, 0]}, p1/z, [x9]
        \\ add x13, x9, #64
        \\ ld1w {za3h.s[w12, 0]}, p2/z, [x13]
        \\ add x9, x9, x14
        \\ add w12, w12, #1
        \\ cmp x12, x28
        \\ b.lt 17b
        \\7:
        \\25:
        \\ mov x9, x22
        \\ mov x10, x20
        \\ mov x11, %[kc]
        \\ cmp x11, #4
        \\ b.lt 5f
        \\4:
        \\ ld1w {z0.s}, p0/z, [x9]
        \\ ld1w {z1.s}, p0/z, [x9, #1, mul vl]
        \\ ld1w {z2.s}, p0/z, [x10]
        \\ ld1w {z3.s}, p0/z, [x10, #1, mul vl]
        \\ ld1w {z4.s}, p0/z, [x9, #2, mul vl]
        \\ ld1w {z5.s}, p0/z, [x9, #3, mul vl]
        \\ ld1w {z6.s}, p0/z, [x10, #2, mul vl]
        \\ ld1w {z7.s}, p0/z, [x10, #3, mul vl]
        \\ fmopa za0.s, p0/m, p0/m, z0.s, z2.s
        \\ fmopa za1.s, p0/m, p0/m, z0.s, z3.s
        \\ fmopa za2.s, p0/m, p0/m, z1.s, z2.s
        \\ fmopa za3.s, p0/m, p0/m, z1.s, z3.s
        \\ ld1w {z8.s}, p0/z, [x9, #4, mul vl]
        \\ ld1w {z9.s}, p0/z, [x9, #5, mul vl]
        \\ ld1w {z10.s}, p0/z, [x10, #4, mul vl]
        \\ ld1w {z11.s}, p0/z, [x10, #5, mul vl]
        \\ fmopa za0.s, p0/m, p0/m, z4.s, z6.s
        \\ fmopa za1.s, p0/m, p0/m, z4.s, z7.s
        \\ fmopa za2.s, p0/m, p0/m, z5.s, z6.s
        \\ fmopa za3.s, p0/m, p0/m, z5.s, z7.s
        \\ ld1w {z12.s}, p0/z, [x9, #6, mul vl]
        \\ ld1w {z13.s}, p0/z, [x9, #7, mul vl]
        \\ ld1w {z14.s}, p0/z, [x10, #6, mul vl]
        \\ ld1w {z15.s}, p0/z, [x10, #7, mul vl]
        \\ fmopa za0.s, p0/m, p0/m, z8.s, z10.s
        \\ fmopa za1.s, p0/m, p0/m, z8.s, z11.s
        \\ fmopa za2.s, p0/m, p0/m, z9.s, z10.s
        \\ fmopa za3.s, p0/m, p0/m, z9.s, z11.s
        \\ fmopa za0.s, p0/m, p0/m, z12.s, z14.s
        \\ fmopa za1.s, p0/m, p0/m, z12.s, z15.s
        \\ fmopa za2.s, p0/m, p0/m, z13.s, z14.s
        \\ fmopa za3.s, p0/m, p0/m, z13.s, z15.s
        \\ add x9, x9, #512
        \\ add x10, x10, #512
        \\ sub x11, x11, #4
        \\ cmp x11, #4
        \\ b.ge 4b
        \\5:
        \\ cbz x11, 2f
        \\1:
        \\ ld1w {z0.s}, p0/z, [x9]
        \\ ld1w {z1.s}, p0/z, [x9, #1, mul vl]
        \\ ld1w {z2.s}, p0/z, [x10]
        \\ ld1w {z3.s}, p0/z, [x10, #1, mul vl]
        \\ fmopa za0.s, p0/m, p0/m, z0.s, z2.s
        \\ fmopa za1.s, p0/m, p0/m, z0.s, z3.s
        \\ fmopa za2.s, p0/m, p0/m, z1.s, z2.s
        \\ fmopa za3.s, p0/m, p0/m, z1.s, z3.s
        \\ add x9, x9, #128
        \\ add x10, x10, #128
        \\ subs x11, x11, #1
        \\ b.ne 1b
        \\2:
        \\ mov x9, x23
        \\ mov w12, #0
        \\ cbz x27, 8f
        \\18:
        \\ st1w {za0h.s[w12, 0]}, p1, [x9]
        \\ add x13, x9, #64
        \\ st1w {za1h.s[w12, 0]}, p2, [x13]
        \\ add x9, x9, x14
        \\ add w12, w12, #1
        \\ cmp x12, x27
        \\ b.lt 18b
        \\8:
        \\ add x16, x23, x14, lsl #4
        \\ mov x9, x16
        \\ mov w12, #0
        \\ cbz x28, 9f
        \\19:
        \\ st1w {za2h.s[w12, 0]}, p1, [x9]
        \\ add x13, x9, #64
        \\ st1w {za3h.s[w12, 0]}, p2, [x13]
        \\ add x9, x9, x14
        \\ add w12, w12, #1
        \\ cmp x12, x28
        \\ b.lt 19b
        \\9:
        \\ add x22, x22, %[as]
        \\ add x23, x23, x14, lsl #5
        \\ subs x24, x24, #1
        \\ b.ne 31b
        \\ add x20, x20, %[bs]
        \\ add x19, x19, #128
        \\ subs x21, x21, #1
        \\ b.ne 30b
        \\ smstop
        :
        : [c] "r" (c),
          [ld] "r" (ld),
          [ap] "r" (ap),
          [as] "r" (a_stride),
          [na] "r" (na),
          [bp] "r" (bp),
          [bs] "r" (b_stride),
          [nb] "r" (nb),
          [kc] "r" (kc),
          [pk] "r" (rows_last | (cols_last << 32) | (@as(usize, @intFromBool(load_c)) << 63)),
        : .{ .x9 = true, .x10 = true, .x11 = true, .x12 = true, .x13 = true, .x14 = true, .x16 = true, .x17 = true, .x19 = true, .x20 = true, .x21 = true, .x22 = true, .x23 = true, .x24 = true, .x25 = true, .x26 = true, .x27 = true, .x28 = true, .memory = true, .nzcv = true, .v0 = true, .v1 = true, .v2 = true, .v3 = true, .v4 = true, .v5 = true, .v6 = true, .v7 = true, .v8 = true, .v9 = true, .v10 = true, .v11 = true, .v12 = true, .v13 = true, .v14 = true, .v15 = true, .v16 = true, .v17 = true, .v18 = true, .v19 = true, .v20 = true, .v21 = true, .v22 = true, .v23 = true, .v24 = true, .v25 = true, .v26 = true, .v27 = true, .v28 = true, .v29 = true, .v30 = true, .v31 = true });
}

/// One `MR x NR` tile of C (or a smaller edge tile): load, accumulate,
/// store.
inline fn tile(comptime T: type, comptime variant: Variant, c: Out(T), r0: usize, mr: usize, c0: usize, nr: usize, kc: usize, ap: [*]const T, bp: [*]const T, load_c: bool) void {
    const K = Kernel(T, variant);
    var acc: [K.MR][K.NV]K.V = undefined;
    if (!load_c) {
        acc = @splat(@splat(@splat(0)));
        K.micro(kc, ap, bp, &acc);
        if (mr == K.MR and nr == K.NR) {
            inline for (0..K.MR) |r| {
                const row = c.data.ptr + (r0 + r) * c.ld + c0;
                inline for (0..K.NV) |v| row[v * K.vlen ..][0..K.vlen].* = acc[r][v];
            }
            return;
        }
        var buf: [K.MR][K.NR]T = undefined;
        inline for (0..K.MR) |r| {
            inline for (0..K.NV) |v| buf[r][v * K.vlen ..][0..K.vlen].* = acc[r][v];
        }
        for (0..mr) |r| @memcpy(c.data[(r0 + r) * c.ld + c0 ..][0..nr], buf[r][0..nr]);
        return;
    }
    if (mr == K.MR and nr == K.NR) {
        inline for (0..K.MR) |r| {
            const row = c.data.ptr + (r0 + r) * c.ld + c0;
            inline for (0..K.NV) |v| acc[r][v] = row[v * K.vlen ..][0..K.vlen].*;
        }
        K.micro(kc, ap, bp, &acc);
        inline for (0..K.MR) |r| {
            const row = c.data.ptr + (r0 + r) * c.ld + c0;
            inline for (0..K.NV) |v| row[v * K.vlen ..][0..K.vlen].* = acc[r][v];
        }
        return;
    }
    var buf: [K.MR][K.NR]T = @splat(@splat(0));
    for (0..mr) |r| @memcpy(buf[r][0..nr], c.data[(r0 + r) * c.ld + c0 ..][0..nr]);
    inline for (0..K.MR) |r| {
        inline for (0..K.NV) |v| acc[r][v] = buf[r][v * K.vlen ..][0..K.vlen].*;
    }
    K.micro(kc, ap, bp, &acc);
    inline for (0..K.MR) |r| {
        inline for (0..K.NV) |v| buf[r][v * K.vlen ..][0..K.vlen].* = acc[r][v];
    }
    for (0..mr) |r| @memcpy(c.data[(r0 + r) * c.ld + c0 ..][0..nr], buf[r][0..nr]);
}

/// Packs rows `r0..r0+mr` and depth `k0..k0+kc` of A into panels of `MR`
/// rows: `dst[panel][k][r]`, zero rows past the end.
fn packA(comptime T: type, comptime variant: Variant, dst: []T, a: Operand(T), r0: usize, mr: usize, k0: usize, kc: usize) void {
    const K = Kernel(T, variant);
    var p: usize = 0;
    while (p < mr) : (p += K.MR) {
        const rows = @min(K.MR, mr - p);
        const panel = dst[(p / K.MR) * kc * K.MR ..][0 .. kc * K.MR];
        if (a.trans) {
            // A(r, k) = data[k * ld + r]: MR consecutive values per k.
            for (0..kc) |k| {
                const src = a.data[(k0 + k) * a.ld + r0 + p ..];
                const d = panel[k * K.MR ..][0..K.MR];
                @memcpy(d[0..rows], src[0..rows]);
                @memset(d[rows..], 0);
            }
        } else {
            // A row-major: a transpose, in 4 x 4 blocks.
            var r: usize = 0;
            while (r + 4 <= rows) : (r += 4) {
                const base = a.data.ptr + (r0 + p + r) * a.ld + k0;
                var k: usize = 0;
                while (k + 4 <= kc) : (k += 4) {
                    const t = transpose4(T, .{
                        (base + k)[0..4].*,
                        (base + a.ld + k)[0..4].*,
                        (base + 2 * a.ld + k)[0..4].*,
                        (base + 3 * a.ld + k)[0..4].*,
                    });
                    inline for (0..4) |j| panel[(k + j) * K.MR + r ..][0..4].* = t[j];
                }
                while (k < kc) : (k += 1) {
                    inline for (0..4) |i| panel[k * K.MR + r + i] = base[i * a.ld + k];
                }
            }
            while (r < K.MR) : (r += 1) {
                if (r < rows) {
                    const src = a.data[(r0 + p + r) * a.ld + k0 ..][0..kc];
                    for (src, 0..) |x, k| panel[k * K.MR + r] = x;
                } else {
                    for (0..kc) |k| panel[k * K.MR + r] = 0;
                }
            }
        }
    }
}

fn transpose4(comptime T: type, v: [4]@Vector(4, T)) [4]@Vector(4, T) {
    const lo01 = @shuffle(T, v[0], v[1], [4]i32{ 0, -1, 1, -2 });
    const lo23 = @shuffle(T, v[2], v[3], [4]i32{ 0, -1, 1, -2 });
    const hi01 = @shuffle(T, v[0], v[1], [4]i32{ 2, -3, 3, -4 });
    const hi23 = @shuffle(T, v[2], v[3], [4]i32{ 2, -3, 3, -4 });
    return .{
        @shuffle(T, lo01, lo23, [4]i32{ 0, 1, -1, -2 }),
        @shuffle(T, lo01, lo23, [4]i32{ 2, 3, -3, -4 }),
        @shuffle(T, hi01, hi23, [4]i32{ 0, 1, -1, -2 }),
        @shuffle(T, hi01, hi23, [4]i32{ 2, 3, -3, -4 }),
    };
}

/// Packs columns `c0..c0+cols` of B, every k, into one panel of `NR`
/// columns: `dst[k][c]`, zero columns past `cols`.
fn packPanelB(comptime T: type, comptime variant: Variant, dst: []T, b: Operand(T), c0: usize, cols: usize) void {
    const K = Kernel(T, variant);
    const kk = b.rows;
    if (!b.trans) {
        for (0..kk) |k| {
            const src = b.data[k * b.ld + c0 ..];
            const d = dst[k * K.NR ..][0..K.NR];
            @memcpy(d[0..cols], src[0..cols]);
            @memset(d[cols..], 0);
        }
    } else {
        // B(k, c) = data[c * ld + k]: a row of the stored matrix per column.
        var cc: usize = 0;
        while (cc + 4 <= cols) : (cc += 4) {
            const b0 = b.data.ptr + (c0 + cc) * b.ld;
            var k: usize = 0;
            while (k + 4 <= kk) : (k += 4) {
                const t = transpose4(T, .{
                    (b0 + k)[0..4].*,
                    (b0 + b.ld + k)[0..4].*,
                    (b0 + 2 * b.ld + k)[0..4].*,
                    (b0 + 3 * b.ld + k)[0..4].*,
                });
                inline for (0..4) |j| dst[(k + j) * K.NR + cc ..][0..4].* = t[j];
            }
            while (k < kk) : (k += 1) {
                inline for (0..4) |i| dst[k * K.NR + cc + i] = b0[i * b.ld + k];
            }
        }
        while (cc < cols) : (cc += 1) {
            const src = b.data[(c0 + cc) * b.ld ..][0..kk];
            for (src, 0..) |x, k| dst[k * K.NR + cc] = x;
        }
        if (cols < K.NR) {
            for (0..kk) |k| @memset(dst[k * K.NR + cols .. k * K.NR + K.NR], 0);
        }
    }
}

/// The naive product with the same arithmetic: for tests.
pub fn reference(comptime T: type, c: Out(T), a: Operand(T), b: Operand(T), init: Init, bias: ?[]const T) void {
    for (0..c.rows) |i| for (0..c.cols) |j| {
        var s: T = switch (init) {
            .zero => 0,
            .accumulate => c.data[i * c.ld + j],
        };
        if (bias) |bb| s += bb[j];
        for (0..a.cols) |k| s = if (has_fma) @mulAdd(T, a.at(i, k), b.at(k, j), s) else a.at(i, k) * b.at(k, j) + s;
        c.data[i * c.ld + j] = s;
    };
}

const testing = std.testing;

fn checkProduct(comptime T: type, team: ?*Team, ws: *Workspace(T), n: usize, k: usize, m: usize, ta: bool, tb: bool, init: Init, with_bias: bool, seed: u64) !void {
    const gpa = testing.allocator;
    var prng: std.Random.DefaultPrng = .init(seed);
    const r = prng.random();
    const a = try gpa.alloc(T, n * k);
    defer gpa.free(a);
    const b = try gpa.alloc(T, k * m);
    defer gpa.free(b);
    const bias = try gpa.alloc(T, m);
    defer gpa.free(bias);
    const c1 = try gpa.alloc(T, n * m);
    defer gpa.free(c1);
    const c2 = try gpa.alloc(T, n * m);
    defer gpa.free(c2);
    for (a) |*x| x.* = r.float(T) - 0.5;
    for (b) |*x| x.* = r.float(T) - 0.5;
    for (bias) |*x| x.* = r.float(T) - 0.5;
    for (c1, c2) |*x, *y| {
        x.* = r.float(T) - 0.5;
        y.* = x.*;
    }
    const oa = if (ta) Operand(T).transposeOf(a, k, n) else Operand(T).of(a, n, k);
    const ob = if (tb) Operand(T).transposeOf(b, m, k) else Operand(T).of(b, k, m);
    const bb: ?[]const T = if (with_bias) bias else null;
    try gemm(T, team, ws, Out(T).of(c1, n, m), oa, ob, init, bb);
    reference(T, Out(T).of(c2, n, m), oa, ob, init, bb);
    // Bit for bit: the same chain of operations per element.
    try testing.expectEqualSlices(T, c2, c1);
}

test "gemm equals the naive chain, bit for bit, with any thread count and either kernel" {
    var threaded: std.Io.Threaded = .init(testing.allocator, .{});
    defer threaded.deinit();
    inline for (.{ f32, f64 }) |T| {
        for ([_]usize{ 1, 3 }) |threads| {
            const team = try Team.init(testing.allocator, threaded.io(), threads);
            defer team.deinit();
            var ws = try Workspace(T).init(testing.allocator, team.count());
            defer ws.deinit();
            const dims = [_][3]usize{ .{ 1, 1, 1 }, .{ 5, 7, 3 }, .{ 9, 13, 37 }, .{ 33, 70, 300 }, .{ 300, 600, 86 }, .{ 130, 1, 17 } };
            var seed: u64 = 1;
            for ([_]bool{ false, true }) |no_sme| for (dims) |d| for ([_]bool{ false, true }) |ta| for ([_]bool{ false, true }) |tb| {
                for ([_]Init{ .zero, .accumulate }) |init| for ([_]bool{ false, true }) |wb| {
                    seed += 1;
                    sme_disabled = no_sme;
                    defer sme_disabled = false;
                    try checkProduct(T, team, &ws, d[0], d[1], d[2], ta, tb, init, wb, seed);
                };
            };
        }
    }
}
