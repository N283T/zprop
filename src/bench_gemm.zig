//! `zig build bench-gemm -Doptimize=ReleaseFast [-- THREADS]`: throughput
//! of the matrix products of a training step (shapes of a batch of 64
//! ChEMBL molecules with chemprop's default sizes).

const std = @import("std");
const gemm = @import("gemm.zig");
const Team = @import("team.zig").Team;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const threads: usize = if (args.len > 1) try std.fmt.parseInt(usize, args[1], 10) else 1;
    const team = try Team.init(gpa, io, threads);
    defer team.deinit();
    var ws = try gemm.Workspace(f32).init(gpa, team.count());
    defer ws.deinit();
    const O = gemm.Operand(f32);
    // n x k times k x m; ta/tb: transposed operands.
    const shapes = [_]struct { n: usize, k: usize, m: usize, ta: bool, tb: bool, name: []const u8 }{
        .{ .n = 3700, .k = 300, .m = 300, .ta = false, .tb = true, .name = "X W^T (W_h)" },
        .{ .n = 3700, .k = 86, .m = 300, .ta = false, .tb = true, .name = "X W^T (W_i)" },
        .{ .n = 1700, .k = 372, .m = 300, .ta = false, .tb = true, .name = "X W^T (W_o)" },
        .{ .n = 3700, .k = 300, .m = 300, .ta = false, .tb = false, .name = "dY W (W_h)" },
        .{ .n = 300, .k = 3700, .m = 300, .ta = true, .tb = false, .name = "dY^T X (W_h)" },
        .{ .n = 300, .k = 3700, .m = 86, .ta = true, .tb = false, .name = "dY^T X (W_i)" },
        .{ .n = 64, .k = 300, .m = 300, .ta = false, .tb = true, .name = "FFN" },
    };
    var prng: std.Random.DefaultPrng = .init(1);
    const r = prng.random();
    for (shapes) |s| {
        const a = try gpa.alloc(f32, s.n * s.k);
        defer gpa.free(a);
        const b = try gpa.alloc(f32, s.k * s.m);
        defer gpa.free(b);
        const c = try gpa.alloc(f32, s.n * s.m);
        defer gpa.free(c);
        for (a) |*x| x.* = r.float(f32) - 0.5;
        for (b) |*x| x.* = r.float(f32) - 0.5;
        const oa = if (s.ta) O.transposeOf(a, s.k, s.n) else O.of(a, s.n, s.k);
        const ob = if (s.tb) O.transposeOf(b, s.m, s.k) else O.of(b, s.k, s.m);
        const reps: usize = 40;
        var best: f64 = std.math.inf(f64);
        for (0..5) |_| {
            const t0 = std.Io.Clock.Timestamp.now(io, .awake);
            for (0..reps) |_| try gemm.gemm(f32, team, &ws, gemm.Out(f32).of(c, s.n, s.m), oa, ob, .zero, null);
            const dt = @as(f64, @floatFromInt(t0.untilNow(io).raw.nanoseconds)) / 1e9 / @as(f64, @floatFromInt(reps));
            best = @min(best, dt);
        }
        const gflops = 2.0 * @as(f64, @floatFromInt(s.n * s.k * s.m)) / best / 1e9;
        std.debug.print("{s:<14} {d:>5}x{d:>5}x{d:>4}  {d:>7.3} ms  {d:>6.1} GFLOP/s\n", .{ s.name, s.n, s.k, s.m, best * 1e3, gflops });
    }
}
