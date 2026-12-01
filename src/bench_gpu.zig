//! Throughput of the GPU matrix products (`zig build bench-gpu`), and
//! their largest difference from the CPU product.

const std = @import("std");
const zp = @import("zchemprop");
const gpu = zp.gpu;
const gemm = zp.gemm;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    var diag: gpu.Diag = .{};
    zp.metal.fast_math = std.c.getenv("FASTMATH") != null;
    const ctx = gpu.Context.init(gpa, &diag) catch |err| {
        std.debug.print("no GPU: {s} ({t})\n", .{ diag.message(), err });
        return;
    };
    defer ctx.deinit();
    std.debug.print("device {s}\n", .{ctx.dev.name()});
    {
        const n: usize = 1 << 24;
        const a = try ctx.buffer(f32, n);
        defer a.deinit();
        const b = try ctx.buffer(f32, n);
        defer b.deinit();
        prof = .init(init.io);
        for (0..2) |_| {
            ctx.prof = &prof;
            ctx.gpu_seconds = 0;
            try ctx.begin();
            for (0..10) |_| {
                ctx.setBuf(b, 0, 0);
                ctx.setBuf(a, 0, 1);
                ctx.setVal(extern struct { n: u32, v: f32 }{ .n = n, .v = 0 }, 2);
                ctx.dispatch1(.copy, n);
            }
            try ctx.commit();
            try ctx.drain();
            ctx.prof = null;
            std.debug.print("copy 64 MB: {d:.1} us, {d:.1} GB/s\n", .{ ctx.gpu_seconds / 10 * 1e6, 8.0 * @as(f64, @floatFromInt(n)) / (ctx.gpu_seconds / 10) / 1e9 });
        }
    }
    try mpsBench(ctx, init.io);
    if (std.c.getenv("GEMM2") != null) return gemm2Bench(gpa, init.io);
    for ([_]usize{ 1, 1 << 20 }) |n| {
        const a = try ctx.buffer(f32, n);
        defer a.deinit();
        for (0..3) |_| {
            prof = .init(init.io);
            ctx.prof = &prof;
            ctx.gpu_seconds = 0;
            try ctx.begin();
            for (0..200) |_| {
                ctx.setBuf(a, 0, 0);
                ctx.setVal(extern struct { n: u32, v: f32 }{ .n = @intCast(n), .v = 1 }, 1);
                ctx.dispatch1(.fill, n);
            }
            try ctx.commit();
            try ctx.drain();
            ctx.prof = null;
        }
        std.debug.print("fill of {d}: {d:.2} us per dispatch (200 in one command buffer)\n", .{ n, ctx.gpu_seconds / 200 * 1e6 });
    }
    // (M, K, N, ta, tb): products of training steps.
    const shapes = [_]struct { m: usize, k: usize, n: usize, ta: bool, tb: bool }{
        .{ .m = 3500, .k = 86, .n = 300, .ta = false, .tb = true },
        .{ .m = 3500, .k = 300, .n = 300, .ta = false, .tb = true },
        .{ .m = 300, .k = 3500, .n = 300, .ta = true, .tb = false },
        .{ .m = 3500, .k = 300, .n = 300, .ta = false, .tb = false },
        .{ .m = 3500, .k = 600, .n = 600, .ta = false, .tb = true },
        .{ .m = 14000, .k = 2048, .n = 2048, .ta = false, .tb = true },
        .{ .m = 2048, .k = 14000, .n = 2048, .ta = true, .tb = false },
        .{ .m = 14000, .k = 2048, .n = 2048, .ta = false, .tb = false },
        .{ .m = 64, .k = 300, .n = 300, .ta = false, .tb = true },
        .{ .m = 64, .k = 300, .n = 300, .ta = false, .tb = true },
        .{ .m = 64, .k = 16, .n = 64, .ta = false, .tb = true },
        .{ .m = 64, .k = 64, .n = 64, .ta = false, .tb = true },
        .{ .m = 64, .k = 256, .n = 64, .ta = false, .tb = true },
        .{ .m = 640, .k = 300, .n = 640, .ta = false, .tb = true },
        .{ .m = 1, .k = 1, .n = 1, .ta = false, .tb = false },
        .{ .m = 67, .k = 33, .n = 5, .ta = true, .tb = true },
    };
    var prng: std.Random.DefaultPrng = .init(1);
    const r = prng.random();
    for ([_]bool{ false, true }) |dir| for (shapes) |s| {
        const a = try ctx.buffer(f32, s.m * s.k);
        defer a.deinit();
        const b = try ctx.buffer(f32, s.k * s.n);
        defer b.deinit();
        const c = try ctx.buffer(f32, s.m * s.n);
        defer c.deinit();
        const bias_buf = try ctx.buffer(f32, s.n);
        defer bias_buf.deinit();
        for (bias_buf.slice(f32)[0..s.n]) |*x| x.* = r.float(f32) - 0.5;
        for (a.slice(f32)[0 .. s.m * s.k]) |*x| x.* = r.float(f32) - 0.5;
        for (b.slice(f32)[0 .. s.k * s.n]) |*x| x.* = r.float(f32) - 0.5;
        const am: gpu.Mat = if (s.ta) .transposeOf(a, 0, s.k, s.m) else .of(a, 0, s.m, s.k);
        const bm: gpu.Mat = if (s.tb) .transposeOf(b, 0, s.n, s.k) else .of(b, 0, s.k, s.n);
        const reps: usize = 20;
        try ctx.begin();
        try ctx.gemm(.of(c, 0, s.m, s.n), am, bm, .zero, null);
        try ctx.commit();
        try ctx.drain();
        prof = .init(init.io);
        ctx.prof = &prof;
        ctx.gpu_seconds = 0;
        try ctx.begin();
        for (0..reps) |_| try ctx.gemmSplit(.of(c, 0, s.m, s.n), am, bm, if (dir) .bias else .zero, if (dir) .{ .buf = bias_buf } else null, !dir);
        try ctx.commit();
        try ctx.drain();
        ctx.prof = null;
        const sec = ctx.gpu_seconds / @as(f64, @floatFromInt(reps));
        // CPU reference.
        const cc = try gpa.alloc(f32, s.m * s.n);
        defer gpa.free(cc);
        var ws = try gemm.Workspace(f32).init(gpa, 1);
        defer ws.deinit();
        const ao: gemm.Operand(f32) = if (s.ta) .transposeOf(a.slice(f32)[0 .. s.m * s.k], s.k, s.m) else .of(a.slice(f32)[0 .. s.m * s.k], s.m, s.k);
        const bo: gemm.Operand(f32) = if (s.tb) .transposeOf(b.slice(f32)[0 .. s.k * s.n], s.n, s.k) else .of(b.slice(f32)[0 .. s.k * s.n], s.k, s.n);
        // The last repetition: from the bias (the first n values of C) or zero.
        const bias_cpu = try gpa.alloc(f32, s.n);
        defer gpa.free(bias_cpu);
        @memcpy(bias_cpu, bias_buf.slice(f32)[0..s.n]);
        try gemm.gemm(f32, null, &ws, .of(cc, s.m, s.n), ao, bo, .zero, if (dir) bias_cpu else null);
        var worst: f32 = 0;
        for (cc, c.slice(f32)[0 .. s.m * s.n]) |x, y| worst = @max(worst, @abs(x - y) / (@abs(x) + 1e-3 * @sqrt(@as(f32, @floatFromInt(s.k)))));
        const flops = 2.0 * @as(f64, @floatFromInt(s.m * s.n * s.k));
        std.debug.print("{s} {d:>6} x {d:>6} x {d:>6} {s}{s}: {d:>8.1} us  {d:>6.2} TFLOP/s  max rel diff {e:.2}\n", .{ if (dir) "bias, no split" else "split allowed ", s.m, s.k, s.n, if (s.ta) "T" else "N", if (s.tb) "T" else "N", sec * 1e6, flops / sec / 1e12, worst });
    };
}

var prof: zp.profile.Profile = undefined;

fn mpsBench(ctx: *gpu.Context, io: std.Io) !void {
    const m = zp.metal;
    const Id = m.Id;
    const Sel = m.Sel;
    _ = std.c.dlopen("/System/Library/Frameworks/MetalPerformanceShaders.framework/MetalPerformanceShaders", .{ .LAZY = true }) orelse return;
    const dims = [_][3]usize{ .{ 3500, 300, 300 }, .{ 14000, 2048, 2048 }, .{ 64, 300, 300 } };
    for (dims) |d| {
        const M = d[0];
        const K = d[1];
        const N = d[2];
        const a = try ctx.buffer(f32, M * K);
        defer a.deinit();
        const b = try ctx.buffer(f32, K * N);
        defer b.deinit();
        const c = try ctx.buffer(f32, M * N);
        defer c.deinit();
        const desc_cls = m.class("MPSMatrixDescriptor").?;
        const mk = m.send(fn (Id, Sel, usize, usize, usize, u32) callconv(.c) Id);
        const da = mk(desc_cls, m.sel("matrixDescriptorWithRows:columns:rowBytes:dataType:"), M, K, K * 4, 0x10000000 | 32);
        const db = mk(desc_cls, m.sel("matrixDescriptorWithRows:columns:rowBytes:dataType:"), K, N, N * 4, 0x10000000 | 32);
        const dc = mk(desc_cls, m.sel("matrixDescriptorWithRows:columns:rowBytes:dataType:"), M, N, N * 4, 0x10000000 | 32);
        const mat_cls = m.class("MPSMatrix").?;
        const alloc = m.send(fn (Id, Sel) callconv(.c) Id);
        const initm = m.send(fn (Id, Sel, Id, Id) callconv(.c) Id);
        const ma = initm(alloc(mat_cls, m.sel("alloc")), m.sel("initWithBuffer:descriptor:"), a.obj, da);
        const mb = initm(alloc(mat_cls, m.sel("alloc")), m.sel("initWithBuffer:descriptor:"), b.obj, db);
        const mc = initm(alloc(mat_cls, m.sel("alloc")), m.sel("initWithBuffer:descriptor:"), c.obj, dc);
        const mm_cls = m.class("MPSMatrixMultiplication").?;
        const initmm = m.send(fn (Id, Sel, Id, bool, bool, usize, usize, usize, f64, f64) callconv(.c) Id);
        const mm = initmm(alloc(mm_cls, m.sel("alloc")), m.sel("initWithDevice:transposeLeft:transposeRight:resultRows:resultColumns:interiorColumns:alpha:beta:"), ctx.dev.obj, false, false, M, N, K, 1.0, 0.0);
        for (0..2) |_| {
            prof = .init(io);
            ctx.prof = &prof;
            ctx.gpu_seconds = 0;
            try ctx.begin();
            ctx.encoder().end();
            ctx.enc = null;
            for (0..20) |_| m.send(fn (Id, Sel, Id, Id, Id, Id) callconv(.c) void)(mm, m.sel("encodeToCommandBuffer:leftMatrix:rightMatrix:resultMatrix:"), ctx.cb.?.obj, ma, mb, mc);
            ctx.enc = try ctx.cb.?.encoder(&ctx.diag);
            try ctx.commit();
            try ctx.drain();
            ctx.prof = null;
        }
        const sec = ctx.gpu_seconds / 20;
        std.debug.print("MPS {d} x {d} x {d}: {d:.1} us {d:.2} TFLOP/s\n", .{ M, K, N, sec * 1e6, 2.0 * @as(f64, @floatFromInt(M * N * K)) / sec / 1e12 });
    }
}

fn gemm2Bench(gpa: std.mem.Allocator, io: std.Io) !void {
    const m = zp.metal;
    var diag: m.Diag = .{};
    var dev = m.Device.open(@embedFile("shaders/gemm2.metal"), &diag) catch |err| {
        std.debug.print("{s}\n", .{diag.message()});
        return err;
    };
    defer dev.deinit();
    const Variant = struct { suf: []const u8, bm: usize, bn: usize, threads: usize };
    const variants = [_]Variant{
        .{ .suf = "a", .bm = 64, .bn = 64, .threads = 128 },
        .{ .suf = "b", .bm = 64, .bn = 64, .threads = 128 },
        .{ .suf = "c", .bm = 128, .bn = 64, .threads = 256 },
        .{ .suf = "d", .bm = 64, .bn = 128, .threads = 256 },
        .{ .suf = "e", .bm = 128, .bn = 128, .threads = 512 },
        .{ .suf = "f", .bm = 64, .bn = 64, .threads = 64 },
    };
    const shapes = [_][5]usize{
        .{ 3500, 86, 300, 0, 1 },
        .{ 3500, 300, 300, 0, 1 },
        .{ 300, 3500, 300, 1, 0 },
        .{ 3500, 300, 300, 0, 0 },
        .{ 3500, 600, 600, 0, 1 },
        .{ 14000, 2048, 2048, 0, 1 },
        .{ 2048, 14000, 2048, 1, 0 },
        .{ 14000, 2048, 2048, 0, 0 },
        .{ 1600, 372, 300, 0, 1 },
    };
    var prng: std.Random.DefaultPrng = .init(3);
    const r = prng.random();
    for (shapes) |sh| {
        const M = sh[0];
        const K = sh[1];
        const N = sh[2];
        const ta = sh[3] == 1;
        const tb = sh[4] == 1;
        const a = try dev.buffer(M * K * 4, &diag);
        defer a.deinit();
        const b = try dev.buffer(K * N * 4, &diag);
        defer b.deinit();
        const c = try dev.buffer(M * N * 4, &diag);
        defer c.deinit();
        for (a.slice(f32)[0 .. M * K]) |*x| x.* = r.float(f32) - 0.5;
        for (b.slice(f32)[0 .. K * N]) |*x| x.* = r.float(f32) - 0.5;
        const cc = try gpa.alloc(f32, M * N);
        defer gpa.free(cc);
        var ws = try gemm.Workspace(f32).init(gpa, 1);
        defer ws.deinit();
        const ao: gemm.Operand(f32) = if (ta) .transposeOf(a.slice(f32)[0 .. M * K], K, M) else .of(a.slice(f32)[0 .. M * K], M, K);
        const bo: gemm.Operand(f32) = if (tb) .transposeOf(b.slice(f32)[0 .. K * N], N, K) else .of(b.slice(f32)[0 .. K * N], K, N);
        try gemm.gemm(f32, null, &ws, .of(cc, M, N), ao, bo, .zero, null);
        std.debug.print("{d} x {d} x {d} {s}{s}:", .{ M, K, N, if (ta) "T" else "N", if (tb) "T" else "N" });
        for (variants) |v| {
            var name_buf: [16:0]u8 = @splat(0);
            const name_s = std.fmt.bufPrint(&name_buf, "g2{s}{s}_{s}", .{ if (ta) "t" else "n", if (tb) "t" else "n", v.suf }) catch unreachable;
            const name: [:0]const u8 = name_buf[0..name_s.len :0];
            const pipe = blk: {
                const Name = struct {
                    fn get(d: *m.Device, n: [:0]const u8, dg: *m.Diag) !m.Pipeline {
                        inline for (.{ "g2nn_", "g2nt_", "g2tn_", "g2tt_" }) |pre| inline for (.{ "a", "b", "c", "d", "e", "f" }) |sf| {
                            if (std.mem.eql(u8, n, pre ++ sf)) return d.pipeline(pre ++ sf, dg);
                        };
                        return error.PipelineFailed;
                    }
                };
                break :blk try Name.get(&dev, name, &diag);
            };
            defer m.release(pipe.obj);
            const params = extern struct { M: u32, N: u32, K: u32, lda: u32, ldb: u32, ldc: u32, init: u32, kps: u32, splits: u32 }{
                .M = @intCast(M),
                .N = @intCast(N),
                .K = @intCast(K),
                .lda = @intCast(if (ta) M else K),
                .ldb = @intCast(if (tb) K else N),
                .ldc = @intCast(N),
                .init = 0,
                .kps = @intCast(K),
                .splits = 1,
            };
            var best: f64 = 1e9;
            for (0..3) |_| {
                const pool = m.AutoreleasePool.push();
                defer pool.pop();
                const cb = try dev.commandBuffer(&diag);
                const e = try cb.encoder(&diag);
                for (0..10) |_| {
                    e.setPipeline(pipe);
                    e.setBuffer(a, 0, 0);
                    e.setBuffer(b, 0, 1);
                    e.setBuffer(c, 0, 2);
                    e.setBuffer(c, 0, 3);
                    e.setBuffer(c, 0, 4);
                    e.setBytes(std.mem.asBytes(&params), 5);
                    e.dispatchGroups(.{ .width = (N + v.bn - 1) / v.bn, .height = (M + v.bm - 1) / v.bm }, .{ .width = v.threads });
                }
                e.end();
                cb.commit();
                try cb.wait(&diag);
                best = @min(best, cb.gpuSeconds() / 10);
            }
            var same = true;
            for (cc, c.slice(f32)[0 .. M * N]) |x, y| same = same and x == y;
            std.debug.print("  {s} {d:.2} TF{s}", .{ v.suf, 2.0 * @as(f64, @floatFromInt(M * N * K)) / best / 1e12, if (same) "" else "(!)" });
        }
        std.debug.print("\n", .{});
    }
    _ = io;
}
