//! The GPU context shared by training (`gpu_train.zig`) and inference
//! (`gpu_model.zig`): the device, the compiled kernels, command buffers in
//! flight, and the encoding of the matrix products.
//!
//! Synchronization rules (every GPU user follows them):
//! - One thread drives the GPU: the thread that created the `Context`
//!   (the main thread). Worker threads (`Team`, zchem's pool) never touch a
//!   Metal object; they may fill the CPU side of a shared buffer only while
//!   no command buffer that reads it is in flight.
//! - Work is encoded into a command buffer between `begin` and `commit`.
//!   Commands of one command buffer run in order, each seeing the writes
//!   of the ones before (serial compute encoder); command buffers run in
//!   commit order on the one queue. So GPU work never needs a CPU wait;
//!   the CPU waits only before it reads GPU results or reuses a buffer the
//!   GPU may still read (`wait`, `waitFor`).
//! - Every committed command buffer is retained in `inflight` until its
//!   completion has been waited for and its status checked; a failure is an
//!   error with Metal's message, never ignored.
//! - Command buffers do not retain buffers. A buffer that is replaced while
//!   work may be in flight, or that the open command buffer may use, is
//!   replaced only through `replaceBuffer`: room in `retired` is reserved
//!   before the new buffer is made, so the old one always goes to `retired`
//!   and is released after the next full `drain` (never at once).
//!   `drain` is called with no command buffer open (`abandon` drops an
//!   open one, uncommitted, on error paths) and waits for every committed
//!   command buffer even when one of them failed.
//! - Each `begin`/`commit` pair runs inside its own autorelease pool, so a
//!   run of any length keeps a bounded number of Objective-C objects.

const std = @import("std");
const Allocator = std.mem.Allocator;
const metal = @import("metal.zig");
const profile = @import("profile.zig");

pub const Buffer = metal.Buffer;
pub const Diag = metal.Diag;

pub const source: [:0]const u8 = @embedFile("shaders/common.metal") ++ "\n" ++ @embedFile("shaders/gemm.metal") ++ "\n" ++ @embedFile("shaders/kernels.metal");

/// The shaders' `Act`: an activation with an optional residual, dropout and
/// write-back of the pre-activation (`act_fwd`, and the products'
/// epilogue).
pub const ActParams = extern struct {
    n: u32,
    kind: u32,
    q: f32,
    q_from_buf: u32,
    q_index: u32,
    cols: u32,
    has_res: u32,
    has_drop: u32,
    rate: f32,
    key_lo: u32,
    key_hi: u32,
    write_x: u32 = 1,
};

/// A product's activation epilogue (`Context.gemmAct`).
pub const Epilogue = struct {
    /// Where the activation goes (C keeps the pre-activation, when
    /// `params.write_x`).
    out: Buffer,
    res: ?Buffer = null,
    mask: ?Buffer = null,
    q_buf: ?Buffer = null,
    params: ActParams,
};

/// Every kernel of the shader library.
pub const Kernel = enum {
    gemm_nn,
    gemm_nt,
    gemm_tn,
    gemm_tt,
    gemm_reduce,
    fill,
    copy,
    gather_rows,
    build_x,
    concat_rows,
    act_fwd,
    act_bwd,
    undirected_avg,
    gather_sum,
    edge_diff,
    aggregate_fwd,
    aggregate_bwd,
    colsum,
    bn_train,
    bn_eval,
    bn_bwd,
    loss_fwd,
    sum_partials,
    max_abs_partials,
    norm_scale,
    adam,
    attentive_weights,
    attentive_sum,
};

/// The threads per threadgroup each kernel is dispatched with (the
/// kernels' threadgroup arrays and loops assume these numbers); checked
/// against every pipeline's limit when the pipelines are built. Kernels
/// dispatched with `dispatch1` take whatever the pipeline allows (up to
/// 256).
pub fn threadsOf(k: Kernel) usize {
    return switch (k) {
        .gemm_nn, .gemm_nt, .gemm_tn, .gemm_tt => 128,
        .colsum => 32 * 16,
        .sum_partials, .max_abs_partials => 256,
        // `dispatch2` grids: 32 x 8.
        .gemm_reduce, .gather_rows, .build_x, .concat_rows, .undirected_avg, .gather_sum, .edge_diff, .aggregate_fwd, .aggregate_bwd, .bn_eval, .attentive_sum => 32 * 8,
        else => 1,
    };
}

pub const Context = struct {
    gpa: Allocator,
    dev: metal.Device,
    diag: Diag = .{},
    pipelines: [n_kernels]metal.Pipeline = undefined,
    /// Committed command buffers not yet waited for, oldest first, with
    /// their sequence numbers (1, 2, ...).
    inflight: std.ArrayList(InFlight) = .empty,
    retired: std.ArrayList(Buffer) = .empty,
    /// Split-K partial products.
    split_ws: ?Buffer = null,
    cb: ?metal.CommandBuffer = null,
    enc: ?metal.Encoder = null,
    pool: ?metal.AutoreleasePool = null,
    prof: ?*profile.Profile = null,
    /// GPU seconds of the command buffers waited for (`--profile`).
    gpu_seconds: f64 = 0,
    committed: u64 = 0,
    dispatches: u64 = 0,
    /// Floating-point operations of the products encoded into the current
    /// command buffer; past `split_flops` the work goes on in a new one.
    flops: f64 = 0,
    kernel_times: ?[]f64 = null,
    timed_kernel: ?Kernel = null,
    /// A failure while encoding (kernel-time mode commits inside
    /// dispatches, which return nothing): encoding stops (every dispatch
    /// is then a no-op) and the next `commit` returns it.
    failed: ?metal.Error = null,
    kernel_counts: ?[]u64 = null,

    const n_kernels = std.enums.values(Kernel).len;

    const InFlight = struct { cb: metal.CommandBuffer, seq: u64, kernel: ?Kernel = null };

    /// Opens the GPU and compiles the kernels. On failure `diag` says why.
    pub fn init(gpa: Allocator, diag: *Diag) metal.Error!*Context {
        const dev = try metal.Device.open(source, diag);
        const self = gpa.create(Context) catch {
            var d = dev;
            d.deinit();
            diag.set("out of memory", .{});
            return error.GpuOutOfMemory;
        };
        self.* = .{ .gpa = gpa, .dev = dev };
        var built: usize = 0;
        errdefer {
            for (self.pipelines[0..built]) |p| metal.release(p.obj);
            self.dev.deinit();
            gpa.destroy(self);
        }
        inline for (comptime std.enums.values(Kernel), 0..) |k, i| {
            self.pipelines[i] = try self.dev.pipeline(@tagName(k), diag);
            built += 1;
            const need = threadsOf(k);
            if (self.pipelines[i].max_threads < need) {
                diag.set("the GPU allows at most {d} threads per threadgroup for kernel '{s}', which needs {d}", .{ self.pipelines[i].max_threads, @tagName(k), need });
                return error.PipelineFailed;
            }
        }
        if (metal.enabled and std.c.getenv("ZCHEMPROP_GPU_KERNEL_TIMES") != null) {
            self.kernel_times = gpa.alloc(f64, n_kernels) catch null;
            self.kernel_counts = gpa.alloc(u64, n_kernels) catch null;
            if (self.kernel_times == null or self.kernel_counts == null) {
                self.kernel_times = null;
                self.kernel_counts = null;
            } else {
                @memset(self.kernel_times.?, 0);
                @memset(self.kernel_counts.?, 0);
            }
        }
        return self;
    }

    /// Drops the open command buffer, if any, without committing it
    /// (encoding interrupted by an error): its encoder is ended (Metal
    /// requires it); nothing it encoded ever runs.
    pub fn abandon(self: *Context) void {
        if (self.enc) |e| e.end();
        self.enc = null;
        self.cb = null;
        if (self.pool) |p| p.pop();
        self.pool = null;
    }

    pub fn deinit(self: *Context) void {
        self.abandon();
        self.drain() catch {};
        for (self.inflight.items) |f| f.cb.releaseIt();
        self.inflight.deinit(self.gpa);
        for (self.retired.items) |b| b.deinit();
        self.retired.deinit(self.gpa);
        if (self.split_ws) |b| b.deinit();
        for (self.pipelines) |p| metal.release(p.obj);
        if (self.kernel_times) |x| self.gpa.free(x);
        if (self.kernel_counts) |x| self.gpa.free(x);
        self.dev.deinit();
        self.gpa.destroy(self);
    }

    pub fn pipeline(self: *const Context, k: Kernel) metal.Pipeline {
        return self.pipelines[@backingInt(k)];
    }

    /// A zeroed shared buffer of `n` elements of `T`.
    pub fn buffer(self: *Context, comptime T: type, n: usize) metal.Error!Buffer {
        const bytes = std.math.mul(usize, n, @sizeOf(T)) catch {
            self.diag.set("a GPU buffer of {d} elements is too large", .{n});
            return error.GpuOutOfMemory;
        };
        return self.dev.buffer(bytes, &self.diag);
    }

    /// A buffer of at least `n` elements of `T` in `slot` (allocating
    /// `n + extra`): the old one, which work in flight or the open command
    /// buffer may still use, is kept until the next `drain`. Room for it is
    /// reserved before anything is allocated, so on any error the old buffer
    /// stays in `slot`, alive.
    pub fn replaceBuffer(self: *Context, slot: *?Buffer, comptime T: type, n: usize, extra: usize) metal.Error!Buffer {
        if (slot.*) |b| if (b.len >= n * @sizeOf(T)) return b;
        self.retired.ensureUnusedCapacity(self.gpa, 1) catch {
            self.diag.set("out of memory", .{});
            return error.GpuOutOfMemory;
        };
        const nb = try self.buffer(T, n + extra);
        if (slot.*) |old| self.retired.appendAssumeCapacity(old);
        slot.* = nb;
        return nb;
    }

    // --- command buffers -------------------------------------------------

    pub fn begin(self: *Context) metal.Error!void {
        std.debug.assert(self.cb == null);
        self.pool = metal.AutoreleasePool.push();
        errdefer {
            self.pool.?.pop();
            self.pool = null;
        }
        const cb = try self.dev.commandBuffer(&self.diag);
        self.enc = try cb.encoder(&self.diag);
        self.cb = cb;
        self.flops = 0;
    }

    /// Products per command buffer: about 35 ms of an M4's GPU. A long
    /// command buffer risks the system's GPU watchdog (and holds the GPU
    /// from the display); splitting costs one commit per 35 ms and changes
    /// nothing else (command buffers run in commit order).
    pub const split_flops: f64 = 1e11;

    /// Commits the current command buffer and begins the next one when it
    /// holds `split_flops` of work. Only between dispatches (every dispatch
    /// sets all of its arguments itself).
    pub fn maybeSplit(self: *Context) metal.Error!void {
        if (self.flops < split_flops) return;
        try self.commit();
        try self.begin();
    }

    pub fn encoder(self: *Context) metal.Encoder {
        return self.enc.?;
    }

    /// Ends the encoding and commits; the command buffer stays in
    /// `inflight` (retained) until waited for.
    pub fn commit(self: *Context) metal.Error!void {
        // A failure recorded while encoding (`dispatched`): the work since
        // is dropped and the failure reported here.
        if (self.failed) |err| {
            self.failed = null;
            self.abandon();
            return err;
        }
        const cb = self.cb.?;
        self.enc.?.end();
        self.enc = null;
        self.cb = null;
        cb.retainIt();
        self.inflight.append(self.gpa, .{ .cb = cb, .seq = self.committed + 1, .kernel = self.timed_kernel }) catch {
            cb.commit();
            self.pool.?.pop();
            self.pool = null;
            defer cb.releaseIt();
            self.committed += 1;
            try cb.wait(&self.diag);
            return;
        };
        cb.commit();
        self.committed += 1;
        self.pool.?.pop();
        self.pool = null;
    }

    /// Waits until at most `keep` command buffers are in flight (oldest
    /// first), checking each one's status.
    pub fn waitFor(self: *Context, keep: usize) metal.Error!void {
        const t0 = profile.start(self.prof);
        defer profile.stop(self.prof, .gpu_wait, t0);
        while (self.inflight.items.len > keep) try self.waitOldest();
    }

    fn waitOldest(self: *Context) metal.Error!void {
        const f = self.inflight.orderedRemove(0);
        defer f.cb.releaseIt();
        try f.cb.wait(&self.diag);
        if (self.prof != null or self.kernel_times != null) self.gpu_seconds += f.cb.gpuSeconds();
        if (self.kernel_times) |kt| if (f.kernel) |k| {
            kt[@backingInt(k)] += f.cb.gpuSeconds();
            self.kernel_counts.?[@backingInt(k)] += 1;
        };
    }

    /// The sequence number of the last committed command buffer.
    pub fn lastSeq(self: *const Context) u64 {
        return self.committed;
    }

    /// Waits until command buffer `seq` and every earlier one have
    /// completed (and were checked).
    pub fn waitSeq(self: *Context, seq: u64) metal.Error!void {
        const t0 = profile.start(self.prof);
        defer profile.stop(self.prof, .gpu_wait, t0);
        while (self.inflight.items.len > 0 and self.inflight.items[0].seq <= seq) try self.waitOldest();
    }

    /// Whether command buffer `seq` may still be running.
    pub fn inflightSeq(self: *const Context, seq: u64) bool {
        return self.inflight.items.len > 0 and self.inflight.items[0].seq <= seq;
    }

    /// Waits for every committed command buffer (all of them, even after
    /// one has failed: the first failure is returned once none is left
    /// running), then releases the retired buffers. Not with a command
    /// buffer open (see `abandon`).
    pub fn drain(self: *Context) metal.Error!void {
        std.debug.assert(self.cb == null);
        var first: ?metal.Error = null;
        while (self.inflight.items.len > 0) {
            self.waitOldest() catch |err| {
                if (first == null) first = err;
            };
        }
        for (self.retired.items) |b| b.deinit();
        self.retired.clearRetainingCapacity();
        if (first) |err| return err;
    }

    // --- dispatch helpers -----------------------------------------------

    /// One thread per element of `n` (1D grid).
    pub fn dispatch1(self: *Context, k: Kernel, n: usize) void {
        if (n == 0) return;
        const e = self.enc orelse return;
        const p = self.pipeline(k);
        e.setPipeline(p);
        e.dispatchThreads(.{ .width = n }, .{ .width = @min(256, p.max_threads) });
        self.dispatched(k);
    }

    /// A 2D grid `w x h` (x fastest), threadgroups of `tw x th`.
    pub fn dispatch2(self: *Context, k: Kernel, w: usize, h: usize, tw: usize, th: usize) void {
        if (w == 0 or h == 0) return;
        std.debug.assert(tw * th <= threadsOf(k));
        const e = self.enc orelse return;
        e.setPipeline(self.pipeline(k));
        e.dispatchThreads(.{ .width = w, .height = h }, .{ .width = tw, .height = th });
        self.dispatched(k);
    }

    /// `groups` threadgroups of `tw x th` threads.
    pub fn dispatchGroups2(self: *Context, k: Kernel, groups: metal.Size, tw: usize, th: usize) void {
        std.debug.assert(tw * th <= threadsOf(k));
        const e = self.enc orelse return;
        e.setPipeline(self.pipeline(k));
        e.dispatchGroups(groups, .{ .width = tw, .height = th });
        self.dispatched(k);
    }

    /// `groups` threadgroups of `threads` threads.
    pub fn dispatchGroups(self: *Context, k: Kernel, groups: metal.Size, threads: usize) void {
        std.debug.assert(threads <= threadsOf(k));
        if (groups.width == 0 or groups.height == 0 or groups.depth == 0) return;
        const e = self.enc orelse return;
        e.setPipeline(self.pipeline(k));
        e.dispatchGroups(groups, .{ .width = threads });
        self.dispatched(k);
    }

    /// Counts a dispatch. With `kernel_times` (`ZCHEMPROP_GPU_KERNEL_TIMES`
    /// in the environment, for profiling only) every dispatch is committed
    /// in a command buffer of its own (not waited for: the GPU stays busy),
    /// and its GPU time goes to its kernel when the command buffer is
    /// retired.
    pub fn dispatched(self: *Context, k: Kernel) void {
        self.dispatches += 1;
        if (self.kernel_times == null or self.failed != null) return;
        self.timed_kernel = k;
        defer self.timed_kernel = null;
        self.commit() catch |err| {
            self.failed = err;
            return;
        };
        self.begin() catch |err| {
            self.failed = err;
        };
    }

    pub fn reportKernelTimes(self: *const Context, w: *std.Io.Writer) !void {
        const kt = self.kernel_times orelse return;
        var total: f64 = 0;
        for (kt) |x| total += x;
        try w.print("zchemprop: GPU time per kernel (each dispatch alone; {d:.3} s in all)\n", .{total});
        for (std.enums.values(Kernel), kt, self.kernel_counts.?) |k, t, c| {
            if (c == 0) continue;
            try w.print("  {s:<18} {d:>9.3} s {d:>5.1}%  {d:>8} calls {d:>9.1} us/call\n", .{ @tagName(k), t, 100 * t / total, c, t * 1e6 / @as(f64, @floatFromInt(c)) });
        }
    }

    pub fn setBuf(self: *Context, b: Buffer, offset_bytes: usize, index: usize) void {
        const e = self.enc orelse return;
        e.setBuffer(b, offset_bytes, index);
    }

    pub fn setVal(self: *Context, v: anytype, index: usize) void {
        const e = self.enc orelse return;
        e.setBytes(std.mem.asBytes(&v), index);
    }

    // --- matrix products --------------------------------------------------

    pub const GemmInit = enum(u32) { zero = 0, accumulate = 1, bias = 2 };

    const GemmParams = extern struct {
        M: u32,
        N: u32,
        K: u32,
        lda: u32,
        ldb: u32,
        ldc: u32,
        init: u32,
        k_per_split: u32,
        splits: u32,
        epi: u32 = 0,
    };

    /// `C = op(A) op(B)` (+ `bias` per column, or + C), every operand a
    /// view into a GPU buffer (`Mat`). Products whose C has too few tiles to
    /// fill the GPU are split along k (`splits` partial products, summed in
    /// split order by `gemm_reduce`).
    pub fn gemm(self: *Context, c: Mat, a: Mat, b: Mat, start: GemmInit, bias: ?Vec) metal.Error!void {
        return self.gemmFull(c, a, b, start, bias, true, null);
    }

    /// `gemm` and then the activation `ep` of the result, in one pass when
    /// the product is not split (as `act_fwd` over C otherwise). C must be
    /// a whole matrix (`ld` = its width), offset 0.
    pub fn gemmAct(self: *Context, c: Mat, a: Mat, b: Mat, start: GemmInit, bias: ?Vec, allow_split: bool, ep: Epilogue) metal.Error!void {
        std.debug.assert(c.off == 0 and c.ld == c.cols);
        return self.gemmFull(c, a, b, start, bias, allow_split, ep);
    }

    /// `gemm`; without `allow_split` every element of C is one chain of
    /// fused multiply-adds over k in order, starting from the bias, the old
    /// C or zero (the CPU's arithmetic), whatever the shape: a row's result
    /// then does not depend on the other rows (inference uses this, so that
    /// a molecule's prediction does not depend on its batch).
    pub fn gemmSplit(self: *Context, c: Mat, a: Mat, b: Mat, start: GemmInit, bias: ?Vec, allow_split: bool) metal.Error!void {
        return self.gemmFull(c, a, b, start, bias, allow_split, null);
    }

    fn gemmFull(self: *Context, c: Mat, a: Mat, b: Mat, start: GemmInit, bias: ?Vec, allow_split: bool, ep: ?Epilogue) metal.Error!void {
        std.debug.assert(a.cols == b.rows and c.rows == a.rows and c.cols == b.cols and !c.trans);
        std.debug.assert((start == .bias) == (bias != null));
        const M = c.rows;
        const N = c.cols;
        const K = a.cols;
        if (M == 0 or N == 0) return;
        try checkU32(self, &.{ M, N, K, a.ld, b.ld, c.ld });
        const bm = 64;
        const bn = 64;
        const tiles = ((M + bm - 1) / bm) * ((N + bn - 1) / bn);
        // Split along k when C has few tiles and k is long enough: about
        // 40 threadgroups in all, at least 128 k per split.
        var splits: usize = 1;
        if (allow_split and tiles < 32 and K >= 256) {
            splits = @min((40 + tiles - 1) / tiles, K / 128);
            splits = @max(splits, 1);
        }
        if (K == 0) splits = 1;
        const k_per = if (K == 0) 0 else std.mem.alignForward(usize, (K + splits - 1) / splits, 16);
        if (k_per > 0) splits = (K + k_per - 1) / k_per;
        const params: GemmParams = .{
            .M = @intCast(M),
            .N = @intCast(N),
            .K = @intCast(K),
            .lda = @intCast(a.ld),
            .ldb = @intCast(b.ld),
            .ldc = @intCast(c.ld),
            .init = @backingInt(start),
            .k_per_split = @intCast(@max(k_per, 1)),
            .splits = @intCast(splits),
            .epi = @intFromBool(ep != null and splits == 1),
        };
        var ws: Buffer = c.buf;
        if (splits > 1) ws = try self.splitWorkspace(splits * M * N);
        const kernel: Kernel = if (a.trans) (if (b.trans) Kernel.gemm_tt else .gemm_tn) else (if (b.trans) Kernel.gemm_nt else .gemm_nn);
        const e = self.enc orelse return;
        e.setPipeline(self.pipeline(kernel));
        e.setBuffer(a.buf, a.off * 4, 0);
        e.setBuffer(b.buf, b.off * 4, 1);
        e.setBuffer(c.buf, c.off * 4, 2);
        if (bias) |v| e.setBuffer(v.buf, v.off * 4, 3) else e.setBuffer(c.buf, c.off * 4, 3);
        e.setBuffer(ws, 0, 4);
        e.setBytes(std.mem.asBytes(&params), 5);
        // The epilogue's arguments (bound even when unused: Metal wants
        // every argument of a kernel bound).
        const no_act = std.mem.zeroes(ActParams);
        const epa = if (params.epi != 0) ep.? else Epilogue{ .out = c.buf, .params = no_act };
        e.setBuffer(epa.res orelse c.buf, 0, 6);
        e.setBuffer(epa.out, 0, 7);
        e.setBuffer(epa.mask orelse c.buf, 0, 8);
        e.setBuffer(epa.q_buf orelse c.buf, 0, 9);
        e.setBytes(std.mem.asBytes(&epa.params), 10);
        e.dispatchGroups(.{ .width = (N + bn - 1) / bn, .height = (M + bm - 1) / bm, .depth = @max(splits, 1) }, .{ .width = 128 });
        self.dispatched(kernel);
        if (splits > 1) {
            const e2 = self.enc orelse return;
            e2.setPipeline(self.pipeline(.gemm_reduce));
            e2.setBuffer(ws, 0, 0);
            e2.setBuffer(c.buf, c.off * 4, 1);
            if (bias) |v| e2.setBuffer(v.buf, v.off * 4, 2) else e2.setBuffer(c.buf, c.off * 4, 2);
            e2.setBytes(std.mem.asBytes(&params), 3);
            e2.dispatchThreads(.{ .width = N, .height = M }, .{ .width = 32, .height = 8 });
            self.dispatched(.gemm_reduce);
        }
        if (ep) |x| if (params.epi == 0) {
            // Split product: the activation as its own pass over C.
            var p2 = x.params;
            p2.n = @intCast(M * N);
            const e3 = self.enc orelse return;
            e3.setBuffer(x.out, 0, 0);
            e3.setBuffer(c.buf, 0, 1);
            e3.setBuffer(x.res orelse c.buf, 0, 2);
            e3.setBuffer(x.mask orelse c.buf, 0, 3);
            e3.setBuffer(x.q_buf orelse c.buf, 0, 4);
            e3.setBytes(std.mem.asBytes(&p2), 5);
            self.dispatch1(.act_fwd, M * N);
        };
        self.flops += 2 * @as(f64, @floatFromInt(M)) * @as(f64, @floatFromInt(N)) * @as(f64, @floatFromInt(K));
        try self.maybeSplit();
    }

    fn splitWorkspace(self: *Context, n: usize) metal.Error!Buffer {
        return self.replaceBuffer(&self.split_ws, f32, n, n / 2);
    }
};

/// An array the kernels index: its name and its element count as
/// factors (multiplied without overflow).
pub const ArraySize = struct { name: []const u8, factors: []const usize };

/// The kernels index arrays, and count threads, with 32-bit numbers: every
/// array of a batch must have fewer than 2^32 elements. Refuses (with a
/// message naming the array and `option`, what to lower) otherwise. Called
/// before anything is allocated or encoded, so that no count reaches a
/// 32-bit conversion that would overflow.
pub fn checkIndexable(diag: *Diag, arrays: []const ArraySize, option: []const u8) metal.Error!void {
    for (arrays) |arr| {
        var n: u128 = 1;
        for (arr.factors) |f| n = @min(n * f, @as(u128, std.math.maxInt(u64)));
        if (n > std.math.maxInt(u32)) {
            diag.set("{s} would have {d} elements, more than the GPU kernels' 32-bit indices reach (4294967295); use a smaller {s}", .{ arr.name, n, option });
            return error.GpuBatchTooLarge;
        }
    }
}

test checkIndexable {
    var diag: Diag = .{};
    try checkIndexable(&diag, &.{.{ .name = "a", .factors = &.{ 65535, 65537 } }}, "--batch-size");
    try std.testing.expectError(error.GpuBatchTooLarge, checkIndexable(&diag, &.{ .{ .name = "x", .factors = &.{3} }, .{ .name = "edge states", .factors = &.{ 65536, 65536 } } }, "--batch-size"));
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "edge states") != null);
    try std.testing.expect(std.mem.indexOf(u8, diag.message(), "--batch-size") != null);
    // Factors whose product overflows 64 bits.
    try std.testing.expectError(error.GpuBatchTooLarge, checkIndexable(&diag, &.{.{ .name = "y", .factors = &.{ 1 << 40, 1 << 40 } }}, "-b"));
}

fn checkU32(ctx: *Context, xs: []const usize) metal.Error!void {
    for (xs) |x| if (x > std.math.maxInt(u32)) {
        ctx.diag.set("a matrix dimension of {d} is too large for the GPU kernels", .{x});
        return error.GpuOutOfMemory;
    };
}

/// A row-major matrix view in a GPU buffer (`off` in elements), or its
/// transpose (`trans`: element (r, c) is at `c * ld + r`).
pub const Mat = struct {
    buf: Buffer,
    off: usize = 0,
    rows: usize,
    cols: usize,
    ld: usize,
    trans: bool = false,

    pub fn of(buf: Buffer, off: usize, rows: usize, cols: usize) Mat {
        std.debug.assert((off + rows * cols) * 4 <= buf.len);
        return .{ .buf = buf, .off = off, .rows = rows, .cols = cols, .ld = cols };
    }

    /// The transpose of a row-major `rows x cols` matrix.
    pub fn transposeOf(buf: Buffer, off: usize, rows: usize, cols: usize) Mat {
        std.debug.assert((off + rows * cols) * 4 <= buf.len);
        return .{ .buf = buf, .off = off, .rows = cols, .cols = rows, .ld = cols, .trans = true };
    }
};

/// A vector in a GPU buffer.
pub const Vec = struct {
    buf: Buffer,
    off: usize = 0,
};
