//! A thin layer over Apple's Metal API, through the Objective-C runtime
//! (`objc_msgSend`), with the frameworks opened at run time (`dlopen`): the
//! build needs no SDK, no Objective-C compiler and no `metal` tool, and the
//! binary links nothing beyond libSystem. Shaders are compiled from source
//! when a `Device` is opened (`newLibraryWithSource:options:error:`).
//!
//! Only Apple GPUs (aarch64 macOS, GPU family Apple7 or later: M1 and
//! later) are used; elsewhere `Device.open` returns
//! `error.MetalUnavailable` and nothing below is compiled into the binary.
//!
//! Memory rules (Objective-C reference counting, by hand):
//! - Objects from `new...`, `alloc`/`init` and `copy` are owned (+1); this
//!   file releases each exactly once (`release`).
//! - Everything else returned by Metal (command buffers, encoders, strings,
//!   errors) is autoreleased: it lives until the innermost autorelease pool
//!   is popped. Callers wrap every unit of repeated work (a training step, a
//!   prediction batch) in `AutoreleasePool.push()`/`pop()`, so that a long
//!   run does not accumulate them. A command buffer kept across a pool is
//!   retained (`CommandBuffer.retain`) and released after its completion
//!   was checked.
//! - Command buffers are created with unretained references: they do not
//!   retain the buffers bound to them. A buffer must therefore stay alive
//!   until every command buffer that uses it has completed; `Device` users
//!   wait for the queue to drain (`Queue.drain` in `gpu.zig`) before they
//!   free or replace a buffer.
//!
//! Every Metal call that can fail is checked: a missing device, a shader
//! compile error, a missing kernel, a pipeline error, a failed allocation,
//! and the status of every command buffer (with Metal's error text).

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const types = @import("gpu_types.zig");

/// Whether this build can use Metal at all.
pub const enabled = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;

pub const Error = types.Error;
pub const Diag = types.Diag;
pub const Size = types.Size;

pub const HostBuffer = struct {
    pub fn slice(_: HostBuffer) []u8 {
        return &.{};
    }
    pub fn deinit(_: HostBuffer) void {}
};

pub const Id = *anyopaque;
pub const Sel = *anyopaque;

/// The Objective-C runtime and the Metal entry points, loaded once.
const Runtime = struct {
    msg_send: *const anyopaque,
    sel_register: *const fn ([*:0]const u8) callconv(.c) ?Sel,
    get_class: *const fn ([*:0]const u8) callconv(.c) ?Id,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
    create_device: *const fn () callconv(.c) ?Id,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0); // 0 not tried, 1 failed, 2 loaded

fn load() ?*const Runtime {
    if (comptime !enabled) return null;
    switch (runtime_once.load(.acquire)) {
        1 => return null,
        2 => return &runtime.?,
        else => {},
    }
    // Called from the thread that drives the GPU (one per process).
    runtime = loadNow();
    runtime_once.store(if (runtime == null) 1 else 2, .release);
    return if (runtime) |*r| r else null;
}

fn loadNow() ?Runtime {
    const objc = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true }) orelse return null;
    // Foundation registers NSString and the error classes Metal returns.
    _ = std.c.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", .{ .LAZY = true }) orelse return null;
    const mtl = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true }) orelse return null;
    return .{
        .msg_send = std.c.dlsym(objc, "objc_msgSend") orelse return null,
        .sel_register = @ptrCast(@alignCast(std.c.dlsym(objc, "sel_registerName") orelse return null)),
        .get_class = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_getClass") orelse return null)),
        .pool_push = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPush") orelse return null)),
        .pool_pop = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPop") orelse return null)),
        .create_device = @ptrCast(@alignCast(std.c.dlsym(mtl, "MTLCreateSystemDefaultDevice") orelse return null)),
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

/// `objc_msgSend` cast to the method's C signature `F` (on arm64 one entry
/// point serves every signature, structs included).
pub inline fn send(comptime F: type) *const F {
    return @ptrCast(@alignCast(rt().msg_send));
}

/// Selectors, registered on first use (the runtime interns them, so a
/// selector is valid for the life of the process).
pub fn sel(comptime name: [:0]const u8) Sel {
    // The struct captures `name`: a type that captured nothing would be
    // one type (and one cache) for every selector.
    const S = struct {
        const key = name;
        var cached: std.atomic.Value(?Sel) = .init(null);
    };
    comptime std.debug.assert(S.key.ptr == name.ptr);
    if (S.cached.load(.monotonic)) |s| return s;
    const s = rt().sel_register(name.ptr).?;
    S.cached.store(s, .monotonic);
    return s;
}

pub fn class(comptime name: [:0]const u8) ?Id {
    return rt().get_class(name.ptr);
}

pub fn release(obj: Id) void {
    send(fn (Id, Sel) callconv(.c) void)(obj, sel("release"));
}

pub fn retain(obj: Id) void {
    _ = send(fn (Id, Sel) callconv(.c) ?Id)(obj, sel("retain"));
}

/// An NSString's text (valid while the string lives).
fn nsText(s: ?Id) []const u8 {
    const obj = s orelse return "";
    const p = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(obj, sel("UTF8String")) orelse return "";
    return std.mem.span(p);
}

/// `[NSString stringWithUTF8String:]` (autoreleased).
fn nsString(text: [*:0]const u8) ?Id {
    const cls = class("NSString") orelse return null;
    return send(fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id)(cls, sel("stringWithUTF8String:"), text);
}

fn errorText(err: ?Id) []const u8 {
    const e = err orelse return "no error object";
    return nsText(send(fn (Id, Sel) callconv(.c) ?Id)(e, sel("localizedDescription")));
}

/// Resident memory of this process in bytes (macOS `MACH_TASK_BASIC_INFO`;
/// 0 elsewhere or on failure). For the memory checks of long runs.
pub fn residentBytes() u64 {
    if (comptime builtin.os.tag != .macos) return 0;
    const Info = extern struct {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: [2]i32,
        system_time: [2]i32,
        policy: i32,
        suspend_count: i32,
    };
    const S = struct {
        extern "c" var mach_task_self_: u32;
        extern "c" fn task_info(task: u32, flavor: i32, out: *anyopaque, count: *u32) c_int;
    };
    var info: Info = undefined;
    var count: u32 = @sizeOf(Info) / 4;
    if (S.task_info(S.mach_task_self_, 20, &info, &count) != 0) return 0;
    return info.resident_size;
}

pub const AutoreleasePool = struct {
    token: ?*anyopaque,

    pub fn push() AutoreleasePool {
        if (comptime !enabled) return .{ .token = null };
        return .{ .token = rt().pool_push() };
    }

    pub fn pop(self: AutoreleasePool) void {
        if (comptime !enabled) return;
        rt().pool_pop(self.token);
    }
};

pub const Buffer = struct {
    obj: Id,
    /// The CPU address of the buffer's memory (shared storage: the CPU and
    /// the GPU see the same bytes).
    ptr: [*]u8,
    len: usize,
    base_off: usize = 0,

    pub fn deinit(self: Buffer) void {
        release(self.obj);
    }

    pub fn same(self: Buffer, other: Buffer) bool {
        return self.obj == other.obj and self.base_off == other.base_off;
    }

    pub fn sub(self: Buffer, byte_off: usize, len: usize) Buffer {
        std.debug.assert(byte_off + len <= self.len);
        return .{ .obj = self.obj, .ptr = self.ptr + byte_off, .len = len, .base_off = self.base_off + byte_off };
    }

    pub fn slice(self: Buffer, comptime T: type) []T {
        const p: [*]T = @ptrCast(@alignCast(self.ptr));
        return p[0 .. self.len / @sizeOf(T)];
    }
};

pub const Pipeline = struct {
    obj: Id,
    max_threads: usize,
    simd_width: usize,

    pub fn deinit(self: Pipeline) void {
        release(self.obj);
    }
};

pub const Device = struct {
    obj: Id,
    queue: Id,
    library: Id,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,
    max_buffer: usize,
    working_set: usize,

    /// Opens the system's default GPU, checks that it is an Apple GPU of
    /// family Apple7 or later, and compiles `source`.
    pub fn open(gpa: Allocator, source: [:0]const u8, diag: *Diag) Error!Device {
        _ = gpa;
        if (comptime !enabled) {
            diag.set("Metal is only available on Apple silicon Macs (aarch64 macOS); this build is for {t}-{t}", .{ builtin.cpu.arch, builtin.os.tag });
            return error.MetalUnavailable;
        }
        if (load() == null) {
            diag.set("cannot load the Metal framework or the Objective-C runtime", .{});
            return error.MetalUnavailable;
        }
        const pool = AutoreleasePool.push();
        defer pool.pop();
        const dev = rt().create_device() orelse {
            diag.set("no Metal device (MTLCreateSystemDefaultDevice returned nil)", .{});
            return error.MetalUnavailable;
        };
        errdefer release(dev);
        // MTLGPUFamilyApple7 = 1007 (M1); simdgroup matrices need it.
        const family_ok = send(fn (Id, Sel, isize) callconv(.c) bool)(dev, sel("supportsFamily:"), 1007);
        var self: Device = .{
            .obj = dev,
            .queue = undefined,
            .library = undefined,
            .max_buffer = send(fn (Id, Sel) callconv(.c) usize)(dev, sel("maxBufferLength")),
            .working_set = @intCast(send(fn (Id, Sel) callconv(.c) u64)(dev, sel("recommendedMaxWorkingSetSize"))),
        };
        const dev_name = nsText(send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("name")));
        self.name_len = @min(dev_name.len, self.name_buf.len);
        @memcpy(self.name_buf[0..self.name_len], dev_name[0..self.name_len]);
        if (!family_ok) {
            diag.set("the GPU '{s}' is not an Apple GPU of family Apple7 or later (M1 or later)", .{self.name()});
            return error.MetalUnavailable;
        }
        self.queue = send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("newCommandQueue")) orelse {
            diag.set("cannot create a Metal command queue", .{});
            return error.MetalUnavailable;
        };
        errdefer release(self.queue);
        // Precise math (no fast-math): exp, tanh and division as written.
        const opts_cls = class("MTLCompileOptions") orelse {
            diag.set("MTLCompileOptions is missing", .{});
            return error.MetalUnavailable;
        };
        const opts = send(fn (Id, Sel) callconv(.c) ?Id)(send(fn (Id, Sel) callconv(.c) ?Id)(opts_cls, sel("alloc")).?, sel("init")) orelse {
            diag.set("cannot create MTLCompileOptions", .{});
            return error.MetalUnavailable;
        };
        defer release(opts);
        send(fn (Id, Sel, bool) callconv(.c) void)(opts, sel("setFastMathEnabled:"), false);
        const src = nsString(source.ptr) orelse {
            diag.set("cannot make an NSString of the shader source", .{});
            return error.ShaderCompileFailed;
        };
        var err: ?Id = null;
        self.library = send(fn (Id, Sel, Id, Id, *?Id) callconv(.c) ?Id)(dev, sel("newLibraryWithSource:options:error:"), src, opts, &err) orelse {
            diag.set("the Metal shaders do not compile: {s}", .{errorText(err)});
            return error.ShaderCompileFailed;
        };
        return self;
    }

    pub fn deinit(self: *Device) void {
        if (comptime !enabled) return;
        release(self.library);
        release(self.queue);
        release(self.obj);
        self.* = undefined;
    }

    pub fn name(self: *const Device) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn backendName(_: *const Device) []const u8 {
        return "Metal";
    }

    pub fn smCount(_: *const Device) usize {
        return 20;
    }

    pub fn hasTensorCores(_: *const Device) bool {
        return false;
    }

    pub fn needsStaging(_: *const Device) bool {
        return false;
    }

    pub fn hostBuffer(_: *Device, _: usize, _: *Diag) Error!HostBuffer {
        return .{};
    }

    pub fn markUploadReady(_: *Device, _: *Diag) Error!void {}

    pub fn writeBufAsync(_: *Device, dst: Buffer, off_bytes: usize, src: []const u8, _: *Diag) Error!void {
        if (src.len == 0) return;
        std.debug.assert(off_bytes + src.len <= dst.len);
        @memcpy(dst.ptr[off_bytes .. off_bytes + src.len], src);
    }

    pub fn syncUploads(_: *Device, _: *Diag) Error!void {}

    pub fn readBuf(_: *Device, dst: []u8, src: Buffer, off_bytes: usize, _: *Diag) Error!void {
        if (dst.len == 0) return;
        std.debug.assert(off_bytes + dst.len <= src.len);
        @memcpy(dst, src.ptr[off_bytes .. off_bytes + dst.len]);
    }

    pub fn zeroBuf(_: *Device, dst: Buffer, off_bytes: usize, len_bytes: usize, _: *Diag) Error!void {
        if (len_bytes == 0) return;
        std.debug.assert(off_bytes + len_bytes <= dst.len);
        @memset(dst.ptr[off_bytes .. off_bytes + len_bytes], 0);
    }

    /// Bytes the GPU driver has allocated for this process.
    pub fn allocatedBytes(self: *const Device) usize {
        if (comptime !enabled) return 0;
        return send(fn (Id, Sel) callconv(.c) usize)(self.obj, sel("currentAllocatedSize"));
    }

    pub fn pipeline(self: *Device, comptime kernel: [:0]const u8, diag: *Diag) Error!Pipeline {
        if (comptime !enabled) return error.MetalUnavailable;
        const pool = AutoreleasePool.push();
        defer pool.pop();
        const fname = nsString(kernel.ptr) orelse return error.PipelineFailed;
        const func = send(fn (Id, Sel, Id) callconv(.c) ?Id)(self.library, sel("newFunctionWithName:"), fname) orelse {
            diag.set("the Metal kernel '{s}' is missing from the shader library", .{kernel});
            return error.PipelineFailed;
        };
        defer release(func);
        var err: ?Id = null;
        const p = send(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(self.obj, sel("newComputePipelineStateWithFunction:error:"), func, &err) orelse {
            diag.set("cannot build the pipeline of kernel '{s}': {s}", .{ kernel, errorText(err) });
            return error.PipelineFailed;
        };
        return .{
            .obj = p,
            .max_threads = send(fn (Id, Sel) callconv(.c) usize)(p, sel("maxTotalThreadsPerThreadgroup")),
            .simd_width = send(fn (Id, Sel) callconv(.c) usize)(p, sel("threadExecutionWidth")),
        };
    }

    /// A buffer of `len` bytes in shared storage (CPU and GPU), zeroed.
    pub fn buffer(self: *Device, len: usize, diag: *Diag) Error!Buffer {
        if (comptime !enabled) return error.MetalUnavailable;
        const n = @max(len, 16);
        if (n > self.max_buffer) {
            diag.set("a GPU buffer of {d} bytes exceeds the device's limit of {d} bytes (use a smaller batch size)", .{ n, self.max_buffer });
            return error.GpuOutOfMemory;
        }
        // MTLResourceStorageModeShared | MTLResourceHazardTrackingModeDefault.
        const obj = send(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(self.obj, sel("newBufferWithLength:options:"), n, 0) orelse {
            diag.set("cannot allocate a GPU buffer of {d} bytes ({d} bytes already allocated)", .{ n, self.allocatedBytes() });
            return error.GpuOutOfMemory;
        };
        const p = send(fn (Id, Sel) callconv(.c) ?[*]u8)(obj, sel("contents")) orelse {
            release(obj);
            diag.set("a GPU buffer has no CPU address", .{});
            return error.GpuOutOfMemory;
        };
        @memset(p[0..n], 0);
        return .{ .obj = obj, .ptr = p, .len = n };
    }

    /// A new command buffer (autoreleased; it does not retain the buffers
    /// bound to it).
    pub fn commandBuffer(self: *Device, _: bool, diag: *Diag) Error!CommandBuffer {
        if (comptime !enabled) return error.MetalUnavailable;
        const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue, sel("commandBufferWithUnretainedReferences")) orelse {
            diag.set("cannot create a Metal command buffer", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = cb };
    }
};

pub const CommandBuffer = struct {
    obj: Id,

    pub const Status = enum(usize) { not_enqueued = 0, enqueued = 1, committed = 2, scheduled = 3, completed = 4, @"error" = 5, _ };

    /// A compute encoder whose dispatches run one after the other
    /// (`MTLDispatchTypeSerial`): each sees the writes of the ones before.
    pub fn encoder(self: CommandBuffer, _: *?Error, diag: *Diag) Error!Encoder {
        const e = send(fn (Id, Sel) callconv(.c) ?Id)(self.obj, sel("computeCommandEncoder")) orelse {
            diag.set("cannot create a Metal compute encoder", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = e };
    }

    pub fn commit(self: CommandBuffer) void {
        send(fn (Id, Sel) callconv(.c) void)(self.obj, sel("commit"));
    }

    pub fn retainIt(self: CommandBuffer) void {
        retain(self.obj);
    }

    pub fn releaseIt(self: CommandBuffer) void {
        release(self.obj);
    }

    pub fn abandon(_: CommandBuffer) void {}

    pub fn status(self: CommandBuffer) Status {
        return @fromBackingInt(@intCast(send(fn (Id, Sel) callconv(.c) usize)(self.obj, sel("status"))));
    }

    /// Waits for completion and checks the status: anything but completed
    /// is an error, with Metal's description.
    pub fn wait(self: CommandBuffer, diag: *Diag) Error!void {
        send(fn (Id, Sel) callconv(.c) void)(self.obj, sel("waitUntilCompleted"));
        const st = self.status();
        if (st == .completed) return;
        const err = send(fn (Id, Sel) callconv(.c) ?Id)(self.obj, sel("error"));
        const code: isize = if (err) |e| send(fn (Id, Sel) callconv(.c) isize)(e, sel("code")) else 0;
        diag.set("a GPU command buffer failed (status {d}, MTLCommandBufferError {d}: {s}){s}", .{ @backingInt(st), code, errorText(err), hint(code) });
        return error.GpuCommandFailed;
    }

    /// Seconds the GPU spent on this command buffer (after completion).
    pub fn gpuSeconds(self: CommandBuffer) f64 {
        const a = send(fn (Id, Sel) callconv(.c) f64)(self.obj, sel("GPUStartTime"));
        const b = send(fn (Id, Sel) callconv(.c) f64)(self.obj, sel("GPUEndTime"));
        return b - a;
    }

    fn hint(code: isize) []const u8 {
        return switch (code) {
            2 => " (the GPU timed out: the work of one command buffer took too long; use a smaller batch size)",
            8 => " (the GPU ran out of memory; use a smaller batch size)",
            else => "",
        };
    }
};

pub const Encoder = struct {
    obj: Id,

    pub fn setPipeline(self: *const Encoder, p: Pipeline) void {
        send(fn (Id, Sel, Id) callconv(.c) void)(self.obj, sel("setComputePipelineState:"), p.obj);
    }

    pub fn setBuffer(self: *const Encoder, b: Buffer, offset: usize, index: usize) void {
        std.debug.assert(offset <= b.len);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(self.obj, sel("setBuffer:offset:atIndex:"), b.obj, b.base_off + offset, index);
    }

    /// Small constant data (at most 4 KB), copied into the command buffer.
    pub fn setBytes(self: *const Encoder, bytes: []const u8, index: usize) void {
        std.debug.assert(bytes.len <= 4096);
        send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(self.obj, sel("setBytes:length:atIndex:"), bytes.ptr, bytes.len, index);
    }

    pub fn setThreadgroupMemory(self: *const Encoder, len: usize, index: usize) void {
        send(fn (Id, Sel, usize, usize) callconv(.c) void)(self.obj, sel("setThreadgroupMemoryLength:atIndex:"), len, index);
    }

    pub fn dispatchGroups(self: *const Encoder, groups: Size, threads: Size) void {
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(self.obj, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
    }

    /// `n` threads in all (the last threadgroup may be partial).
    pub fn dispatchThreads(self: *const Encoder, n: Size, threads: Size) void {
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(self.obj, sel("dispatchThreads:threadsPerThreadgroup:"), n, threads);
    }

    pub fn end(self: *const Encoder) void {
        send(fn (Id, Sel) callconv(.c) void)(self.obj, sel("endEncoding"));
    }
};

test "Metal device opens or is unavailable with a reason" {
    var diag: Diag = .{};
    var dev = Device.open(std.testing.allocator, "kernel void k(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = x[i] * 2 + 1; }", &diag) catch |err| {
        try std.testing.expect(err == error.MetalUnavailable);
        try std.testing.expect(diag.message().len > 0);
        return error.SkipZigTest;
    };
    defer dev.deinit();
    const pool = AutoreleasePool.push();
    defer pool.pop();
    const p = try dev.pipeline("k", &diag);
    defer p.deinit();
    const b = try dev.buffer(64 * 4, &diag);
    defer b.deinit();
    for (b.slice(f32)[0..64], 0..) |*x, i| x.* = @floatFromInt(i);
    const cb = try dev.commandBuffer(true, &diag);
    var failed: ?Error = null;
    var e = try cb.encoder(&failed, &diag);
    e.setPipeline(p);
    e.setBuffer(b, 0, 0);
    e.dispatchThreads(.{ .width = 64 }, .{ .width = 32 });
    e.end();
    cb.commit();
    try cb.wait(&diag);
    for (b.slice(f32)[0..64], 0..) |x, i| try std.testing.expectEqual(@as(f32, @floatFromInt(2 * i + 1)), x);
    // A compile error is reported with Metal's message.
    var d2: Diag = .{};
    try std.testing.expectError(error.ShaderCompileFailed, Device.open(std.testing.allocator, "kernel void broken(", &d2));
    try std.testing.expect(std.mem.indexOf(u8, d2.message(), "do not compile") != null);
}
