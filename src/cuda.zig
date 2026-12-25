//! A thin layer over NVIDIA's CUDA Driver API and NVRTC (`dlopen` at run
//! time): the build needs no CUDA SDK, no `nvcc`, and links only libc on
//! GNU Linux. Shaders are compiled to PTX from source via NVRTC when a
//! `Device` is opened.
//!
//! Only GNU Linux builds compile the loader; elsewhere (`linux-musl`,
//! macOS, etc.) `Device.open` returns `error.CudaUnavailable`.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const types = @import("gpu_types.zig");

pub const Error = types.Error;
pub const Diag = types.Diag;
pub const Size = types.Size;

/// Whether this build can load CUDA at run time.
pub const enabled = builtin.os.tag == .linux and builtin.link_libc;

const CUresult = c_int;
const CUdevice = c_int;
const CUcontext = *anyopaque;
const CUmodule = *anyopaque;
const CUfunction = *anyopaque;
const CUstream = *anyopaque;
const CUevent = *anyopaque;
const CUdeviceptr = u64;
const nvrtcProgram = *anyopaque;
const nvrtcResult = c_int;

const CU_SUCCESS: CUresult = 0;
const NVRTC_SUCCESS: nvrtcResult = 0;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_EVENT_DEFAULT: c_uint = 0;
const CU_EVENT_DISABLE_TIMING: c_uint = 2;
const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
const CU_JIT_ERROR_LOG_BUFFER: c_uint = 5;
const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_uint = 6;

const Runtime = struct {
    // Driver API
    cuInit: *const fn (c_uint) callconv(.c) CUresult,
    cuDeviceGet: *const fn (*CUdevice, c_int) callconv(.c) CUresult,
    cuDeviceGetCount: *const fn (*c_int) callconv(.c) CUresult,
    cuDeviceGetName: *const fn ([*]u8, c_int, CUdevice) callconv(.c) CUresult,
    cuDeviceTotalMem: *const fn (*usize, CUdevice) callconv(.c) CUresult,
    cuDeviceGetAttribute: *const fn (*c_int, c_int, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRetain: *const fn (*?CUcontext, CUdevice) callconv(.c) CUresult,
    cuDevicePrimaryCtxRelease: *const fn (CUdevice) callconv(.c) CUresult,
    cuCtxSetCurrent: *const fn (?CUcontext) callconv(.c) CUresult,
    cuModuleLoadDataEx: *const fn (*?CUmodule, *const anyopaque, c_uint, [*]c_uint, [*]?*anyopaque) callconv(.c) CUresult,
    cuModuleUnload: *const fn (CUmodule) callconv(.c) CUresult,
    cuModuleGetFunction: *const fn (*?CUfunction, CUmodule, [*:0]const u8) callconv(.c) CUresult,
    cuFuncGetAttribute: *const fn (*c_int, c_int, CUfunction) callconv(.c) CUresult,
    cuMemAlloc: *const fn (*CUdeviceptr, usize) callconv(.c) CUresult,
    cuMemFree: *const fn (CUdeviceptr) callconv(.c) CUresult,
    cuMemAllocHost: *const fn (*?*anyopaque, usize) callconv(.c) CUresult,
    cuMemFreeHost: *const fn (*anyopaque) callconv(.c) CUresult,
    cuMemsetD8Async: *const fn (CUdeviceptr, u8, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyHtoDAsync: *const fn (CUdeviceptr, *const anyopaque, usize, CUstream) callconv(.c) CUresult,
    cuMemcpyDtoHAsync: *const fn (*anyopaque, CUdeviceptr, usize, CUstream) callconv(.c) CUresult,
    cuStreamCreate: *const fn (*?CUstream, c_uint) callconv(.c) CUresult,
    cuStreamDestroy: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamSynchronize: *const fn (CUstream) callconv(.c) CUresult,
    cuStreamWaitEvent: *const fn (CUstream, CUevent, c_uint) callconv(.c) CUresult,
    cuEventCreate: *const fn (*?CUevent, c_uint) callconv(.c) CUresult,
    cuEventDestroy: *const fn (CUevent) callconv(.c) CUresult,
    cuEventRecord: *const fn (CUevent, CUstream) callconv(.c) CUresult,
    cuEventSynchronize: *const fn (CUevent) callconv(.c) CUresult,
    cuEventElapsedTime: *const fn (*f32, CUevent, CUevent) callconv(.c) CUresult,
    cuLaunchKernel: *const fn (CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, [*]?*anyopaque, ?[*]?*anyopaque) callconv(.c) CUresult,
    cuGetErrorString: *const fn (CUresult, *[*:0]const u8) callconv(.c) CUresult,
    // NVRTC
    nvrtcVersion: ?*const fn (*c_int, *c_int) callconv(.c) nvrtcResult,
    nvrtcCreateProgram: *const fn (*?nvrtcProgram, [*:0]const u8, [*:0]const u8, c_int, ?[*][*:0]const u8, ?[*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcDestroyProgram: *const fn (*?nvrtcProgram) callconv(.c) nvrtcResult,
    nvrtcCompileProgram: *const fn (nvrtcProgram, c_int, [*][*:0]const u8) callconv(.c) nvrtcResult,
    nvrtcGetPTXSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetPTX: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetProgramLogSize: *const fn (nvrtcProgram, *usize) callconv(.c) nvrtcResult,
    nvrtcGetProgramLog: *const fn (nvrtcProgram, [*]u8) callconv(.c) nvrtcResult,
    nvrtcGetErrorString: *const fn (nvrtcResult) callconv(.c) [*:0]const u8,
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
    runtime = loadNow();
    runtime_once.store(if (runtime == null) 1 else 2, .release);
    return if (runtime) |*r| r else null;
}

fn dlopenAny(names: []const [:0]const u8) ?*anyopaque {
    for (names) |name| {
        if (std.c.dlopen(name.ptr, .{ .LAZY = true })) |h| return h;
    }
    return null;
}

fn sym(comptime T: type, handle: *anyopaque, name: [:0]const u8) ?T {
    const p = std.c.dlsym(handle, name.ptr) orelse return null;
    return @ptrCast(@alignCast(p));
}

fn loadNow() ?Runtime {
    _ = std.c.dlopen("/usr/lib/wsl/lib/libdxcore.so", .{ .LAZY = true, .GLOBAL = true });
    const cu = dlopenAny(&.{
        "libcuda.so.1",
        "libcuda.so",
        "/usr/lib/wsl/lib/libcuda.so.1",
        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
        "/usr/lib/aarch64-linux-gnu/libcuda.so.1",
        "/usr/lib64/libcuda.so.1",
    }) orelse return null;
    const nvrtc = dlopenAny(&.{
        "libnvrtc.so",
        "libnvrtc.so.13",
        "libnvrtc.so.12",
        "/usr/local/cuda/lib64/libnvrtc.so",
        "/usr/local/cuda/lib64/libnvrtc.so.13",
        "/usr/local/cuda/lib64/libnvrtc.so.12",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc.so",
        "/usr/lib/x86_64-linux-gnu/libnvrtc.so",
        "/usr/lib/aarch64-linux-gnu/libnvrtc.so",
    }) orelse return null;
    for ([_][:0]const u8{
        "libnvrtc-builtins.so",
        "libnvrtc-builtins.so.13.1",
        "libnvrtc-builtins.so.13",
        "libnvrtc-builtins.so.12",
        "/usr/local/cuda/lib64/libnvrtc-builtins.so",
        "/usr/local/cuda/targets/x86_64-linux/lib/libnvrtc-builtins.so",
    }) |bname| {
        if (std.c.dlopen(bname.ptr, .{ .LAZY = true, .GLOBAL = true }) != null) break;
    }
    return .{
        .cuInit = sym(@FieldType(Runtime, "cuInit"), cu, "cuInit") orelse return null,
        .cuDeviceGet = sym(@FieldType(Runtime, "cuDeviceGet"), cu, "cuDeviceGet") orelse return null,
        .cuDeviceGetCount = sym(@FieldType(Runtime, "cuDeviceGetCount"), cu, "cuDeviceGetCount") orelse return null,
        .cuDeviceGetName = sym(@FieldType(Runtime, "cuDeviceGetName"), cu, "cuDeviceGetName") orelse return null,
        .cuDeviceTotalMem = sym(@FieldType(Runtime, "cuDeviceTotalMem"), cu, "cuDeviceTotalMem_v2") orelse return null,
        .cuDeviceGetAttribute = sym(@FieldType(Runtime, "cuDeviceGetAttribute"), cu, "cuDeviceGetAttribute") orelse return null,
        .cuDevicePrimaryCtxRetain = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRetain"), cu, "cuDevicePrimaryCtxRetain") orelse return null,
        .cuDevicePrimaryCtxRelease = sym(@FieldType(Runtime, "cuDevicePrimaryCtxRelease"), cu, "cuDevicePrimaryCtxRelease_v2") orelse return null,
        .cuCtxSetCurrent = sym(@FieldType(Runtime, "cuCtxSetCurrent"), cu, "cuCtxSetCurrent") orelse return null,
        .cuModuleLoadDataEx = sym(@FieldType(Runtime, "cuModuleLoadDataEx"), cu, "cuModuleLoadDataEx") orelse return null,
        .cuModuleUnload = sym(@FieldType(Runtime, "cuModuleUnload"), cu, "cuModuleUnload") orelse return null,
        .cuModuleGetFunction = sym(@FieldType(Runtime, "cuModuleGetFunction"), cu, "cuModuleGetFunction") orelse return null,
        .cuFuncGetAttribute = sym(@FieldType(Runtime, "cuFuncGetAttribute"), cu, "cuFuncGetAttribute") orelse return null,
        .cuMemAlloc = sym(@FieldType(Runtime, "cuMemAlloc"), cu, "cuMemAlloc_v2") orelse return null,
        .cuMemFree = sym(@FieldType(Runtime, "cuMemFree"), cu, "cuMemFree_v2") orelse return null,
        .cuMemAllocHost = sym(@FieldType(Runtime, "cuMemAllocHost"), cu, "cuMemAllocHost_v2") orelse return null,
        .cuMemFreeHost = sym(@FieldType(Runtime, "cuMemFreeHost"), cu, "cuMemFreeHost") orelse return null,
        .cuMemsetD8Async = sym(@FieldType(Runtime, "cuMemsetD8Async"), cu, "cuMemsetD8Async") orelse return null,
        .cuMemcpyHtoDAsync = sym(@FieldType(Runtime, "cuMemcpyHtoDAsync"), cu, "cuMemcpyHtoDAsync_v2") orelse return null,
        .cuMemcpyDtoHAsync = sym(@FieldType(Runtime, "cuMemcpyDtoHAsync"), cu, "cuMemcpyDtoHAsync_v2") orelse return null,
        .cuStreamCreate = sym(@FieldType(Runtime, "cuStreamCreate"), cu, "cuStreamCreate") orelse return null,
        .cuStreamDestroy = sym(@FieldType(Runtime, "cuStreamDestroy"), cu, "cuStreamDestroy_v2") orelse return null,
        .cuStreamSynchronize = sym(@FieldType(Runtime, "cuStreamSynchronize"), cu, "cuStreamSynchronize") orelse return null,
        .cuStreamWaitEvent = sym(@FieldType(Runtime, "cuStreamWaitEvent"), cu, "cuStreamWaitEvent") orelse return null,
        .cuEventCreate = sym(@FieldType(Runtime, "cuEventCreate"), cu, "cuEventCreate") orelse return null,
        .cuEventDestroy = sym(@FieldType(Runtime, "cuEventDestroy"), cu, "cuEventDestroy_v2") orelse return null,
        .cuEventRecord = sym(@FieldType(Runtime, "cuEventRecord"), cu, "cuEventRecord") orelse return null,
        .cuEventSynchronize = sym(@FieldType(Runtime, "cuEventSynchronize"), cu, "cuEventSynchronize") orelse return null,
        .cuEventElapsedTime = sym(@FieldType(Runtime, "cuEventElapsedTime"), cu, "cuEventElapsedTime_v2") orelse return null,
        .cuLaunchKernel = sym(@FieldType(Runtime, "cuLaunchKernel"), cu, "cuLaunchKernel") orelse return null,
        .cuGetErrorString = sym(@FieldType(Runtime, "cuGetErrorString"), cu, "cuGetErrorString") orelse return null,
        .nvrtcVersion = sym(*const fn (*c_int, *c_int) callconv(.c) nvrtcResult, nvrtc, "nvrtcVersion"),
        .nvrtcCreateProgram = sym(@FieldType(Runtime, "nvrtcCreateProgram"), nvrtc, "nvrtcCreateProgram") orelse return null,
        .nvrtcDestroyProgram = sym(@FieldType(Runtime, "nvrtcDestroyProgram"), nvrtc, "nvrtcDestroyProgram") orelse return null,
        .nvrtcCompileProgram = sym(@FieldType(Runtime, "nvrtcCompileProgram"), nvrtc, "nvrtcCompileProgram") orelse return null,
        .nvrtcGetPTXSize = sym(@FieldType(Runtime, "nvrtcGetPTXSize"), nvrtc, "nvrtcGetPTXSize") orelse return null,
        .nvrtcGetPTX = sym(@FieldType(Runtime, "nvrtcGetPTX"), nvrtc, "nvrtcGetPTX") orelse return null,
        .nvrtcGetProgramLogSize = sym(@FieldType(Runtime, "nvrtcGetProgramLogSize"), nvrtc, "nvrtcGetProgramLogSize") orelse return null,
        .nvrtcGetProgramLog = sym(@FieldType(Runtime, "nvrtcGetProgramLog"), nvrtc, "nvrtcGetProgramLog") orelse return null,
        .nvrtcGetErrorString = sym(@FieldType(Runtime, "nvrtcGetErrorString"), nvrtc, "nvrtcGetErrorString") orelse return null,
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

fn cuErrText(res: CUresult) []const u8 {
    var s: [*:0]const u8 = "unknown CUDA error";
    _ = rt().cuGetErrorString(res, &s);
    return std.mem.span(s);
}

/// Resident memory of this process in bytes (Linux `/proc/self/statm`; 0
/// elsewhere or on failure).
pub fn residentBytes() u64 {
    if (comptime !enabled) return 0;
    const S = struct {
        extern "c" fn getpagesize() c_int;
        extern "c" fn open(path: [*:0]const u8, flags: c_int) c_int;
        extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
        extern "c" fn close(fd: c_int) c_int;
    };
    const fd = S.open("/proc/self/statm", 0);
    if (fd < 0) return 0;
    defer _ = S.close(fd);
    var buf: [128]u8 = undefined;
    const n = S.read(fd, &buf, buf.len);
    if (n <= 0) return 0;
    var it = std.mem.tokenizeScalar(u8, buf[0..@intCast(n)], ' ');
    _ = it.next() orelse return 0;
    const rss_tok = it.next() orelse return 0;
    const pages = std.fmt.parseInt(u64, rss_tok, 10) catch return 0;
    const psz: u64 = @intCast(@max(S.getpagesize(), 4096));
    return pages * psz;
}

pub const AutoreleasePool = struct {
    pub fn push() AutoreleasePool {
        return .{};
    }
    pub fn pop(_: AutoreleasePool) void {}
};

pub const HostBuffer = struct {
    ptr: [*]u8,
    len: usize,

    pub fn slice(self: HostBuffer) []u8 {
        return self.ptr[0..self.len];
    }

    pub fn deinit(self: HostBuffer) void {
        if (comptime !enabled) return;
        _ = rt().cuMemFreeHost(self.ptr);
    }
};

pub const Buffer = struct {
    ptr: CUdeviceptr,
    len: usize,
    alloc_bytes: *usize,

    pub fn deinit(self: Buffer) void {
        if (comptime !enabled) return;
        _ = rt().cuMemFree(self.ptr);
        self.alloc_bytes.* -|= self.len;
    }

    pub fn same(self: Buffer, other: Buffer) bool {
        return self.ptr == other.ptr;
    }

    pub fn sub(self: Buffer, byte_off: usize, len: usize) Buffer {
        std.debug.assert(byte_off + len <= self.len);
        return .{ .ptr = self.ptr + byte_off, .len = len, .alloc_bytes = self.alloc_bytes };
    }
};

pub const Pipeline = struct {
    func: CUfunction,
    max_threads: usize,

    pub fn deinit(_: Pipeline) void {}
};

pub const Device = struct {
    gpa: Allocator,
    dev: CUdevice,
    cu_ctx: CUcontext,
    module: CUmodule,
    stream: CUstream,
    copy_stream: CUstream,
    upload_event: CUevent,
    timed_events: std.ArrayList(CUevent) = .empty,
    untimed_events: std.ArrayList(CUevent) = .empty,
    alloc_bytes: *usize,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,
    sm_count: usize = 1,
    cc_major: c_int = 0,
    cc_minor: c_int = 0,
    max_buffer: usize,
    working_set: usize,

    /// Opens CUDA device 0, retains its primary context, compiles `source`
    /// with NVRTC, and loads the resulting PTX module.
    pub fn open(gpa: Allocator, source: [:0]const u8, diag: *Diag) Error!Device {
        if (comptime !enabled) {
            diag.set("CUDA is only available on GNU Linux builds; this build is for {t}-{t}", .{ builtin.cpu.arch, builtin.os.tag });
            return error.CudaUnavailable;
        }
        const r = load() orelse {
            diag.set("cannot load libcuda.so.1 or libnvrtc.so", .{});
            return error.CudaUnavailable;
        };
        var res = r.cuInit(0);
        if (res != CU_SUCCESS) {
            diag.set("cuInit failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var count: c_int = 0;
        res = r.cuDeviceGetCount(&count);
        if (res != CU_SUCCESS or count <= 0) {
            diag.set("no CUDA device found (cuDeviceGetCount returned {d})", .{count});
            return error.CudaUnavailable;
        }
        var dev: CUdevice = 0;
        res = r.cuDeviceGet(&dev, 0);
        if (res != CU_SUCCESS) {
            diag.set("cuDeviceGet(0) failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var cu_ctx: ?CUcontext = null;
        res = r.cuDevicePrimaryCtxRetain(&cu_ctx, dev);
        if (res != CU_SUCCESS or cu_ctx == null) {
            diag.set("cuDevicePrimaryCtxRetain failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuDevicePrimaryCtxRelease(dev);
        res = r.cuCtxSetCurrent(cu_ctx);
        if (res != CU_SUCCESS) {
            diag.set("cuCtxSetCurrent failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        var total_mem: usize = 0;
        _ = r.cuDeviceTotalMem(&total_mem, dev);
        var sm: c_int = 1;
        _ = r.cuDeviceGetAttribute(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        var cc_major: c_int = 8;
        var cc_minor: c_int = 0;
        _ = r.cuDeviceGetAttribute(&cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        _ = r.cuDeviceGetAttribute(&cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);

        var ptx = try compilePtx(r, gpa, source, cc_major, cc_minor, diag);
        defer gpa.free(ptx);
        _ = &ptx;

        var err_log: [1024]u8 = undefined;
        var opts = [_]c_uint{ CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES };
        var vals = [_]?*anyopaque{ &err_log, @ptrFromInt(err_log.len) };
        var module: ?CUmodule = null;
        res = r.cuModuleLoadDataEx(&module, ptx.ptr, 2, &opts, &vals);
        if (res != CU_SUCCESS or module == null) {
            const log_len = @min(@intFromPtr(vals[1]), err_log.len);
            const msg = std.mem.sliceTo(err_log[0..log_len], 0);
            diag.set("CUDA PTX load failed ({s}): {s}", .{ cuErrText(res), msg });
            return error.ShaderCompileFailed;
        }
        errdefer _ = r.cuModuleUnload(module.?);

        var stream: ?CUstream = null;
        res = r.cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING);
        if (res != CU_SUCCESS or stream == null) {
            diag.set("cuStreamCreate failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuStreamDestroy(stream.?);

        var copy_stream: ?CUstream = null;
        res = r.cuStreamCreate(&copy_stream, CU_STREAM_NON_BLOCKING);
        if (res != CU_SUCCESS or copy_stream == null) {
            diag.set("cuStreamCreate (copy) failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuStreamDestroy(copy_stream.?);

        var upload_event: ?CUevent = null;
        res = r.cuEventCreate(&upload_event, CU_EVENT_DISABLE_TIMING);
        if (res != CU_SUCCESS or upload_event == null) {
            diag.set("cuEventCreate (upload) failed: {s}", .{cuErrText(res)});
            return error.CudaUnavailable;
        }
        errdefer _ = r.cuEventDestroy(upload_event.?);

        const alloc_bytes = gpa.create(usize) catch {
            diag.set("out of memory", .{});
            return error.GpuOutOfMemory;
        };
        alloc_bytes.* = 0;

        const ws = total_mem - total_mem / 8;
        var self: Device = .{
            .gpa = gpa,
            .dev = dev,
            .cu_ctx = cu_ctx.?,
            .module = module.?,
            .stream = stream.?,
            .copy_stream = copy_stream.?,
            .upload_event = upload_event.?,
            .alloc_bytes = alloc_bytes,
            .sm_count = @intCast(@max(sm, 1)),
            .cc_major = cc_major,
            .cc_minor = cc_minor,
            .max_buffer = ws,
            .working_set = ws,
        };
        var raw_name: [128]u8 = @splat(0);
        if (r.cuDeviceGetName(&raw_name, raw_name.len, dev) == CU_SUCCESS) {
            const s = std.mem.sliceTo(&raw_name, 0);
            self.name_len = @min(s.len, self.name_buf.len);
            @memcpy(self.name_buf[0..self.name_len], s[0..self.name_len]);
        }
        return self;
    }

    fn compilePtx(r: *const Runtime, gpa: Allocator, source: [:0]const u8, cc_major: c_int, cc_minor: c_int, diag: *Diag) Error![:0]u8 {
        var nvrtc_maj: c_int = 0;
        var nvrtc_min: c_int = 0;
        if (r.nvrtcVersion) |vf| _ = vf(&nvrtc_maj, &nvrtc_min);
        var cache_dir_buf: [512]u8 = undefined;
        var cache_path_buf: [640]u8 = undefined;
        var cache_dir: ?[:0]const u8 = null;
        var cache_path: ?[:0]const u8 = null;
        if (comptime builtin.link_libc) {
            var hasher = std.hash.Wyhash.init(0);
            hasher.update(source);
            hasher.update(std.mem.asBytes(&cc_major));
            hasher.update(std.mem.asBytes(&cc_minor));
            hasher.update(std.mem.asBytes(&nvrtc_maj));
            hasher.update(std.mem.asBytes(&nvrtc_min));
            const h = hasher.final();
            const dir_slice: ?[]const u8 = blk: {
                if (std.c.getenv("XDG_CACHE_HOME")) |p| {
                    const s = std.mem.span(p);
                    if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/zprop\x00", .{s}) catch null;
                }
                if (std.c.getenv("HOME")) |p| {
                    const s = std.mem.span(p);
                    if (s.len > 0) break :blk std.fmt.bufPrint(&cache_dir_buf, "{s}/.cache/zprop\x00", .{s}) catch null;
                }
                break :blk null;
            };
            if (dir_slice) |ds| {
                cache_dir = ds[0 .. ds.len - 1 :0];
                if (std.fmt.bufPrint(&cache_path_buf, "{s}/ptx_{x:0>16}_sm{d}{d}.ptx\x00", .{ cache_dir.?, h, cc_major, cc_minor })) |ps| {
                    cache_path = ps[0 .. ps.len - 1 :0];
                    if (readCachedPtx(gpa, cache_path.?)) |cached| return cached;
                } else |_| {}
            }
        }
        var arch_buf: [48]u8 = @splat(0);
        const arch_s = std.fmt.bufPrint(arch_buf[0 .. arch_buf.len - 1], "--gpu-architecture=compute_{d}{d}", .{ cc_major, cc_minor }) catch "--gpu-architecture=compute_80";
        const arch_flag: [*:0]const u8 = @ptrCast(arch_s.ptr);
        const attempts = [_][2][*:0]const u8{
            .{ "--fmad=false", arch_flag },
            .{ "--fmad=false", "--gpu-architecture=compute_80" },
        };
        for (attempts, 0..) |flags, idx| {
            var prog: ?nvrtcProgram = null;
            const cr = r.nvrtcCreateProgram(&prog, source.ptr, "zprop.cu", 0, null, null);
            if (cr != NVRTC_SUCCESS or prog == null) {
                diag.set("nvrtcCreateProgram failed: {s}", .{std.mem.span(r.nvrtcGetErrorString(cr))});
                return error.ShaderCompileFailed;
            }
            defer _ = r.nvrtcDestroyProgram(&prog);
            var flag_ptrs = [_][*:0]const u8{ flags[0], flags[1] };
            const comp = r.nvrtcCompileProgram(prog.?, 2, &flag_ptrs);
            if (comp != NVRTC_SUCCESS) {
                // Retry once with compute_80 if the target compute arch wasn't accepted by NVRTC.
                if (idx == 0 and comp == 5) continue; // NVRTC_ERROR_INVALID_OPTION = 5
                var log_sz: usize = 0;
                _ = r.nvrtcGetProgramLogSize(prog.?, &log_sz);
                const log_buf = gpa.alloc(u8, @max(log_sz, 1)) catch {
                    diag.set("the CUDA shaders do not compile ({s})", .{std.mem.span(r.nvrtcGetErrorString(comp))});
                    return error.ShaderCompileFailed;
                };
                defer gpa.free(log_buf);
                if (log_sz > 0) _ = r.nvrtcGetProgramLog(prog.?, log_buf.ptr);
                const log_txt = if (log_sz > 0) std.mem.sliceTo(log_buf[0..log_sz], 0) else std.mem.span(r.nvrtcGetErrorString(comp));
                diag.set("the CUDA shaders do not compile: {s}", .{log_txt});
                return error.ShaderCompileFailed;
            }
            var ptx_sz: usize = 0;
            if (r.nvrtcGetPTXSize(prog.?, &ptx_sz) != NVRTC_SUCCESS or ptx_sz == 0) {
                diag.set("nvrtcGetPTXSize failed", .{});
                return error.ShaderCompileFailed;
            }
            const ptx = gpa.allocSentinel(u8, ptx_sz - 1, 0) catch {
                diag.set("out of memory", .{});
                return error.GpuOutOfMemory;
            };
            errdefer gpa.free(ptx);
            if (r.nvrtcGetPTX(prog.?, ptx.ptr) != NVRTC_SUCCESS) {
                diag.set("nvrtcGetPTX failed", .{});
                return error.ShaderCompileFailed;
            }
            if (comptime builtin.link_libc) {
                if (cache_dir != null and cache_path != null) writeCachedPtx(cache_dir.?, cache_path.?, ptx);
            }
            return ptx;
        }
        unreachable;
    }

    fn readCachedPtx(gpa: Allocator, path: [:0]const u8) ?[:0]u8 {
        if (comptime !enabled) return null;
        const S = struct {
            extern "c" fn open(p: [*:0]const u8, flags: c_int) c_int;
            extern "c" fn lseek(fd: c_int, offset: isize, whence: c_int) isize;
            extern "c" fn read(fd: c_int, buf: [*]u8, count: usize) isize;
            extern "c" fn close(fd: c_int) c_int;
        };
        const fd = S.open(path.ptr, 0);
        if (fd < 0) return null;
        defer _ = S.close(fd);
        const end = S.lseek(fd, 0, 2);
        if (end <= 0 or end > 32 * 1024 * 1024) return null;
        if (S.lseek(fd, 0, 0) != 0) return null;
        const sz: usize = @intCast(end);
        const buf = gpa.allocSentinel(u8, sz, 0) catch return null;
        var off: usize = 0;
        while (off < sz) {
            const n = S.read(fd, buf.ptr + off, sz - off);
            if (n <= 0) {
                gpa.free(buf);
                return null;
            }
            off += @intCast(n);
        }
        return buf;
    }

    fn writeCachedPtx(dir: [:0]const u8, path: [:0]const u8, ptx: [:0]const u8) void {
        if (comptime !enabled) return;
        const S = struct {
            extern "c" fn mkdir(p: [*:0]const u8, mode: c_uint) c_int;
            extern "c" fn open(p: [*:0]const u8, flags: c_int, mode: c_uint) c_int;
            extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
            extern "c" fn close(fd: c_int) c_int;
            extern "c" fn rename(old: [*:0]const u8, new: [*:0]const u8) c_int;
            extern "c" fn unlink(p: [*:0]const u8) c_int;
            extern "c" fn getpid() c_int;
        };
        // Ensure parent (~/.cache) and zprop cache dir exist.
        var parent_buf: [512]u8 = undefined;
        if (std.mem.lastIndexOfScalar(u8, dir, '/')) |slash| if (slash > 0) {
            if (slash < parent_buf.len) {
                @memcpy(parent_buf[0..slash], dir[0..slash]);
                parent_buf[slash] = 0;
                _ = S.mkdir(@ptrCast(&parent_buf), 0o755);
            }
        };
        _ = S.mkdir(dir.ptr, 0o755);
        var tmp_buf: [700]u8 = undefined;
        const tmp_s = std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{d}\x00", .{ path, S.getpid() }) catch return;
        const tmp_z: [:0]const u8 = tmp_s[0 .. tmp_s.len - 1 :0];
        // O_WRONLY | O_CREAT | O_TRUNC = 1 | 64 | 512 = 577 on Linux
        const fd = S.open(tmp_z.ptr, 577, 0o644);
        if (fd < 0) return;
        var off: usize = 0;
        var ok = true;
        while (off < ptx.len) {
            const n = S.write(fd, ptx.ptr + off, ptx.len - off);
            if (n <= 0) {
                ok = false;
                break;
            }
            off += @intCast(n);
        }
        _ = S.close(fd);
        if (ok) {
            if (S.rename(tmp_z.ptr, path.ptr) != 0) _ = S.unlink(tmp_z.ptr);
        } else {
            _ = S.unlink(tmp_z.ptr);
        }
    }

    pub fn deinit(self: *Device) void {
        if (comptime !enabled) return;
        const r = rt();
        _ = r.cuStreamSynchronize(self.stream);
        _ = r.cuStreamSynchronize(self.copy_stream);
        for (self.timed_events.items) |ev| _ = r.cuEventDestroy(ev);
        self.timed_events.deinit(self.gpa);
        for (self.untimed_events.items) |ev| _ = r.cuEventDestroy(ev);
        self.untimed_events.deinit(self.gpa);
        _ = r.cuEventDestroy(self.upload_event);
        _ = r.cuStreamDestroy(self.copy_stream);
        _ = r.cuStreamDestroy(self.stream);
        _ = r.cuModuleUnload(self.module);
        _ = r.cuDevicePrimaryCtxRelease(self.dev);
        self.gpa.destroy(self.alloc_bytes);
        self.* = undefined;
    }

    pub fn name(self: *const Device) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn backendName(_: *const Device) []const u8 {
        return "CUDA";
    }

    pub fn smCount(self: *const Device) usize {
        return self.sm_count;
    }

    pub fn hasTensorCores(self: *const Device) bool {
        return self.cc_major >= 8;
    }

    pub fn needsStaging(_: *const Device) bool {
        return true;
    }

    pub fn hostBuffer(_: *Device, len: usize, diag: *Diag) Error!HostBuffer {
        if (comptime !enabled) return error.CudaUnavailable;
        const n = @max(len, 16);
        var ptr: ?*anyopaque = null;
        const res = rt().cuMemAllocHost(&ptr, n);
        if (res != CU_SUCCESS or ptr == null) {
            diag.set("cannot allocate {d} bytes of pinned host memory: {s}", .{ n, cuErrText(res) });
            return error.GpuOutOfMemory;
        }
        return .{ .ptr = @ptrCast(ptr.?), .len = n };
    }

    pub fn markUploadReady(self: *Device, diag: *Diag) Error!void {
        if (comptime !enabled) return error.CudaUnavailable;
        const r = rt();
        var res = r.cuEventRecord(self.upload_event, self.copy_stream);
        if (res == CU_SUCCESS) res = r.cuStreamWaitEvent(self.stream, self.upload_event, 0);
        if (res != CU_SUCCESS) {
            diag.set("CUDA stream handoff failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn allocatedBytes(self: *const Device) usize {
        if (comptime !enabled) return 0;
        return self.alloc_bytes.*;
    }

    pub fn pipeline(self: *Device, comptime kernel: [:0]const u8, diag: *Diag) Error!Pipeline {
        if (comptime !enabled) return error.CudaUnavailable;
        const r = rt();
        var func: ?CUfunction = null;
        const res = r.cuModuleGetFunction(&func, self.module, kernel.ptr);
        if (res != CU_SUCCESS or func == null) {
            diag.set("the CUDA kernel '{s}' is missing from the shader module ({s})", .{ kernel, cuErrText(res) });
            return error.PipelineFailed;
        }
        var max_threads: c_int = 1024;
        _ = r.cuFuncGetAttribute(&max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, func.?);
        return .{ .func = func.?, .max_threads = @intCast(@max(max_threads, 1)) };
    }

    /// Allocates `len` bytes in device memory and zeroes them.
    pub fn buffer(self: *Device, len: usize, diag: *Diag) Error!Buffer {
        if (comptime !enabled) return error.CudaUnavailable;
        const r = rt();
        const n = @max(len, 16);
        if (n > self.max_buffer) {
            diag.set("a GPU buffer of {d} bytes exceeds the device's limit of {d} bytes (use a smaller batch size)", .{ n, self.max_buffer });
            return error.GpuOutOfMemory;
        }
        var ptr: CUdeviceptr = 0;
        var res = r.cuMemAlloc(&ptr, n);
        if (res != CU_SUCCESS) {
            diag.set("cannot allocate a GPU buffer of {d} bytes ({d} bytes already allocated): {s}", .{ n, self.allocatedBytes(), cuErrText(res) });
            return error.GpuOutOfMemory;
        }
        res = r.cuMemsetD8Async(ptr, 0, n, self.copy_stream);
        if (res == CU_SUCCESS) res = r.cuStreamSynchronize(self.copy_stream);
        if (res != CU_SUCCESS) {
            _ = r.cuMemFree(ptr);
            diag.set("cannot zero a GPU buffer of {d} bytes: {s}", .{ n, cuErrText(res) });
            return error.GpuOutOfMemory;
        }
        self.alloc_bytes.* += n;
        return .{ .ptr = ptr, .len = n, .alloc_bytes = self.alloc_bytes };
    }

    pub fn writeBufAsync(self: *Device, dst: Buffer, off_bytes: usize, src: []const u8, diag: *Diag) Error!void {
        if (src.len == 0) return;
        std.debug.assert(off_bytes + src.len <= dst.len);
        const res = rt().cuMemcpyHtoDAsync(dst.ptr + off_bytes, src.ptr, src.len, self.copy_stream);
        if (res != CU_SUCCESS) {
            diag.set("CUDA HtoD copy of {d} bytes failed: {s}", .{ src.len, cuErrText(res) });
            return error.GpuCommandFailed;
        }
    }

    pub fn syncUploads(self: *Device, diag: *Diag) Error!void {
        const res = rt().cuStreamSynchronize(self.copy_stream);
        if (res != CU_SUCCESS) {
            diag.set("CUDA upload stream sync failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn readBuf(self: *Device, dst: []u8, src: Buffer, off_bytes: usize, diag: *Diag) Error!void {
        if (dst.len == 0) return;
        std.debug.assert(off_bytes + dst.len <= src.len);
        const r = rt();
        var res = r.cuMemcpyDtoHAsync(dst.ptr, src.ptr + off_bytes, dst.len, self.copy_stream);
        if (res != CU_SUCCESS) {
            diag.set("CUDA DtoH copy of {d} bytes failed: {s}", .{ dst.len, cuErrText(res) });
            return error.GpuCommandFailed;
        }
        res = r.cuStreamSynchronize(self.copy_stream);
        if (res != CU_SUCCESS) {
            diag.set("CUDA download sync failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
    }

    pub fn zeroBuf(self: *Device, dst: Buffer, off_bytes: usize, len_bytes: usize, diag: *Diag) Error!void {
        if (len_bytes == 0) return;
        std.debug.assert(off_bytes + len_bytes <= dst.len);
        const r = rt();
        var res = r.cuMemsetD8Async(dst.ptr + off_bytes, 0, len_bytes, self.copy_stream);
        if (res == CU_SUCCESS) res = r.cuStreamSynchronize(self.copy_stream);
        if (res != CU_SUCCESS) {
            diag.set("CUDA memset of {d} bytes failed: {s}", .{ len_bytes, cuErrText(res) });
            return error.GpuCommandFailed;
        }
    }

    fn acquireEvent(self: *Device, timed: bool, diag: *Diag) Error!CUevent {
        const list = if (timed) &self.timed_events else &self.untimed_events;
        if (list.items.len > 0) return list.pop().?;
        var ev: ?CUevent = null;
        const flags = if (timed) CU_EVENT_DEFAULT else CU_EVENT_DISABLE_TIMING;
        const res = rt().cuEventCreate(&ev, flags);
        if (res != CU_SUCCESS or ev == null) {
            diag.set("cuEventCreate failed: {s}", .{cuErrText(res)});
            return error.GpuCommandFailed;
        }
        return ev.?;
    }

    fn recycleEvent(self: *Device, ev: CUevent, timed: bool) void {
        const list = if (timed) &self.timed_events else &self.untimed_events;
        list.append(self.gpa, ev) catch {
            _ = rt().cuEventDestroy(ev);
        };
    }

    pub fn commandBuffer(self: *Device, timed: bool, diag: *Diag) Error!CommandBuffer {
        if (comptime !enabled) return error.CudaUnavailable;
        const r = rt();
        var start_ev: ?CUevent = null;
        if (timed) {
            start_ev = try self.acquireEvent(true, diag);
            const rec = r.cuEventRecord(start_ev.?, self.stream);
            if (rec != CU_SUCCESS) {
                self.recycleEvent(start_ev.?, true);
                diag.set("cuEventRecord (start) failed: {s}", .{cuErrText(rec)});
                return error.GpuCommandFailed;
            }
        }
        errdefer if (start_ev) |ev| self.recycleEvent(ev, true);
        const end_ev = try self.acquireEvent(timed, diag);
        return .{ .start_ev = start_ev, .end_ev = end_ev, .stream = self.stream, .dev = self, .timed = timed };
    }
};

pub const CommandBuffer = struct {
    start_ev: ?CUevent,
    end_ev: CUevent,
    stream: CUstream,
    dev: *Device,
    timed: bool,

    pub fn encoder(self: CommandBuffer, failed: *?Error, diag: *Diag) Error!Encoder {
        return .{ .stream = self.stream, .failed = failed, .diag = diag };
    }

    pub fn commit(self: CommandBuffer) void {
        _ = rt().cuEventRecord(self.end_ev, self.stream);
    }

    pub fn retainIt(_: CommandBuffer) void {}

    pub fn releaseIt(self: CommandBuffer) void {
        if (self.start_ev) |ev| self.dev.recycleEvent(ev, true);
        self.dev.recycleEvent(self.end_ev, self.timed);
    }

    pub fn abandon(self: CommandBuffer) void {
        self.releaseIt();
    }

    pub fn wait(self: CommandBuffer, diag: *Diag) Error!void {
        const res = rt().cuEventSynchronize(self.end_ev);
        if (res == CU_SUCCESS) return;
        diag.set("CUDA stream failed: {s}", .{cuErrText(res)});
        return error.GpuCommandFailed;
    }

    pub fn gpuSeconds(self: CommandBuffer) f64 {
        const s = self.start_ev orelse return 0;
        var ms: f32 = 0;
        if (rt().cuEventElapsedTime(&ms, s, self.end_ev) != CU_SUCCESS) return 0;
        return @as(f64, ms) / 1000.0;
    }
};

pub const Encoder = struct {
    const max_args = 16;
    const slot_bytes = 64;

    stream: CUstream,
    pipe: ?Pipeline = null,
    slots: [max_args][slot_bytes]u8 align(16) = undefined,
    failed: *?Error,
    diag: *Diag,

    pub fn setPipeline(self: *Encoder, p: Pipeline) void {
        self.pipe = p;
    }

    pub fn setBuffer(self: *Encoder, b: Buffer, offset: usize, index: usize) void {
        std.debug.assert(offset <= b.len);
        std.debug.assert(index < max_args);
        const ptr: CUdeviceptr = b.ptr + offset;
        @memcpy(self.slots[index][0..@sizeOf(CUdeviceptr)], std.mem.asBytes(&ptr));
    }

    pub fn setBytes(self: *Encoder, bytes: []const u8, index: usize) void {
        std.debug.assert(bytes.len <= slot_bytes);
        std.debug.assert(index < max_args);
        @memcpy(self.slots[index][0..bytes.len], bytes);
    }

    pub fn dispatchGroups(self: *Encoder, groups: Size, threads: Size) void {
        const p = self.pipe orelse return;
        if (groups.width == 0 or groups.height == 0 or groups.depth == 0) return;
        var ptrs: [max_args]?*anyopaque = undefined;
        for (&ptrs, &self.slots) |*dst, *s| dst.* = s;
        const gy: c_uint = @intCast(@min(groups.height, 65535));
        const res = rt().cuLaunchKernel(
            p.func,
            @intCast(groups.width),
            gy,
            @intCast(groups.depth),
            @intCast(threads.width),
            @intCast(threads.height),
            @intCast(threads.depth),
            0,
            self.stream,
            &ptrs,
            null,
        );
        if (res != CU_SUCCESS and self.failed.* == null) {
            self.diag.set("cuLaunchKernel failed: {s}", .{cuErrText(res)});
            self.failed.* = error.GpuCommandFailed;
        }
    }

    pub fn dispatchThreads(self: *Encoder, n: Size, threads: Size) void {
        if (n.width == 0 or n.height == 0 or n.depth == 0) return;
        const tw = @max(threads.width, 1);
        const th = @max(threads.height, 1);
        const td = @max(threads.depth, 1);
        self.dispatchGroups(.{
            .width = (n.width + tw - 1) / tw,
            .height = (n.height + th - 1) / th,
            .depth = (n.depth + td - 1) / td,
        }, .{ .width = tw, .height = th, .depth = td });
    }

    pub fn end(_: *Encoder) void {}
};

test "CUDA device opens or is unavailable with a reason" {
    const gpa = std.testing.allocator;
    var diag: Diag = .{};
    var dev = Device.open(gpa, "extern \"C\" __global__ void k(float *x) { int i = blockIdx.x * blockDim.x + threadIdx.x; x[i] = x[i] * 2.0f + 1.0f; }", &diag) catch |err| {
        try std.testing.expect(err == error.CudaUnavailable);
        try std.testing.expect(diag.message().len > 0);
        return error.SkipZigTest;
    };
    defer dev.deinit();
    const p = try dev.pipeline("k", &diag);
    defer p.deinit();
    const b = try dev.buffer(64 * 4, &diag);
    defer b.deinit();
    var host: [64]f32 = undefined;
    for (&host, 0..) |*x, i| x.* = @floatFromInt(i);
    try dev.writeBufAsync(b, 0, std.mem.sliceAsBytes(&host), &diag);
    try dev.syncUploads(&diag);
    const cb = try dev.commandBuffer(true, &diag);
    var failed: ?Error = null;
    var e = try cb.encoder(&failed, &diag);
    e.setPipeline(p);
    e.setBuffer(b, 0, 0);
    e.dispatchThreads(.{ .width = 64 }, .{ .width = 32 });
    e.end();
    cb.commit();
    try cb.wait(&diag);
    cb.releaseIt();
    try std.testing.expect(failed == null);
    var out: [64]f32 = undefined;
    try dev.readBuf(std.mem.sliceAsBytes(&out), b, 0, &diag);
    for (out, 0..) |x, i| try std.testing.expectEqual(@as(f32, @floatFromInt(2 * i + 1)), x);
    var d2: Diag = .{};
    try std.testing.expectError(error.ShaderCompileFailed, Device.open(gpa, "extern \"C\" __global__ void broken(", &d2));
    try std.testing.expect(std.mem.indexOf(u8, d2.message(), "do not compile") != null);
}
