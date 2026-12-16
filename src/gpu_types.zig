//! Types shared by the Metal (`metal.zig`) and CUDA (`cuda.zig`) backends
//! and the GPU layer (`gpu.zig`).

const std = @import("std");

pub const Error = error{
    /// No Metal device, not an Apple GPU, or Metal could not be loaded.
    MetalUnavailable,
    /// No CUDA device, or the CUDA driver / NVRTC library could not be loaded.
    CudaUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    /// A command buffer / stream operation ended with an error (the message is in `Diag`).
    GpuCommandFailed,
    /// An array would have more elements than the kernels' 32-bit indices
    /// reach (the message names the option to lower).
    GpuBatchTooLarge,
    /// A requested precision (e.g., tf32/bf16) is not supported by the GPU.
    UnsupportedPrecision,
};

pub const Precision = enum { fp32, tf32, bf16 };

pub fn isUnavailable(err: anyerror) bool {
    return err == error.MetalUnavailable or err == error.CudaUnavailable;
}

/// A message for the user: the last GPU failure, with the driver/compiler's text.
pub const Diag = struct {
    buf: [1024]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Diag) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn set(self: *Diag, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch self.buf[0..];
        self.len = s.len;
    }
};

pub const Size = extern struct { width: usize, height: usize = 1, depth: usize = 1 };
