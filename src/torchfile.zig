//! Files written by `torch.save` (the zip format of torch >= 1.6): the
//! pickle in `<prefix>/data.pkl` and the tensor storages it refers to in
//! `<prefix>/data/<key>`. Tensors are recognized from a fixed table of
//! rebuild functions (`torch._utils._rebuild_tensor_v2`,
//! `_rebuild_parameter`); nothing in the file is executed.

const std = @import("std");
const Allocator = std.mem.Allocator;
const zip = @import("zip.zig");
const pickle = @import("pickle.zig");
const Value = pickle.Value;

pub const Error = error{
    /// Not a zip archive: torch's legacy (pre-1.6) format, or not a torch
    /// file at all.
    NotATorchZipFile,
    NoDataPickle,
    BigEndianFile,
    NotATensor,
    MissingStorage,
    UnsupportedDtype,
    BadTensor,
    TensorShapeMismatch,
} || zip.Error || pickle.Error;

pub const DType = enum {
    f64,
    f32,
    f16,
    bf16,
    i64,
    i32,
    i16,
    i8,
    u8,
    bool,

    pub fn size(self: DType) usize {
        return switch (self) {
            .f64, .i64 => 8,
            .f32, .i32 => 4,
            .f16, .bf16, .i16 => 2,
            .i8, .u8, .bool => 1,
        };
    }

    fn fromStorageName(name: []const u8) ?DType {
        const table = [_]struct { []const u8, DType }{
            .{ "DoubleStorage", .f64 },    .{ "FloatStorage", .f32 }, .{ "HalfStorage", .f16 },
            .{ "BFloat16Storage", .bf16 }, .{ "LongStorage", .i64 },  .{ "IntStorage", .i32 },
            .{ "ShortStorage", .i16 },     .{ "CharStorage", .i8 },   .{ "ByteStorage", .u8 },
            .{ "BoolStorage", .bool },
        };
        for (table) |t| if (std.mem.eql(u8, t[0], name)) return t[1];
        return null;
    }
};

/// A tensor as stored: a view (offset, shape, strides in elements) into
/// the bytes of a storage.
pub const TensorRef = struct {
    dtype: DType,
    storage: []const u8,
    offset: u64,
    shape: []const u64,
    stride: []const u64,

    pub fn numel(self: TensorRef) u64 {
        var n: u64 = 1;
        for (self.shape) |d| n = std.math.mul(u64, n, d) catch return std.math.maxInt(u64);
        return n;
    }

    /// Checks that every element lies inside the storage.
    fn check(self: TensorRef) Error!void {
        if (self.shape.len != self.stride.len) return error.BadTensor;
        const elems = self.storage.len / self.dtype.size();
        const n = self.numel();
        if (n == 0) return;
        // A view larger than its storage (zero strides) would make a copy
        // larger than the file: refused.
        if (n > elems) return error.BadTensor;
        var last = self.offset;
        for (self.shape, self.stride) |d, s| {
            const span = std.math.mul(u64, d - 1, s) catch return error.BadTensor;
            last = std.math.add(u64, last, span) catch return error.BadTensor;
        }
        if (last >= elems) return error.BadTensor;
    }

    fn elementF64(self: TensorRef, index: u64) f64 {
        const sz = self.dtype.size();
        const b = self.storage[@intCast(index * sz)..][0..sz];
        return switch (self.dtype) {
            .f64 => @bitCast(std.mem.readInt(u64, b[0..8], .little)),
            .f32 => @as(f32, @bitCast(std.mem.readInt(u32, b[0..4], .little))),
            .f16 => @as(f16, @bitCast(std.mem.readInt(u16, b[0..2], .little))),
            .bf16 => @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, b[0..2], .little)) << 16)),
            .i64 => @floatFromInt(std.mem.readInt(i64, b[0..8], .little)),
            .i32 => @floatFromInt(std.mem.readInt(i32, b[0..4], .little)),
            .i16 => @floatFromInt(std.mem.readInt(i16, b[0..2], .little)),
            .i8 => @floatFromInt(@as(i8, @bitCast(b[0]))),
            .u8, .bool => @floatFromInt(b[0]),
        };
    }
};

pub const TorchFile = struct {
    arena: std.heap.ArenaAllocator,
    archive: zip.Archive,
    prefix: []const u8,
    root: Value,

    /// Reads the directory and the pickle of a file held in `bytes`, which
    /// must outlive the result.
    pub fn open(gpa: Allocator, bytes: []const u8) Error!TorchFile {
        var archive = zip.open(gpa, bytes) catch |err| return switch (err) {
            error.NotAZipFile => error.NotATorchZipFile,
            else => err,
        };
        errdefer archive.deinit(gpa);
        var data_pkl: ?zip.Entry = null;
        var prefix: []const u8 = "";
        for (archive.entries) |e| {
            const slash = std.mem.indexOfScalar(u8, e.name, '/') orelse continue;
            if (std.mem.eql(u8, e.name[slash..], "/data.pkl")) {
                data_pkl = e;
                prefix = e.name[0..slash];
                break;
            }
        }
        const pkl = data_pkl orelse return error.NoDataPickle;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        errdefer arena.deinit();
        const order_name = try std.fmt.allocPrint(arena.allocator(), "{s}/byteorder", .{prefix});
        if (archive.find(order_name)) |e| {
            if (!std.mem.eql(u8, std.mem.trim(u8, e.data, " \r\n"), "little")) return error.BigEndianFile;
        }
        const root = try pickle.load(arena.allocator(), pkl.data);
        return .{ .arena = arena, .archive = archive, .prefix = prefix, .root = root };
    }

    pub fn deinit(self: *TorchFile, gpa: Allocator) void {
        self.archive.deinit(gpa);
        self.arena.deinit();
        self.* = undefined;
    }

    /// The tensor a pickled value stands for, or `error.NotATensor`.
    pub fn tensor(self: *TorchFile, v: Value) Error!TensorRef {
        const o = switch (v) {
            .object => |o| o,
            else => return error.NotATensor,
        };
        const g = o.class() orelse return error.NotATensor;
        const args = o.args.tuple;
        if (g.is("torch._utils", "_rebuild_parameter") or g.is("torch._utils", "_rebuild_parameter_with_state")) {
            if (args.len < 1) return error.BadTensor;
            return self.tensor(args[0]);
        }
        if (!g.is("torch._utils", "_rebuild_tensor_v2")) return error.NotATensor;
        if (args.len < 4) return error.BadTensor;
        const pid = switch (args[0]) {
            .persistent => |p| p.*,
            else => return error.BadTensor,
        };
        // ("storage", torch.XStorage, key, location, numel)
        const t = pid.sequence() orelse return error.BadTensor;
        if (t.len < 5 or t[0] != .string or !std.mem.eql(u8, t[0].string, "storage")) return error.BadTensor;
        const storage_type = switch (t[1]) {
            .global => |gg| gg.*,
            else => return error.BadTensor,
        };
        if (!std.mem.eql(u8, storage_type.module, "torch")) return error.UnsupportedDtype;
        const dtype = DType.fromStorageName(storage_type.name) orelse return error.UnsupportedDtype;
        const key = switch (t[2]) {
            .string => |s| s,
            else => return error.BadTensor,
        };
        const name = try std.fmt.allocPrint(self.arena.allocator(), "{s}/data/{s}", .{ self.prefix, key });
        const entry = self.archive.find(name) orelse return error.MissingStorage;
        const offset = try nonNegative(args[1]);
        const shape = try intList(self.arena.allocator(), args[2]);
        const stride = try intList(self.arena.allocator(), args[3]);
        const ref: TensorRef = .{ .dtype = dtype, .storage = entry.data, .offset = offset, .shape = shape, .stride = stride };
        try ref.check();
        return ref;
    }

    /// A contiguous f32 copy of a tensor whose shape must be `shape`
    /// (leading and trailing dimensions of size 1 must match too). The
    /// caller owns the result.
    pub fn floats(self: *TorchFile, gpa: Allocator, v: Value, shape: []const u64) Error![]f32 {
        const t = try self.tensor(v);
        if (!std.mem.eql(u64, t.shape, shape)) return error.TensorShapeMismatch;
        switch (t.dtype) {
            .f32, .f64, .f16, .bf16 => {},
            else => return error.UnsupportedDtype,
        }
        const n = t.numel();
        const out = try gpa.alloc(f32, @intCast(n));
        errdefer gpa.free(out);
        var idx: [8]u64 = @splat(0);
        if (t.shape.len > idx.len) return error.BadTensor;
        for (out) |*o| {
            var pos = t.offset;
            for (t.shape, 0..) |_, d| pos += idx[d] * t.stride[d];
            o.* = @floatCast(t.elementF64(pos));
            // Next index, last dimension fastest.
            var d = t.shape.len;
            while (d > 0) {
                d -= 1;
                idx[d] += 1;
                if (idx[d] < t.shape[d]) break;
                idx[d] = 0;
            }
        }
        return out;
    }
};

fn nonNegative(v: Value) Error!u64 {
    return switch (v) {
        .int => |i| if (i < 0) error.BadTensor else @intCast(i),
        else => error.BadTensor,
    };
}

fn intList(arena: Allocator, v: Value) Error![]const u64 {
    const items = v.sequence() orelse return error.BadTensor;
    const out = try arena.alloc(u64, items.len);
    for (items, out) |x, *o| o.* = try nonNegative(x);
    return out;
}
