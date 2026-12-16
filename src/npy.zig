//! Minimal NumPy `.npy` v1.0 writer for C-contiguous little-endian float32 arrays.

const std = @import("std");
const builtin = @import("builtin");

/// Writes `data` as a 2D C-contiguous `<f4` NumPy `.npy` v1.0 array of shape `(rows, cols)`.
pub fn writeF32(w: *std.Io.Writer, rows: usize, cols: usize, data: []const f32) std.Io.Writer.Error!void {
    std.debug.assert(data.len == rows * cols);
    var hdr_buf: [256]u8 = undefined;
    const dict = std.fmt.bufPrint(
        &hdr_buf,
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({d}, {d}), }}",
        .{ rows, cols },
    ) catch unreachable;
    const unpadded = dict.len + 1;
    const pad = (64 - ((10 + unpadded) % 64)) % 64;
    const header_len: u16 = @intCast(unpadded + pad);
    try w.writeAll("\x93NUMPY\x01\x00");
    try w.writeAll(&std.mem.toBytes(std.mem.nativeToLittle(u16, header_len)));
    try w.writeAll(dict);
    if (pad > 0) try w.splatByteAll(' ', pad);
    try w.writeByte('\n');

    if (comptime builtin.cpu.arch.endian() == .little) {
        try w.writeAll(std.mem.sliceAsBytes(data));
    } else {
        var tmp: [1024]u32 = undefined;
        var off: usize = 0;
        while (off < data.len) {
            const n = @min(tmp.len, data.len - off);
            for (tmp[0..n], data[off .. off + n]) |*d, v| {
                d.* = std.mem.nativeToLittle(u32, @bitCast(v));
            }
            try w.writeAll(std.mem.sliceAsBytes(tmp[0..n]));
            off += n;
        }
    }
}

test "npy writeF32 writes valid v1.0 header and payload" {
    const gpa = std.testing.allocator;
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    const vals = [_]f32{ 1.5, -2.25, std.math.nan(f32), 0.0, 42.0, -0.125 };
    try writeF32(&aw.writer, 2, 3, &vals);
    const bytes = aw.written();

    try std.testing.expectEqualStrings("\x93NUMPY", bytes[0..6]);
    try std.testing.expectEqual(@as(u8, 1), bytes[6]);
    try std.testing.expectEqual(@as(u8, 0), bytes[7]);
    const hlen = std.mem.readInt(u16, bytes[8..10], .little);
    try std.testing.expectEqual(@as(usize, 0), (10 + hlen) % 64);
    try std.testing.expectEqual(@as(u8, '\n'), bytes[10 + hlen - 1]);
    const hdr = bytes[10 .. 10 + hlen];
    try std.testing.expect(std.mem.startsWith(u8, hdr, "{'descr': '<f4', 'fortran_order': False, 'shape': (2, 3), }"));
    const payload = bytes[10 + hlen ..];
    try std.testing.expectEqual(vals.len * 4, payload.len);
    for (vals, 0..) |v, i| {
        const raw = std.mem.readInt(u32, payload[i * 4 ..][0..4], .little);
        try std.testing.expectEqual(@as(u32, @bitCast(v)), raw);
    }
}

test "npy writeF32 handles empty rows" {
    const gpa = std.testing.allocator;
    var aw: std.Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();

    try writeF32(&aw.writer, 0, 8, &.{});
    const bytes = aw.written();
    const hlen = std.mem.readInt(u16, bytes[8..10], .little);
    try std.testing.expectEqual(@as(usize, 0), (10 + hlen) % 64);
    try std.testing.expectEqual(@as(usize, 10 + hlen), bytes.len);
}
