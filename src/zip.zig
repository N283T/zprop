//! A reader for the zip archives `torch.save` writes: stored (uncompressed)
//! entries only, which is all torch writes. Reads the central directory
//! (with its ZIP64 extensions), checks every offset and size against the
//! buffer and every entry's CRC-32, and never allocates more than the
//! entry list.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{
    NotAZipFile,
    CorruptZip,
    /// A compressed entry: torch never writes one.
    UnsupportedCompression,
    /// The archive is split over several files.
    UnsupportedMultiDisk,
    CrcMismatch,
} || Allocator.Error;

pub const Entry = struct {
    name: []const u8,
    data: []const u8,
};

pub const Archive = struct {
    entries: []Entry,

    pub fn deinit(self: *Archive, gpa: Allocator) void {
        gpa.free(self.entries);
        self.* = undefined;
    }

    pub fn find(self: *const Archive, name: []const u8) ?Entry {
        for (self.entries) |e| if (std.mem.eql(u8, e.name, name)) return e;
        return null;
    }
};

const eocd_sig = 0x06054b50;
const zip64_locator_sig = 0x07064b50;
const zip64_eocd_sig = 0x06064b50;
const central_sig = 0x02014b50;
const local_sig = 0x04034b50;

fn read16(bytes: []const u8, at: usize) Error!u16 {
    if (at > bytes.len or bytes.len - at < 2) return error.CorruptZip;
    return std.mem.readInt(u16, bytes[at..][0..2], .little);
}

fn read32(bytes: []const u8, at: usize) Error!u32 {
    if (at > bytes.len or bytes.len - at < 4) return error.CorruptZip;
    return std.mem.readInt(u32, bytes[at..][0..4], .little);
}

fn read64(bytes: []const u8, at: usize) Error!u64 {
    if (at > bytes.len or bytes.len - at < 8) return error.CorruptZip;
    return std.mem.readInt(u64, bytes[at..][0..8], .little);
}

fn slice(bytes: []const u8, at: u64, len: u64) Error![]const u8 {
    if (at > bytes.len or len > bytes.len - at) return error.CorruptZip;
    return bytes[@intCast(at)..][0..@intCast(len)];
}

/// Reads the directory of an archive held in `bytes`. Entry names and data
/// point into `bytes`.
pub fn open(gpa: Allocator, bytes: []const u8) Error!Archive {
    if (bytes.len < 22) return error.NotAZipFile;
    // The end of central directory record: 22 bytes plus a comment of at
    // most 65535 bytes.
    var eocd: ?usize = null;
    var p: usize = bytes.len - 22;
    const lowest = if (bytes.len > 22 + 65535) bytes.len - 22 - 65535 else 0;
    while (true) {
        if (std.mem.readInt(u32, bytes[p..][0..4], .little) == eocd_sig) {
            eocd = p;
            break;
        }
        if (p == lowest) break;
        p -= 1;
    }
    const e = eocd orelse return error.NotAZipFile;
    if (try read16(bytes, e + 4) != 0 or try read16(bytes, e + 6) != 0) return error.UnsupportedMultiDisk;
    var count: u64 = try read16(bytes, e + 10);
    var cd_size: u64 = try read32(bytes, e + 12);
    var cd_offset: u64 = try read32(bytes, e + 16);
    if (count == 0xffff or cd_size == 0xffffffff or cd_offset == 0xffffffff) {
        if (e < 20 or try read32(bytes, e - 20) != zip64_locator_sig) return error.CorruptZip;
        const z = try read64(bytes, e - 20 + 8);
        if (z > bytes.len) return error.CorruptZip;
        const zo: usize = @intCast(z);
        if (try read32(bytes, zo) != zip64_eocd_sig) return error.CorruptZip;
        count = try read64(bytes, zo + 32);
        cd_size = try read64(bytes, zo + 40);
        cd_offset = try read64(bytes, zo + 48);
    }
    const cd = try slice(bytes, cd_offset, cd_size);
    // Each central record takes at least 46 bytes.
    if (count > cd.len / 46) return error.CorruptZip;
    const entries = try gpa.alloc(Entry, @intCast(count));
    errdefer gpa.free(entries);
    var at: usize = 0;
    for (entries) |*entry| {
        if (try read32(cd, at) != central_sig) return error.CorruptZip;
        const flags = try read16(cd, at + 8);
        const method = try read16(cd, at + 10);
        const crc = try read32(cd, at + 16);
        var comp_size: u64 = try read32(cd, at + 20);
        var size: u64 = try read32(cd, at + 24);
        const name_len = try read16(cd, at + 28);
        const extra_len = try read16(cd, at + 30);
        const comment_len = try read16(cd, at + 32);
        var local: u64 = try read32(cd, at + 42);
        const name = try slice(cd, at + 46, name_len);
        const extra = try slice(cd, at + 46 + name_len, extra_len);
        // ZIP64 extended information: the fields set to all ones, in order.
        var x: usize = 0;
        while (x + 4 <= extra.len) {
            const id = try read16(extra, x);
            const len = try read16(extra, x + 2);
            const body = try slice(extra, x + 4, len);
            if (id == 0x0001) {
                var q: usize = 0;
                if (size == 0xffffffff) {
                    size = try read64(body, q);
                    q += 8;
                }
                if (comp_size == 0xffffffff) {
                    comp_size = try read64(body, q);
                    q += 8;
                }
                if (local == 0xffffffff) local = try read64(body, q);
            }
            x += 4 + len;
        }
        if (method != 0) return error.UnsupportedCompression;
        if (flags & 1 != 0) return error.UnsupportedCompression; // encrypted
        if (comp_size != size) return error.CorruptZip;
        if (local > bytes.len) return error.CorruptZip;
        const lo: usize = @intCast(local);
        if (try read32(bytes, lo) != local_sig) return error.CorruptZip;
        const l_name = try read16(bytes, lo + 26);
        const l_extra = try read16(bytes, lo + 28);
        const data = try slice(bytes, @as(u64, lo) + 30 + l_name + l_extra, size);
        if (std.hash.Crc32.hash(data) != crc) return error.CrcMismatch;
        entry.* = .{ .name = name, .data = data };
        at += 46 + @as(usize, name_len) + extra_len + comment_len;
    }
    return .{ .entries = entries };
}

const testing = std.testing;

/// A stored archive with the given entries, as `zipfile` writes one.
pub fn writeStoredForTest(gpa: Allocator, names: []const []const u8, datas: []const []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var offsets: std.ArrayList(u32) = .empty;
    defer offsets.deinit(gpa);
    for (names, datas) |name, data| {
        try offsets.append(gpa, @intCast(out.items.len));
        var h: [30]u8 = @splat(0);
        std.mem.writeInt(u32, h[0..4], local_sig, .little);
        std.mem.writeInt(u32, h[14..18], std.hash.Crc32.hash(data), .little);
        std.mem.writeInt(u32, h[18..22], @intCast(data.len), .little);
        std.mem.writeInt(u32, h[22..26], @intCast(data.len), .little);
        std.mem.writeInt(u16, h[26..28], @intCast(name.len), .little);
        try out.appendSlice(gpa, &h);
        try out.appendSlice(gpa, name);
        try out.appendSlice(gpa, data);
    }
    const cd_start = out.items.len;
    for (names, datas, offsets.items) |name, data, off| {
        var h: [46]u8 = @splat(0);
        std.mem.writeInt(u32, h[0..4], central_sig, .little);
        std.mem.writeInt(u32, h[16..20], std.hash.Crc32.hash(data), .little);
        std.mem.writeInt(u32, h[20..24], @intCast(data.len), .little);
        std.mem.writeInt(u32, h[24..28], @intCast(data.len), .little);
        std.mem.writeInt(u16, h[28..30], @intCast(name.len), .little);
        std.mem.writeInt(u32, h[42..46], off, .little);
        try out.appendSlice(gpa, &h);
        try out.appendSlice(gpa, name);
    }
    var t: [22]u8 = @splat(0);
    std.mem.writeInt(u32, t[0..4], eocd_sig, .little);
    std.mem.writeInt(u16, t[8..10], @intCast(names.len), .little);
    std.mem.writeInt(u16, t[10..12], @intCast(names.len), .little);
    std.mem.writeInt(u32, t[12..16], @intCast(out.items.len - cd_start), .little);
    std.mem.writeInt(u32, t[16..20], @intCast(cd_start), .little);
    try out.appendSlice(gpa, &t);
    return out.toOwnedSlice(gpa);
}

test "round trip and corruption" {
    const gpa = testing.allocator;
    const bytes = try writeStoredForTest(gpa, &.{ "a/data.pkl", "a/data/0" }, &.{ "hello", "\x00\x01\x02\x03" });
    defer gpa.free(bytes);
    var z = try open(gpa, bytes);
    defer z.deinit(gpa);
    try testing.expectEqualStrings("hello", z.find("a/data.pkl").?.data);
    try testing.expectEqual(@as(usize, 4), z.find("a/data/0").?.data.len);

    // Every truncation and every single-byte change must give an error or
    // a valid archive, never a crash.
    for (0..bytes.len) |n| {
        if (open(gpa, bytes[0..n])) |zz| {
            var a = zz;
            a.deinit(gpa);
        } else |_| {}
    }
    const copy = try gpa.dupe(u8, bytes);
    defer gpa.free(copy);
    for (0..copy.len) |i| {
        const old = copy[i];
        for ([_]u8{ 0x00, 0xff, old +% 1 }) |v| {
            copy[i] = v;
            if (open(gpa, copy)) |zz| {
                var a = zz;
                a.deinit(gpa);
            } else |_| {}
        }
        copy[i] = old;
    }
    try testing.expectError(error.NotAZipFile, open(gpa, "not a zip file at all, really"));
}
