//! Reading and writing CSV (RFC 4180: comma separated, fields with
//! commas, quotes or line breaks quoted, quotes doubled).

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Table = struct {
    /// Field texts, unquoted; rows may have different lengths.
    rows: [][]const []const u8,
    arena: std.heap.ArenaAllocator,

    pub fn deinit(self: *Table) void {
        self.arena.deinit();
        self.* = undefined;
    }
};

pub const Error = error{UnterminatedQuote} || Allocator.Error;

/// Parses a whole CSV text (copied: the table does not refer to it). A
/// final line break does not start an empty row; `\r\n` line ends are
/// accepted. A UTF-8 byte-order mark is skipped.
pub fn parse(gpa: Allocator, text_arg: []const u8) Error!Table {
    var arena: std.heap.ArenaAllocator = .init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    const text_in = try a.dupe(u8, text_arg);
    const text = if (std.mem.startsWith(u8, text_in, "\xef\xbb\xbf")) text_in[3..] else text_in;
    var rows: std.ArrayList([]const []const u8) = .empty;
    var fields: std.ArrayList([]const u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        // One field.
        if (text[i] == '"') {
            var buf: std.ArrayList(u8) = .empty;
            i += 1;
            while (true) {
                if (i >= text.len) return error.UnterminatedQuote;
                if (text[i] == '"') {
                    if (i + 1 < text.len and text[i + 1] == '"') {
                        try buf.append(a, '"');
                        i += 2;
                        continue;
                    }
                    i += 1;
                    break;
                }
                try buf.append(a, text[i]);
                i += 1;
            }
            // Text between the closing quote and the separator is kept.
            const start = i;
            while (i < text.len and text[i] != ',' and text[i] != '\n' and text[i] != '\r') i += 1;
            try buf.appendSlice(a, text[start..i]);
            try fields.append(a, buf.items);
        } else {
            const start = i;
            while (i < text.len and text[i] != ',' and text[i] != '\n' and text[i] != '\r') i += 1;
            try fields.append(a, text[start..i]);
        }
        if (i >= text.len) break;
        switch (text[i]) {
            ',' => {
                i += 1;
                if (i == text.len) try fields.append(a, "");
            },
            '\r', '\n' => {
                if (text[i] == '\r' and i + 1 < text.len and text[i + 1] == '\n') i += 1;
                i += 1;
                try rows.append(a, try fields.toOwnedSlice(a));
            },
            else => unreachable,
        }
    }
    if (fields.items.len > 0) try rows.append(a, try fields.toOwnedSlice(a));
    return .{ .rows = try rows.toOwnedSlice(a), .arena = arena };
}

/// Writes one field, quoted when it needs to be.
pub fn writeField(w: *std.Io.Writer, field: []const u8) std.Io.Writer.Error!void {
    if (std.mem.indexOfAny(u8, field, ",\"\r\n") == null) return w.writeAll(field);
    try w.writeByte('"');
    for (field) |c| {
        if (c == '"') try w.writeByte('"');
        try w.writeByte(c);
    }
    try w.writeByte('"');
}

const testing = std.testing;

test "quoted fields and line ends" {
    var t = try parse(testing.allocator, "smiles,y\r\n\"C,C\",1\nCCO,\"a \"\"b\"\"\"\n");
    defer t.deinit();
    try testing.expectEqual(@as(usize, 3), t.rows.len);
    try testing.expectEqualStrings("C,C", t.rows[1][0]);
    try testing.expectEqualStrings("a \"b\"", t.rows[2][1]);
    try testing.expectError(error.UnterminatedQuote, parse(testing.allocator, "\"abc"));
}
