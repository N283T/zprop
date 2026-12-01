//! A restricted reader for Python pickles (protocols 2 to 5), enough for
//! what `torch.save` writes.
//!
//! Nothing is ever executed or imported: a global (`GLOBAL`,
//! `STACK_GLOBAL`) becomes a `Global` value naming the module and the
//! attribute, and calling one (`REDUCE`, `NEWOBJ`) or setting an object's
//! state (`BUILD`) builds an `Object` that records the callable, its
//! arguments and the state as data. The caller decides what such objects
//! mean (`checkpoint.zig` does, from a fixed table). Persistent ids
//! (`BINPERSID`, how torch refers to tensor storages) are kept as
//! `Persistent` values.
//!
//! Model files are untrusted input: every length is checked against the
//! remaining input, the memo is a hash map (an index of 2^32 - 1 costs no
//! memory), and there is no recursion. The values live in the arena given
//! to `load`.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const Error = error{
    Truncated,
    UnknownOpcode,
    StackUnderflow,
    NoMark,
    BadMemoKey,
    BadValue,
    UnsupportedProtocol,
    NoStop,
} || Allocator.Error;

pub const Global = struct {
    module: []const u8,
    name: []const u8,

    pub fn is(self: Global, module: []const u8, name: []const u8) bool {
        return std.mem.eql(u8, self.module, module) and std.mem.eql(u8, self.name, name);
    }
};

pub const Item = struct { key: Value, value: Value };

pub const List = std.ArrayList(Value);
pub const Dict = std.ArrayList(Item);

/// The result of calling something: `REDUCE` (`callable(*args)`) or
/// `NEWOBJ` (`cls.__new__(cls, *args)`), with what `BUILD`, `SETITEMS`
/// and `APPENDS` later added.
pub const Object = struct {
    callable: Value,
    args: Value,
    newobj: bool,
    state: ?Value = null,
    items: Dict = .empty,
    list: List = .empty,

    /// The global the object was made from, or null.
    pub fn class(self: *const Object) ?Global {
        return switch (self.callable) {
            .global => |g| g.*,
            else => null,
        };
    }
};

pub const Value = union(enum) {
    none,
    bool: bool,
    int: i64,
    /// An integer that does not fit in i64 (little-endian two's
    /// complement bytes).
    big_int: []const u8,
    float: f64,
    string: []const u8,
    bytes: []const u8,
    tuple: []const Value,
    list: *List,
    dict: *Dict,
    set: *List,
    global: *const Global,
    object: *Object,
    persistent: *const Value,

    /// The value stored under a string key, in a dict or in an object built
    /// with dict items (`OrderedDict`, `AttributeDict`). The last setting
    /// of a key wins, as in Python.
    pub fn get(self: Value, key: []const u8) ?Value {
        const items: []const Item = switch (self) {
            .dict => |d| d.items,
            .object => |o| o.items.items,
            else => return null,
        };
        var i = items.len;
        while (i > 0) {
            i -= 1;
            switch (items[i].key) {
                .string => |s| if (std.mem.eql(u8, s, key)) return items[i].value,
                else => {},
            }
        }
        return null;
    }

    /// The items of a dict, or of an object built with dict items.
    pub fn dictItems(self: Value) ?[]const Item {
        return switch (self) {
            .dict => |d| d.items,
            .object => |o| o.items.items,
            else => null,
        };
    }

    /// The elements of a tuple or a list.
    pub fn sequence(self: Value) ?[]const Value {
        return switch (self) {
            .tuple => |t| t,
            .list => |l| l.items,
            else => null,
        };
    }

    pub fn isNone(self: Value) bool {
        return self == .none;
    }
};

const Reader = struct {
    bytes: []const u8,
    pos: usize = 0,

    fn take(self: *Reader, n: u64) Error![]const u8 {
        if (n > self.bytes.len - self.pos) return error.Truncated;
        const s = self.bytes[self.pos..][0..@intCast(n)];
        self.pos += @intCast(n);
        return s;
    }

    fn byte(self: *Reader) Error!u8 {
        return (try self.take(1))[0];
    }

    fn int(self: *Reader, comptime T: type) Error!T {
        return std.mem.readInt(T, (try self.take(@sizeOf(T)))[0..@sizeOf(T)], .little);
    }

    fn line(self: *Reader) Error![]const u8 {
        const rest = self.bytes[self.pos..];
        const nl = std.mem.indexOfScalar(u8, rest, '\n') orelse return error.Truncated;
        self.pos += nl + 1;
        return rest[0..nl];
    }
};

/// Reads one pickle and returns its value. Everything is allocated in
/// `arena` (pass an arena allocator; nothing is freed individually).
pub fn load(arena: Allocator, bytes: []const u8) Error!Value {
    var r: Reader = .{ .bytes = bytes };
    var stack: std.ArrayList(Value) = .empty;
    var marks: std.ArrayList(usize) = .empty;
    var memo: std.AutoHashMapUnmanaged(u32, Value) = .empty;

    while (true) {
        const op = r.byte() catch return error.NoStop;
        switch (op) {
            0x80 => { // PROTO
                const v = try r.byte();
                if (v < 2 or v > 5) return error.UnsupportedProtocol;
            },
            0x95 => _ = try r.take(8), // FRAME: a size hint only
            '.' => { // STOP
                if (stack.items.len == 0) return error.StackUnderflow;
                return stack.items[stack.items.len - 1];
            },
            '(' => try marks.append(arena, stack.items.len), // MARK
            '0' => _ = try pop(&stack), // POP
            '1' => { // POP_MARK
                const m = try popMark(&marks, &stack);
                stack.shrinkRetainingCapacity(m);
            },
            '2' => { // DUP
                const v = try top(&stack);
                try stack.append(arena, v);
            },
            'N' => try stack.append(arena, .none),
            0x88 => try stack.append(arena, .{ .bool = true }),
            0x89 => try stack.append(arena, .{ .bool = false }),
            'K' => try stack.append(arena, .{ .int = try r.byte() }), // BININT1
            'M' => try stack.append(arena, .{ .int = try r.int(u16) }), // BININT2
            'J' => try stack.append(arena, .{ .int = try r.int(i32) }), // BININT
            0x8a, 0x8b => { // LONG1, LONG4
                const n: u64 = if (op == 0x8a) try r.byte() else blk: {
                    const n4 = try r.int(i32);
                    if (n4 < 0) return error.BadValue;
                    break :blk @intCast(n4);
                };
                const b = try r.take(n);
                try stack.append(arena, longValue(b));
            },
            'G' => { // BINFLOAT, big-endian
                const bits = std.mem.readInt(u64, (try r.take(8))[0..8], .big);
                try stack.append(arena, .{ .float = @bitCast(bits) });
            },
            'X' => try stack.append(arena, .{ .string = try r.take(try r.int(u32)) }), // BINUNICODE
            0x8c => try stack.append(arena, .{ .string = try r.take(try r.byte()) }), // SHORT_BINUNICODE
            0x8d => try stack.append(arena, .{ .string = try r.take(try r.int(u64)) }), // BINUNICODE8
            'T' => { // BINSTRING (Python 2 str)
                const n = try r.int(i32);
                if (n < 0) return error.BadValue;
                try stack.append(arena, .{ .string = try r.take(@intCast(n)) });
            },
            'U' => try stack.append(arena, .{ .string = try r.take(try r.byte()) }), // SHORT_BINSTRING
            'B' => try stack.append(arena, .{ .bytes = try r.take(try r.int(u32)) }), // BINBYTES
            'C' => try stack.append(arena, .{ .bytes = try r.take(try r.byte()) }), // SHORT_BINBYTES
            0x8e => try stack.append(arena, .{ .bytes = try r.take(try r.int(u64)) }), // BINBYTES8
            ')' => try stack.append(arena, .{ .tuple = &.{} }),
            't' => { // TUPLE
                const m = try popMark(&marks, &stack);
                const items = try arena.dupe(Value, stack.items[m..]);
                stack.shrinkRetainingCapacity(m);
                try stack.append(arena, .{ .tuple = items });
            },
            0x85, 0x86, 0x87 => { // TUPLE1..3
                const n: usize = op - 0x84;
                if (stack.items.len < n) return error.StackUnderflow;
                const items = try arena.dupe(Value, stack.items[stack.items.len - n ..]);
                stack.shrinkRetainingCapacity(stack.items.len - n);
                try stack.append(arena, .{ .tuple = items });
            },
            ']' => { // EMPTY_LIST
                const l = try arena.create(List);
                l.* = .empty;
                try stack.append(arena, .{ .list = l });
            },
            'l' => { // LIST
                const m = try popMark(&marks, &stack);
                const l = try arena.create(List);
                l.* = .empty;
                try l.appendSlice(arena, stack.items[m..]);
                stack.shrinkRetainingCapacity(m);
                try stack.append(arena, .{ .list = l });
            },
            'a' => { // APPEND
                const v = try pop(&stack);
                try appendTo(arena, try top(&stack), &.{v});
            },
            'e' => { // APPENDS
                const m = try popMark(&marks, &stack);
                if (m == 0) return error.StackUnderflow;
                try appendTo(arena, stack.items[m - 1], stack.items[m..]);
                stack.shrinkRetainingCapacity(m);
            },
            '}' => { // EMPTY_DICT
                const d = try arena.create(Dict);
                d.* = .empty;
                try stack.append(arena, .{ .dict = d });
            },
            'd' => { // DICT
                const m = try popMark(&marks, &stack);
                const d = try arena.create(Dict);
                d.* = .empty;
                try setItems(arena, .{ .dict = d }, stack.items[m..]);
                stack.shrinkRetainingCapacity(m);
                try stack.append(arena, .{ .dict = d });
            },
            's' => { // SETITEM
                if (stack.items.len < 3) return error.StackUnderflow;
                const kv = stack.items[stack.items.len - 2 ..];
                try setItems(arena, stack.items[stack.items.len - 3], kv);
                stack.shrinkRetainingCapacity(stack.items.len - 2);
            },
            'u' => { // SETITEMS
                const m = try popMark(&marks, &stack);
                if (m == 0) return error.StackUnderflow;
                try setItems(arena, stack.items[m - 1], stack.items[m..]);
                stack.shrinkRetainingCapacity(m);
            },
            0x8f => { // EMPTY_SET
                const l = try arena.create(List);
                l.* = .empty;
                try stack.append(arena, .{ .set = l });
            },
            0x90 => { // ADDITEMS
                const m = try popMark(&marks, &stack);
                if (m == 0) return error.StackUnderflow;
                switch (stack.items[m - 1]) {
                    .set => |l| try l.appendSlice(arena, stack.items[m..]),
                    else => return error.BadValue,
                }
                stack.shrinkRetainingCapacity(m);
            },
            0x91 => { // FROZENSET
                const m = try popMark(&marks, &stack);
                const l = try arena.create(List);
                l.* = .empty;
                try l.appendSlice(arena, stack.items[m..]);
                stack.shrinkRetainingCapacity(m);
                try stack.append(arena, .{ .set = l });
            },
            'c' => { // GLOBAL: "module\nname\n"
                const module = try r.line();
                const name = try r.line();
                try stack.append(arena, try global(arena, module, name));
            },
            0x93 => { // STACK_GLOBAL
                const name = try pop(&stack);
                const module = try pop(&stack);
                if (module != .string or name != .string) return error.BadValue;
                try stack.append(arena, try global(arena, module.string, name.string));
            },
            'R', 0x81 => { // REDUCE, NEWOBJ
                const args = try pop(&stack);
                const callable = try pop(&stack);
                if (args != .tuple) return error.BadValue;
                const o = try arena.create(Object);
                o.* = .{ .callable = callable, .args = args, .newobj = op == 0x81 };
                try stack.append(arena, .{ .object = o });
            },
            'b' => { // BUILD
                const state = try pop(&stack);
                switch (try top(&stack)) {
                    .object => |o| o.state = state,
                    // `OrderedDict` state (its attributes): not needed.
                    .dict => {},
                    else => return error.BadValue,
                }
            },
            'Q' => { // BINPERSID
                const pid = try arena.create(Value);
                pid.* = try pop(&stack);
                try stack.append(arena, .{ .persistent = pid });
            },
            'q' => try memo.put(arena, try r.byte(), try top(&stack)), // BINPUT
            'r' => try memo.put(arena, try r.int(u32), try top(&stack)), // LONG_BINPUT
            0x94 => try memo.put(arena, memo.count(), try top(&stack)), // MEMOIZE
            'h' => try stack.append(arena, memo.get(try r.byte()) orelse return error.BadMemoKey), // BINGET
            'j' => try stack.append(arena, memo.get(try r.int(u32)) orelse return error.BadMemoKey), // LONG_BINGET
            else => return error.UnknownOpcode,
        }
    }
}

fn longValue(b: []const u8) Value {
    if (b.len == 0) return .{ .int = 0 };
    if (b.len > 8) return .{ .big_int = b };
    var buf: [8]u8 = if (b[b.len - 1] & 0x80 != 0) @splat(0xff) else @splat(0);
    @memcpy(buf[0..b.len], b);
    return .{ .int = std.mem.readInt(i64, &buf, .little) };
}

fn global(arena: Allocator, module: []const u8, name: []const u8) Error!Value {
    const g = try arena.create(Global);
    g.* = .{ .module = module, .name = name };
    return .{ .global = g };
}

fn pop(stack: *std.ArrayList(Value)) Error!Value {
    return stack.pop() orelse error.StackUnderflow;
}

fn top(stack: *std.ArrayList(Value)) Error!Value {
    if (stack.items.len == 0) return error.StackUnderflow;
    return stack.items[stack.items.len - 1];
}

fn popMark(marks: *std.ArrayList(usize), stack: *std.ArrayList(Value)) Error!usize {
    const m = marks.pop() orelse return error.NoMark;
    if (m > stack.items.len) return error.NoMark;
    return m;
}

fn appendTo(arena: Allocator, target: Value, values: []const Value) Error!void {
    switch (target) {
        .list => |l| try l.appendSlice(arena, values),
        .object => |o| try o.list.appendSlice(arena, values),
        else => return error.BadValue,
    }
}

fn setItems(arena: Allocator, target: Value, kv: []const Value) Error!void {
    if (kv.len % 2 != 0) return error.BadValue;
    const d: *Dict = switch (target) {
        .dict => |d| d,
        .object => |o| &o.items,
        else => return error.BadValue,
    };
    try d.ensureUnusedCapacity(arena, kv.len / 2);
    var i: usize = 0;
    while (i < kv.len) : (i += 2) d.appendAssumeCapacity(.{ .key = kv[i], .value = kv[i + 1] });
}

const testing = std.testing;

test "a small protocol 2 pickle" {
    // pickle.dumps({"a": [1, 2.5, None], "b": ("x", True)}, protocol=2)
    const bytes = "\x80\x02}q\x00(X\x01\x00\x00\x00aq\x01]q\x02(K\x01G@\x04\x00\x00\x00\x00\x00\x00NeX\x01\x00\x00\x00bq\x03X\x01\x00\x00\x00xq\x04\x88\x86q\x05u.";
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const v = try load(arena.allocator(), bytes);
    const a = v.get("a").?.sequence().?;
    try testing.expectEqual(@as(i64, 1), a[0].int);
    try testing.expectEqual(@as(f64, 2.5), a[1].float);
    try testing.expect(a[2].isNone());
    const b = v.get("b").?.sequence().?;
    try testing.expectEqualStrings("x", b[0].string);
    try testing.expect(b[1].bool);
}

test "globals are data, never resolved" {
    // pickle.dumps(os.system, protocol=2) refers to posix.system
    const bytes = "\x80\x02cposix\nsystem\nq\x00.";
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const v = try load(arena.allocator(), bytes);
    try testing.expect(v.global.is("posix", "system"));
}

test "malformed input gives errors" {
    var arena: std.heap.ArenaAllocator = .init(testing.allocator);
    defer arena.deinit();
    const cases = [_][]const u8{ "", "\x80\x02", "\x80\x02X\xff\xff\xff\xff", "\x80\x02h\x05.", "\x80\x02t.", "\x80\x02e.", "\x80\x02N\x01.", "\x80\x09N.", "\x80\x02r\xff\xff\xff\xff." };
    for (cases) |c| {
        if (load(arena.allocator(), c)) |_| return error.TestUnexpectedResult else |_| {}
    }
}
