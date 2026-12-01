//! Train/validation/test splits as chemprop's `make_split_indices` makes
//! them through astartes (`chemprop/data/splitting.py`,
//! `astartes/main.py`), quirks included:
//!
//! - the sizes are normalized as astartes does: when the three do not sum
//!   to 1.0 (in floating point, train + test + val), train and test are
//!   divided by the sum but validation is not (so 0.7/0.1/0.2 gives
//!   slightly different counts than 0.7/0.1/0.2 renormalized would);
//! - a random split is numpy's `RandomState(seed).permutation`, rotated
//!   left by one (scikit-learn's `train_test_split` with
//!   `train_size = n - 1`); train and validation take `floor(n * size)`,
//!   test the rest;
//! - with a validation or test size of 0 it is a two-way split, the
//!   remainder going to whichever set is not 0;
//! - sizes (1, 0, 0) put every row into training in file order;
//! - a scaffold-balanced split fills test, then validation, then training
//!   with whole scaffold groups, smallest first, the small groups shuffled
//!   by numpy's `default_rng(seed)`.
//!
//! An empty training or test set (or validation set, when its size is not
//! 0) is an error, as in astartes.

const std = @import("std");
const Allocator = std.mem.Allocator;
const rng = @import("rng.zig");

pub const Sets = struct {
    train: []u32,
    val: []u32,
    @"test": []u32,

    pub fn deinit(self: *Sets, gpa: Allocator) void {
        gpa.free(self.train);
        gpa.free(self.val);
        gpa.free(self.@"test");
        self.* = undefined;
    }
};

pub const Error = error{
    /// Sizes astartes refuses (both train and test 0, a single size
    /// outside (0, 1)).
    InvalidSizes,
    /// The data are too few for the sizes: a set came out empty.
    EmptySet,
} || Allocator.Error;

/// The sizes astartes ends up with, and whether chemprop's validation and
/// test sets are swapped afterwards.
const Plan = struct {
    train: f64,
    val: f64,
    @"test": f64,
    /// Two-way split with `test` as the second set.
    two_way: bool,
    /// chemprop asked for (train, val, 0): the second set is validation.
    swap: bool,
};

fn plan(sizes: [3]f64) Error!Plan {
    // chemprop: a test size of 0 is passed to astartes as the validation
    // size (and the sets swapped back afterwards); a validation size of 0
    // makes it a two-way split.
    var train = sizes[0];
    var val = sizes[1];
    var test_size = sizes[2];
    var swap = false;
    if (sizes[1] == 0 or sizes[2] == 0) {
        if (sizes[2] == 0) {
            test_size = sizes[1];
            swap = true;
        }
        val = 0;
    }
    // astartes' `_normalize_split_sizes`.
    if (train == 0 and test_size == 0) return error.InvalidSizes;
    if (val == 0) {
        if (train != 0 and test_size != 0) {
            if (train + test_size != 1.0) {
                train = train / (train + test_size);
                test_size = 1.0 - train;
            }
        } else if (train != 0) {
            if (train >= 1.0 or train <= 0) return error.InvalidSizes;
            test_size = 1.0 - train;
        } else {
            if (test_size >= 1.0 or test_size <= 0) return error.InvalidSizes;
            train = 1.0 - test_size;
        }
        return .{ .train = train, .val = 0, .@"test" = test_size, .two_way = true, .swap = swap };
    }
    if (val >= 1.0 or val <= 0) return error.InvalidSizes;
    if (train != 0 and test_size != 0) {
        if (train + test_size + val != 1.0) {
            const norm = train + test_size + val;
            train = train / norm;
            test_size = test_size / norm;
            // astartes leaves the validation size as it was.
        }
    } else if (train != 0) {
        if (train >= 1.0 or train <= 0) return error.InvalidSizes;
        test_size = 1.0 - (train + val);
    } else {
        if (test_size >= 1.0 or test_size <= 0) return error.InvalidSizes;
        train = 1.0 - (test_size + val);
    }
    return .{ .train = train, .val = val, .@"test" = test_size, .two_way = false, .swap = false };
}

fn floorCount(n: usize, f: f64) usize {
    const x = @floor(@as(f64, @floatFromInt(n)) * f);
    if (!(x > 0)) return 0;
    return @min(n, @as(usize, @intFromFloat(x)));
}

fn allInTrain(gpa: Allocator, n: usize) Error!Sets {
    const train = try gpa.alloc(u32, n);
    for (train, 0..) |*t, i| t.* = @intCast(i);
    return .{ .train = train, .val = try gpa.alloc(u32, 0), .@"test" = try gpa.alloc(u32, 0) };
}

fn isAllTrain(sizes: [3]f64) bool {
    return sizes[0] == 1.0 and sizes[1] == 0.0 and sizes[2] == 0.0;
}

/// chemprop's random split of `n` rows (`--split random`).
pub fn random(gpa: Allocator, n: usize, sizes: [3]f64, seed: u32) Error!Sets {
    if (isAllTrain(sizes)) return allInTrain(gpa, n);
    const p = try plan(sizes);
    if (n > std.math.maxInt(u32)) return error.OutOfMemory;
    const perm = try gpa.alloc(u32, n);
    defer gpa.free(perm);
    for (perm, 0..) |*x, i| x.* = @intCast(i);
    var g = rng.Mt19937.init(seed);
    rng.shuffle(&g, u32, perm);
    // scikit-learn's train_test_split(train_size=n-1): train = perm[1:],
    // test = perm[:1]; astartes concatenates them.
    const order = try gpa.alloc(u32, n);
    defer gpa.free(order);
    if (n > 0) {
        @memcpy(order[0 .. n - 1], perm[1..]);
        order[n - 1] = perm[0];
    }
    // astartes' interpolative sampling.
    const n_train = floorCount(n, p.train);
    const n_val = floorCount(n, p.val);
    const n_test = n - @min(n, n_train + n_val);
    return finish(gpa, p, order[0..n_train], order[n_train .. n_train + n_val], order[n_train + n_val ..][0..n_test]);
}

fn finish(gpa: Allocator, p: Plan, train: []const u32, val: []const u32, test_set: []const u32) Error!Sets {
    // astartes' `_check_actual_split`.
    if (train.len == 0 or test_set.len == 0) return error.EmptySet;
    if (p.val != 0 and val.len == 0) return error.EmptySet;
    var sets: Sets = .{ .train = try gpa.dupe(u32, train), .val = &.{}, .@"test" = &.{} };
    errdefer gpa.free(sets.train);
    sets.val = try gpa.dupe(u32, val);
    errdefer gpa.free(sets.val);
    sets.@"test" = try gpa.dupe(u32, test_set);
    if (p.swap) std.mem.swap([]u32, &sets.val, &sets.@"test");
    return sets;
}

/// chemprop's scaffold-balanced split: `groups[i]` is the scaffold group
/// of row `i`, numbered by first appearance (0, 1, 2, ... in row order).
pub fn scaffoldBalanced(gpa: Allocator, groups: []const u32, sizes: [3]f64, seed: u32) Error!Sets {
    const n = groups.len;
    if (isAllTrain(sizes)) return allInTrain(gpa, n);
    const p = try plan(sizes);
    var n_groups: usize = 0;
    for (groups) |g| n_groups = @max(n_groups, @as(usize, g) + 1);
    const counts = try gpa.alloc(u32, n_groups);
    defer gpa.free(counts);
    @memset(counts, 0);
    for (groups) |g| counts[g] += 1;
    // Members of each group in ascending row order.
    const starts = try gpa.alloc(u32, n_groups + 1);
    defer gpa.free(starts);
    starts[0] = 0;
    for (counts, 0..) |c, i| starts[i + 1] = starts[i] + c;
    const members = try gpa.alloc(u32, n);
    defer gpa.free(members);
    const fill = try gpa.dupe(u32, starts[0..n_groups]);
    defer gpa.free(fill);
    for (groups, 0..) |g, i| {
        members[fill[g]] = @intCast(i);
        fill[g] += 1;
    }

    const n_train = floorCount(n, p.train);
    const n_val = floorCount(n, p.val);
    const n_test = floorCount(n, p.@"test");
    const max_small = if (p.val == 0) @min(n_train, n_test) else @min(n_test, n_val);
    // Groups sorted by size, stable (first appearance breaks ties).
    const order = try gpa.alloc(u32, n_groups);
    defer gpa.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    std.sort.insertion(u32, order, counts, struct {
        fn lt(c: []const u32, a: u32, b: u32) bool {
            return c[a] < c[b];
        }
    }.lt);
    var n_small: usize = 0;
    while (n_small < order.len and counts[order[n_small]] <= max_small) n_small += 1;
    var g = rng.Pcg64.init(seed);
    rng.shuffle(&g, u32, order[0..n_small]);

    var train: std.ArrayList(u32) = .empty;
    defer train.deinit(gpa);
    var val: std.ArrayList(u32) = .empty;
    defer val.deinit(gpa);
    var test_set: std.ArrayList(u32) = .empty;
    defer test_set.deinit(gpa);
    for (order) |grp| {
        const m = members[starts[grp]..starts[grp + 1]];
        if (test_set.items.len + m.len <= n_test) {
            try test_set.appendSlice(gpa, m);
        } else if (val.items.len + m.len <= n_val) {
            try val.appendSlice(gpa, m);
        } else {
            try train.appendSlice(gpa, m);
        }
    }
    return finish(gpa, p, train.items, val.items, test_set.items);
}

/// chemprop's `parse_indices`: a JSON list of integers or a string such as
/// "0-2,4" (inclusive ranges).
pub fn parseIndexText(gpa: Allocator, text: []const u8) !std.ArrayList(u32) {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    var it = std.mem.splitScalar(u8, text, ',');
    while (it.next()) |part_raw| {
        const part = std.mem.trim(u8, part_raw, " \t");
        if (std.mem.indexOfScalar(u8, part[@min(part.len, 1)..], '-')) |d0| {
            const d = d0 + @min(part.len, 1);
            const a = try std.fmt.parseInt(u32, std.mem.trim(u8, part[0..d], " "), 10);
            const b = try std.fmt.parseInt(u32, std.mem.trim(u8, part[d + 1 ..], " "), 10);
            if (b < a) continue;
            if (b - a > 1 << 28) return error.Overflow;
            var x = a;
            while (true) : (x += 1) {
                try out.append(gpa, x);
                if (x == b) break;
            }
        } else {
            try out.append(gpa, try std.fmt.parseInt(u32, part, 10));
        }
    }
    return out;
}

const testing = std.testing;

test "size normalization as astartes" {
    // 0.7 + 0.2 + 0.1 != 1.0 in floating point: train and test are
    // renormalized, validation is not.
    const p = try plan(.{ 0.7, 0.1, 0.2 });
    try testing.expect(p.train != 0.7);
    try testing.expectEqual(@as(f64, 0.1), p.val);
    const q = try plan(.{ 0.8, 0.1, 0.1 });
    try testing.expectEqual(@as(f64, 0.8), q.train);
    const r = try plan(.{ 0.9, 0.1, 0.0 });
    try testing.expect(r.two_way and r.swap);
    try testing.expectError(error.InvalidSizes, plan(.{ 0, 0, 0 }));
}

test "index text" {
    var l = try parseIndexText(testing.allocator, "0-2,4, 7-7");
    defer l.deinit(testing.allocator);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 4, 7 }, l.items);
}

test "all rows in training, too few rows" {
    const gpa = testing.allocator;
    var s = try random(gpa, 5, .{ 1.0, 0.0, 0.0 }, 3);
    defer s.deinit(gpa);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 2, 3, 4 }, s.train);
    try testing.expectEqual(@as(usize, 0), s.val.len + s.@"test".len);
    // Four rows with 0.8/0.1/0.1: validation (and test) cannot be filled.
    try testing.expectError(error.EmptySet, random(gpa, 4, .{ 0.8, 0.1, 0.1 }, 0));
    try testing.expectError(error.EmptySet, scaffoldBalanced(gpa, &.{ 0, 0, 0, 0 }, .{ 0.8, 0.1, 0.1 }, 0));
}
