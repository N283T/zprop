//! Tests against chemprop's own outputs: tiny models (hidden size 8) and
//! the predictions and fingerprints chemprop computed for a few molecules,
//! written by `scripts/compare_models.py fixtures`. Also checks that
//! unsupported models are refused and that damaged model files give errors,
//! never crashes.

const std = @import("std");
const zp = @import("zchemprop");
const data = @import("fixtures/data.zig");
const model_mod = zp.model;
const featurize = zp.featurize;
const testing = std.testing;

const Row = struct {
    kind: []const u8,
    smiles: []const u8,
    values: []const u8,
};

fn rowsOf(name: []const u8, buf: *std.ArrayList(Row)) !void {
    var lines = std.mem.splitScalar(u8, data.expected, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        var f = std.mem.splitScalar(u8, line, '\t');
        if (!std.mem.eql(u8, f.next().?, name)) continue;
        try buf.append(testing.allocator, .{ .kind = f.next().?, .smiles = f.next().?, .values = f.next().? });
    }
}

fn expectClose(expected: []const u8, got: []const f32, what: []const u8, smiles: []const u8) !void {
    var it = std.mem.splitScalar(u8, expected, ',');
    var i: usize = 0;
    while (it.next()) |text| : (i += 1) {
        const e = try std.fmt.parseFloat(f64, text);
        try testing.expect(i < got.len);
        const g: f64 = got[i];
        if (@abs(e - g) > 1e-5 + 1e-4 * @abs(e)) {
            std.debug.print("{s} {s} value {d}: chemprop {d}, zchemprop {d}\n", .{ what, smiles, i, e, g });
            return error.TestExpectedApproxEqAbs;
        }
    }
    try testing.expectEqual(i, got.len);
}

fn checkModel(name: []const u8, bytes: []const u8) !void {
    const gpa = testing.allocator;
    var diag: model_mod.Diagnostic = .{};
    var m = model_mod.load(gpa, bytes, .{}, &diag) catch |err| {
        std.debug.print("{s}: {s}\n", .{ name, diag.message() });
        return err;
    };
    defer m.deinit();
    var rows: std.ArrayList(Row) = .empty;
    defer rows.deinit(gpa);
    try rowsOf(name, &rows);
    try testing.expect(rows.items.len > 0);

    var ws: model_mod.Workspace = .{};
    defer ws.deinit(gpa);
    // All molecules of one kind in one batch.
    for ([_][]const u8{ "predict", "fp0", "fp-1" }) |kind| {
        var batch = featurize.BatchGraph.init(m.d_v, m.d_e);
        defer batch.deinit(gpa);
        var selected: std.ArrayList(Row) = .empty;
        defer selected.deinit(gpa);
        for (rows.items) |r| {
            if (!std.mem.eql(u8, r.kind, kind)) continue;
            var g = try featurize.fromSmiles(gpa, r.smiles, m.atom_mode, .{}, null);
            defer g.deinit(gpa);
            try batch.append(gpa, &g);
            try selected.append(gpa, r);
        }
        try testing.expect(selected.items.len > 0);
        const is_predict = std.mem.eql(u8, kind, "predict");
        const index: i64 = if (std.mem.eql(u8, kind, "fp0")) 0 else -1;
        const width = if (is_predict) m.outputSize() else m.encodingSize(index);
        const out = try gpa.alloc(f32, batch.n_mols * width);
        defer gpa.free(out);
        if (is_predict) {
            try model_mod.predict(&m, gpa, &ws, &batch, out);
        } else {
            try model_mod.encode(&m, gpa, &ws, &batch, index, out);
        }
        for (selected.items, 0..) |r, i| try expectClose(r.values, out[i * width ..][0..width], name, r.smiles);
    }
}

test "fixture models give chemprop's outputs" {
    inline for (data.models) |entry| {
        const name = entry[0];
        if (comptime !std.mem.startsWith(u8, name, "refused_")) try checkModel(name, entry[1]);
    }
}

test "unsupported models are refused" {
    inline for (data.models) |entry| {
        if (comptime std.mem.startsWith(u8, entry[0], "refused_")) {
            var diag: model_mod.Diagnostic = .{};
            try testing.expectError(error.UnsupportedModel, model_mod.load(testing.allocator, entry[1], .{}, &diag));
            try testing.expect(std.mem.indexOf(u8, diag.message(), "unsupported model") != null);
        }
    }
}

/// Loads, or fails cleanly; a model that loads is freed.
fn tryLoad(bytes: []const u8) void {
    var diag: model_mod.Diagnostic = .{};
    if (model_mod.load(testing.allocator, bytes, .{}, &diag)) |m| {
        var mm = m;
        mm.deinit();
    } else |_| {}
}

test "damaged model files give errors, not crashes" {
    const gpa = testing.allocator;
    const bytes = data.models[0][1];
    // Truncations of the file.
    var n: usize = 0;
    while (n < bytes.len) : (n += 97) tryLoad(bytes[0..n]);
    // Changed bytes of the pickle, in an archive with valid checksums, so
    // that the pickle reader and the model loader see them.
    var archive = try zp.zip.open(gpa, bytes);
    defer archive.deinit(gpa);
    const names = try gpa.alloc([]const u8, archive.entries.len);
    defer gpa.free(names);
    const datas = try gpa.alloc([]const u8, archive.entries.len);
    defer gpa.free(datas);
    var pkl_index: usize = 0;
    for (archive.entries, names, datas, 0..) |e, *nm, *d, i| {
        nm.* = e.name;
        d.* = e.data;
        if (std.mem.endsWith(u8, e.name, "/data.pkl")) pkl_index = i;
    }
    const pkl = try gpa.dupe(u8, datas[pkl_index]);
    defer gpa.free(pkl);
    datas[pkl_index] = pkl;
    var prng: std.Random.DefaultPrng = .init(0x5eed);
    const r = prng.random();
    for (0..1500) |_| {
        const pos = r.uintLessThan(usize, pkl.len);
        const old = pkl[pos];
        pkl[pos] = switch (r.uintLessThan(u8, 4)) {
            0 => 0,
            1 => 0xff,
            2 => old +% 1,
            else => r.int(u8),
        };
        const z = try zp.zip.writeStoredForTest(gpa, names, datas);
        defer gpa.free(z);
        tryLoad(z);
        pkl[pos] = old;
    }
    // Truncated pickles.
    n = 0;
    while (n < pkl.len) : (n += 13) {
        datas[pkl_index] = pkl[0..n];
        const z = try zp.zip.writeStoredForTest(gpa, names, datas);
        defer gpa.free(z);
        tryLoad(z);
    }
}
