//! Training against chemprop's own runs, without Python: the vectors and
//! traces of `tests/fixtures/training_data.zig`, written by
//! `scripts/make_training_fixtures.py`.
//!
//! - numpy's MT19937 permutations and PCG64 shuffles, chemprop's random
//!   splits and scaffold-balanced allocation: exact;
//! - two tiny chemprop runs (regression with row and task weights and
//!   clipping; four-task classification with missing labels and batch
//!   norm): the initial weights bit for bit, the batch order of every epoch
//!   and the learning rate of every step exactly, the loss of every step,
//!   the validation loss of every epoch and the best model's weights within
//!   chemprop's own deviation when its matrix products are rounded
//!   differently (float64), plus a small floor.

const std = @import("std");
const zp = @import("zprop");
const data = @import("fixtures/training_data.zig");
const rng = zp.rng;
const split = zp.split;
const train = zp.train;
const net = zp.net;
const featurize = zp.featurize;
const testing = std.testing;

test "MT19937 permutations as numpy's RandomState" {
    inline for (data.mt_permutations) |v| {
        var a: [v[1]]u32 = undefined;
        for (&a, 0..) |*x, i| x.* = @intCast(i);
        var g = rng.Mt19937.init(v[0]);
        rng.shuffle(&g, u32, &a);
        try testing.expectEqualSlices(u32, v[2], &a);
    }
}

test "PCG64 shuffles as numpy's default_rng, cumulative" {
    inline for (data.pcg_shuffles) |v| {
        var a: [v[1]]u32 = undefined;
        for (&a, 0..) |*x, i| x.* = @intCast(i);
        var g = rng.Pcg64.init(v[0]);
        inline for (v[2]) |round| {
            rng.shuffle(&g, u32, &a);
            try testing.expectEqualSlices(u32, round, &a);
        }
    }
}

test "random splits as chemprop's make_split_indices" {
    const gpa = testing.allocator;
    inline for (data.random_splits) |v| {
        if (split.random(gpa, v[0], v[1], v[2])) |sets_c| {
            var sets = sets_c;
            defer sets.deinit(gpa);
            try testing.expect(v[3]);
            try testing.expectEqualSlices(u32, v[4], sets.train);
            try testing.expectEqualSlices(u32, v[5], sets.val);
            try testing.expectEqualSlices(u32, v[6], sets.@"test");
        } else |err| {
            if (v[3]) return err;
        }
    }
}

test "scaffold-balanced allocation as chemprop's make_split_indices" {
    const gpa = testing.allocator;
    inline for (data.scaffold_splits) |v| {
        if (split.scaffoldBalanced(gpa, v[0], v[1], v[2])) |sets_c| {
            var sets = sets_c;
            defer sets.deinit(gpa);
            try testing.expect(v[3]);
            try testing.expectEqualSlices(u32, v[4], sets.train);
            try testing.expectEqualSlices(u32, v[5], sets.val);
            try testing.expectEqualSlices(u32, v[6], sets.@"test");
        } else |err| {
            if (v[3]) return err;
        }
    }
}

/// The rows of a fixture CSV: SMILES in column 0, the weight column `wt`
/// if present, every other column a target (empty for missing).
const Csv = struct {
    graphs: []featurize.MolGraph,
    y: []f32,
    w: []f32,
    t: usize,

    fn read(gpa: std.mem.Allocator, arena: std.mem.Allocator, text: []const u8) !Csv {
        var table = try zp.csv.parse(gpa, text);
        defer table.deinit();
        const header = table.rows[0];
        const rows = table.rows[1..];
        var wt: ?usize = null;
        var targets: std.ArrayList(usize) = .empty;
        for (header[1..], 1..) |h, k| {
            if (std.mem.eql(u8, h, "wt")) wt = k else try targets.append(arena, k);
        }
        const t = targets.items.len;
        const out: Csv = .{
            .graphs = try arena.alloc(featurize.MolGraph, rows.len),
            .y = try arena.alloc(f32, rows.len * t),
            .w = try arena.alloc(f32, rows.len),
            .t = t,
        };
        for (rows, 0..) |r, i| {
            out.graphs[i] = try featurize.fromSmiles(gpa, r[0], .v2, .{}, null);
            for (targets.items, 0..) |c, k| {
                out.y[i * t + k] = if (r[c].len == 0) std.math.nan(f32) else @floatCast(try std.fmt.parseFloat(f64, r[c]));
            }
            out.w[i] = if (wt) |c| @floatCast(try std.fmt.parseFloat(f64, r[c])) else 1;
        }
        return out;
    }
};

fn relDev(got: f64, want: f64) f64 {
    return @abs(got - want) / @max(@abs(want), 1e-12);
}

/// Tensors of a torch file's state dict (`state_dict` of a model file, or
/// the root dict of a bare state dict).
fn stateTensor(file: *zp.torchfile.TorchFile, arena: std.mem.Allocator, key: []const u8, shape: []const u64) ![]f32 {
    const sd = file.root.get("state_dict") orelse file.root;
    const v = sd.get(key) orelse return error.MissingKey;
    return file.floats(arena, v, shape);
}

fn runFixture(comptime fx: anytype, settings_in: train.Settings) !void {
    const gpa = testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const csv = try Csv.read(gpa, arena, fx.data);
    defer for (csv.graphs) |*g| g.deinit(gpa);
    var threaded: std.Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const team = try zp.team.Team.init(gpa, threaded.io(), 2);
    defer team.deinit();
    var log_buf: [256]u8 = undefined;
    var discard: std.Io.Writer.Discarding = .init(&log_buf);
    var settings = settings_in;
    const tw = try arena.alloc(f32, csv.t);
    for (tw) |*x| x.* = if (settings.task_weights.len == 1) settings.task_weights[0] else 1;
    settings.task_weights = tw;
    const names = try arena.alloc([]const u8, csv.t);
    for (names) |*n| n.* = "y";
    settings.output_columns = names;

    // The split chemprop made is the one zprop makes.
    var sets = try split.random(gpa, csv.graphs.len, .{ 0.8, 0.1, 0.1 }, 0);
    defer sets.deinit(gpa);
    try testing.expectEqualSlices(u32, fx.train, sets.train);
    try testing.expectEqualSlices(u32, fx.val, sets.val);
    try testing.expectEqualSlices(u32, fx.test_rows, sets.@"test");

    const dataset: train.Dataset = .{ .graphs = csv.graphs, .y = csv.y, .w = csv.w, .t = csv.t };
    var rep = try train.Replicate.init(.{ .gpa = gpa, .arena = arena, .team = team, .log = &discard.writer, .quiet = true, .trace = true }, &dataset, .{ .train = sets.train, .val = sets.val, .@"test" = sets.@"test" }, &settings, 0);
    const res = try rep.trainModel(0);
    const tr = res.trace.?;

    // Initial weights, bit for bit.
    var init_ref = try zp.torchfile.TorchFile.open(gpa, fx.init);
    defer init_ref.deinit(gpa);
    var init_mine = try zp.torchfile.TorchFile.open(gpa, tr.init_file);
    defer init_mine.deinit(gpa);
    var best_ref = try zp.torchfile.TorchFile.open(gpa, fx.best);
    defer best_ref.deinit(gpa);
    var best_mine = try zp.torchfile.TorchFile.open(gpa, res.file);
    defer best_mine.deinit(gpa);
    const a = settings.arch;
    const keys = [_]struct { []const u8, [2]u64 }{
        .{ "message_passing.W_i.weight", .{ a.d_h, a.d_v + a.d_e } },
        .{ "message_passing.W_h.weight", .{ a.d_h, a.d_h } },
        .{ "message_passing.W_o.weight", .{ a.d_h, a.d_v + a.d_h } },
        .{ "message_passing.W_o.bias", .{ a.d_h, 0 } },
        .{ "predictor.ffn.0.0.weight", .{ a.ffn_hidden[0], a.d_h } },
        .{ "predictor.ffn.0.0.bias", .{ a.ffn_hidden[0], 0 } },
        .{ "predictor.ffn.1.2.weight", .{ a.n_tasks, a.ffn_hidden[0] } },
        .{ "predictor.ffn.1.2.bias", .{ a.n_tasks, 0 } },
    };
    var worst_w: f64 = 0;
    for (keys) |kv| {
        const shape: []const u64 = if (kv[1][1] == 0) kv[1][0..1] else &kv[1];
        const ref0 = try stateTensor(&init_ref, arena, kv[0], shape);
        try testing.expectEqualSlices(f32, ref0, try stateTensor(&init_mine, arena, kv[0], shape));
        const ref1 = try stateTensor(&best_ref, arena, kv[0], shape);
        const mine1 = try stateTensor(&best_mine, arena, kv[0], shape);
        var moved: f64 = 0;
        var diff: f64 = 0;
        for (ref0, ref1, mine1) |x0, x1, m| {
            moved = @max(moved, @abs(@as(f64, x1) - x0));
            diff = @max(diff, @abs(@as(f64, m) - x1));
        }
        if (moved > 0) worst_w = @max(worst_w, diff / moved);
    }
    // Batch orders and learning rates, exactly; losses within chemprop's
    // own float64-products deviation plus a floor of 1e-6.
    try testing.expectEqual(fx.orders.len, tr.orders.items.len);
    inline for (fx.orders, 0..) |o, e| try testing.expectEqualSlices(u32, o, tr.orders.items[e]);
    try testing.expectEqual(fx.lr.len, tr.lr.items.len);
    var worst_loss: f64 = 0;
    inline for (fx.lr, fx.loss, 0..) |lr, loss, i| {
        try testing.expect(relDev(tr.lr.items[i], lr) <= 1e-12);
        worst_loss = @max(worst_loss, relDev(tr.loss.items[i], loss));
    }
    var worst_val: f64 = 0;
    inline for (fx.val_loss, 0..) |v, e| worst_val = @max(worst_val, relDev(res.epochs[e].val_loss.?, v));
    try testing.expect(worst_loss <= fx.dev_loss + 1e-6);
    try testing.expect(worst_val <= fx.dev_val + 1e-6);
    try testing.expect(worst_w <= fx.dev_weights + 1e-5);
    try testing.expectEqual(@as(usize, fx.best_epoch), res.best_epoch);
}

test "regression run with row and task weights and clipping, against chemprop" {
    try runFixture(data.reg, .{
        .arch = .{ .d_v = 72, .d_e = 14, .d_h = 16, .ffn_hidden = &.{16}, .task = .regression, .n_tasks = 1 },
        .epochs = 4,
        .warmup_epochs = 1,
        .batch_size = 8,
        .grad_clip = 0.5,
        .metrics = &.{.mse},
        .pytorch_seed = 7,
        .task_weights = &.{2.5},
        .output_columns = &.{},
    });
}

test "classification run with missing labels and batch norm, against chemprop" {
    try runFixture(data.cls, .{
        .arch = .{ .d_v = 72, .d_e = 14, .d_h = 16, .ffn_hidden = &.{16}, .task = .classification, .n_tasks = 4, .batch_norm = true },
        .epochs = 4,
        .warmup_epochs = 1,
        .batch_size = 6,
        .metrics = &.{ .roc, .binary_mcc },
        .pytorch_seed = 7,
        .task_weights = &.{1},
        .output_columns = &.{},
    });
}

test "written models load and predict what training's evaluation computes, bit for bit" {
    const gpa = testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const csv = try Csv.read(gpa, arena, data.cls.data);
    defer for (csv.graphs) |*g| g.deinit(gpa);
    const acts = [_]net.Activation{ .relu, .{ .leaky_relu = 0.01 }, .{ .elu = 1.0 }, .{ .elu = 0.5 }, .tanh, .prelu };
    const aggs = [_]net.Aggregation{ .norm, .mean, .sum };
    const tasks = [_]net.Task{ .regression, .classification, .multiclass };
    for (acts, 0..) |act, ai| {
        const arch: net.Arch = .{
            .d_v = 72,
            .d_e = 14,
            .d_h = 12,
            .depth = 2 + ai % 3,
            .message_bias = ai % 2 == 1,
            .undirected = ai % 3 == 2,
            .activation = act,
            .aggregation = aggs[ai % 3],
            .batch_norm = ai % 2 == 0,
            .ffn_hidden = if (ai % 2 == 0) &.{ 10, 7 } else &.{9},
            .task = tasks[ai % 3],
            .n_tasks = csv.t,
            .n_classes = if (tasks[ai % 3] == .multiclass) 3 else 0,
        };
        var layout = try net.Layout.init(gpa, arch);
        defer layout.deinit(gpa);
        const params = try arena.alloc(f32, layout.total);
        net.initParams(arch, layout, params, 100 + ai);
        if (layout.prelu) |o| params[o] = 0.2;
        const bn_mean = try arena.alloc(f32, arch.d_h);
        const bn_var = try arena.alloc(f32, arch.d_h);
        for (bn_mean, bn_var, 0..) |*m, *v, k| {
            m.* = 0.01 * @as(f32, @floatFromInt(k));
            v.* = 1 + 0.05 * @as(f32, @floatFromInt(k));
        }
        const t = arch.n_tasks;
        const mean = try arena.alloc(f32, t);
        const scale = try arena.alloc(f32, t);
        for (mean, scale, 0..) |*m, *s, k| {
            m.* = 0.5 - @as(f32, @floatFromInt(k));
            s.* = 1.5 + @as(f32, @floatFromInt(k));
        }
        const tw = try arena.alloc(f32, t);
        @memset(tw, 1);
        const names = try arena.alloc([]const u8, t);
        for (names) |*n| n.* = "y";
        const file = try zp.writer.write(gpa, .{
            .arch = arch,
            .layout = layout,
            .params = params,
            .bn_mean = if (arch.batch_norm) bn_mean else null,
            .bn_var = if (arch.batch_norm) bn_var else null,
            .bn_batches = 3,
            .task_weights = tw,
            .out_mean = if (arch.task == .regression) mean else null,
            .out_scale = if (arch.task == .regression) scale else null,
            .output_columns = names,
            .warmup_epochs = 2,
            .init_lr = 1e-4,
            .max_lr = 1e-3,
            .final_lr = 1e-4,
        });
        defer gpa.free(file);
        var diag: zp.model.Diagnostic = .{};
        var m = zp.model.load(gpa, file, .{}, &diag) catch |err| {
            std.debug.print("{s}\n", .{diag.message()});
            return err;
        };
        defer m.deinit();
        // The whole set as one batch, both ways.
        var bg = featurize.BatchGraph.init(72, 14);
        defer bg.deinit(gpa);
        for (csv.graphs) |*g| try bg.append(gpa, g);
        var index: net.GraphIndex = .{};
        defer index.deinit(gpa);
        try index.build(gpa, bg.n_mols, bg.batch.items, bg.src.items, bg.dst.items);
        const graph = index.graph(bg.n_mols, bg.V.items, bg.E.items, bg.src.items, bg.dst.items, bg.rev.items);
        var cache = try net.Cache(f32).init(gpa, arch, 1);
        defer cache.deinit();
        const the_net: net.Net(f32) = .{ .arch = arch, .layout = layout, .team = null };
        var bn: net.BnState(f32) = .{ .mean = bn_mean, .variance = bn_var };
        const out = try the_net.forward(params, &bn, graph, &cache, .{ .mode = .eval });
        const preds = try arena.alloc(f32, bg.n_mols * m.outputSize());
        var ws: zp.model.Workspace = .{};
        defer ws.deinit(gpa);
        try zp.model.predict(&m, gpa, &ws, &bg, preds);
        switch (arch.task) {
            .regression => for (out, preds, 0..) |z, p, i| {
                try testing.expectEqual(z * scale[i % t] + mean[i % t], p);
            },
            .classification => for (out, preds) |z, p| try testing.expectEqual(zp.tensor.sigmoid(z), p),
            .multiclass => {
                const sm = try arena.dupe(f32, out);
                var i: usize = 0;
                while (i < sm.len) : (i += 3) zp.tensor.softmax(sm[i..][0..3]);
                try testing.expectEqualSlices(f32, sm, preds);
            },
        }
    }
}

test "written baby-chemeleon models roundtrip and match net.forward" {
    const gpa = testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const csv = try Csv.read(gpa, arena, data.reg.data);
    defer for (csv.graphs) |*g| g.deinit(gpa);

    const cases = [_]struct {
        mp: net.MpType,
        agg: net.Aggregation,
        act: net.Activation,
        depth: usize,
        bn: bool,
    }{
        .{ .mp = .jk_dmpnn, .agg = .pna_log, .act = .{ .leaky_relu = 0.1 }, .depth = 3, .bn = false },
        .{ .mp = .jk_dmpnn, .agg = .pna_dual_smooth, .act = .silu, .depth = 4, .bn = true },
        .{ .mp = .vn_dmpnn, .agg = .mean_sum, .act = .gelu, .depth = 3, .bn = false },
        .{ .mp = .vn_dmpnn, .agg = .pna_sum, .act = .silu, .depth = 3, .bn = false },
        .{ .mp = .modern_dmpnn, .agg = .pna_dual, .act = .silu, .depth = 3, .bn = false },
        .{ .mp = .modern_novn, .agg = .pna_dual_balanced, .act = .gelu, .depth = 3, .bn = true },
        .{ .mp = .modern_dmpnn, .agg = .gated_attn_sum, .act = .silu, .depth = 3, .bn = false },
        .{ .mp = .jk_dmpnn, .agg = .gem_sum, .act = .relu, .depth = 3, .bn = false },
    };

    for (cases, 0..) |c, ci| {
        const arch: net.Arch = .{
            .d_v = 72,
            .d_e = 14,
            .d_h = 12,
            .depth = c.depth,
            .mp_type = c.mp,
            .activation = c.act,
            .aggregation = c.agg,
            .batch_norm = c.bn,
            .ffn_hidden = &.{10},
            .task = .regression,
            .n_tasks = csv.t,
        };
        var layout = try net.Layout.init(gpa, arch);
        defer layout.deinit(gpa);
        const params = try arena.alloc(f32, layout.total);
        net.initParams(arch, layout, params, 200 + ci);
        const bn_mean = try arena.alloc(f32, arch.d_h);
        const bn_var = try arena.alloc(f32, arch.d_h);
        for (bn_mean, bn_var, 0..) |*m, *v, k| {
            m.* = 0.02 * @as(f32, @floatFromInt(k));
            v.* = 1.0 + 0.03 * @as(f32, @floatFromInt(k));
        }
        const t = arch.n_tasks;
        const mean = try arena.alloc(f32, t);
        const scale = try arena.alloc(f32, t);
        @memset(mean, 0.25);
        @memset(scale, 1.5);
        const tw = try arena.alloc(f32, t);
        @memset(tw, 1);
        const names = try arena.alloc([]const u8, t);
        for (names) |*n| n.* = "y";

        const file = try zp.writer.write(gpa, .{
            .arch = arch,
            .layout = layout,
            .params = params,
            .bn_mean = if (arch.batch_norm) bn_mean else null,
            .bn_var = if (arch.batch_norm) bn_var else null,
            .bn_batches = 2,
            .task_weights = tw,
            .out_mean = mean,
            .out_scale = scale,
            .output_columns = names,
            .warmup_epochs = 1,
            .init_lr = 1e-4,
            .max_lr = 1e-3,
            .final_lr = 1e-4,
        });
        defer gpa.free(file);

        var diag: zp.model.Diagnostic = .{};
        var m = zp.model.load(gpa, file, .{}, &diag) catch |err| {
            std.debug.print("case {d}: {s}\n", .{ ci, diag.message() });
            return err;
        };
        defer m.deinit();

        var bg = featurize.BatchGraph.init(72, 14);
        defer bg.deinit(gpa);
        for (csv.graphs) |*g| try bg.append(gpa, g);
        var index: net.GraphIndex = .{};
        defer index.deinit(gpa);
        try index.build(gpa, bg.n_mols, bg.batch.items, bg.src.items, bg.dst.items);
        const graph = index.graph(bg.n_mols, bg.V.items, bg.E.items, bg.src.items, bg.dst.items, bg.rev.items);
        var cache = try net.Cache(f32).init(gpa, arch, 1);
        defer cache.deinit();
        const the_net: net.Net(f32) = .{ .arch = arch, .layout = layout, .team = null };
        var bn: net.BnState(f32) = .{ .mean = bn_mean, .variance = bn_var };
        const out = try the_net.forward(params, &bn, graph, &cache, .{ .mode = .eval });
        const preds = try arena.alloc(f32, bg.n_mols * m.outputSize());
        var ws: zp.model.Workspace = .{};
        defer ws.deinit(gpa);
        try zp.model.predict(&m, gpa, &ws, &bg, preds);
        for (out, preds, 0..) |z, p, i| {
            try testing.expectApproxEqAbs(z * scale[i % t] + mean[i % t], p, 1e-5);
        }
    }
}

test "load and fingerprint real baby-chemeleon checkpoints if present on disk" {
    const gpa = testing.allocator;
    const paths = [_]struct {
        path: []const u8,
        d_h: usize,
        mp: net.MpType,
    }{
        .{ .path = "/home/nagaet/ghq/github.com/N283T/baby-chemeleon/runs/distill-omni-v3-jkpna512-s2026/export/mp.pt", .d_h = 512, .mp = .jk_dmpnn },
        .{ .path = "/home/nagaet/ghq/github.com/N283T/baby-chemeleon/runs/exp_niche_and_featcal/Curated5_TA_0.20/mp.pt", .d_h = 1024, .mp = .jk_dmpnn },
        .{ .path = "/home/nagaet/ghq/github.com/N283T/baby-chemeleon/data/benchmarks/chemeleon_mp.pt", .d_h = 2048, .mp = .dmpnn },
    };
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const csv = try Csv.read(gpa, arena_state.allocator(), data.reg.data);
    defer for (csv.graphs) |*g| g.deinit(gpa);
    for (paths) |p| {
        const bytes = std.Io.Dir.cwd().readFileAlloc(testing.io, p.path, gpa, .unlimited) catch |err| switch (err) {
            error.FileNotFound => continue,
            else => return err,
        };
        defer gpa.free(bytes);
        var diag: zp.model.Diagnostic = .{};
        var m = zp.model.load(gpa, bytes, .{}, &diag) catch |err| {
            std.debug.print("failed to load {s}: {s}\n", .{ p.path, diag.message() });
            return err;
        };
        defer m.deinit();
        try testing.expect(m.is_encoder_only);
        try testing.expectEqual(p.d_h, m.d_h);
        try testing.expectEqual(p.mp, m.mp_type);
        try testing.expectEqual(p.d_h, m.encodingSize(-1));

        var bg = featurize.BatchGraph.init(72, 14);
        defer bg.deinit(gpa);
        try bg.append(gpa, &csv.graphs[0]);
        var ws: zp.model.Workspace = .{};
        defer ws.deinit(gpa);
        const fp = try gpa.alloc(f32, m.encodingSize(-1));
        defer gpa.free(fp);
        try zp.model.encode(&m, gpa, &ws, &bg, -1, fp);
        for (fp) |v| try testing.expect(std.math.isFinite(v));
    }
}

test "copyFoundationWeights and train.Settings.foundation transfer encoder + readout weights while keeping FFN fresh" {
    const gpa = testing.allocator;
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const csv = try Csv.read(gpa, arena, data.reg.data);
    defer for (csv.graphs) |*g| g.deinit(gpa);
    const ds: train.Dataset = .{ .graphs = csv.graphs, .y = csv.y, .w = csv.w, .t = csv.t };

    const arch: net.Arch = .{
        .d_v = 72,
        .d_e = 14,
        .d_h = 16,
        .depth = 3,
        .mp_type = .modern_dmpnn,
        .activation = .silu,
        .aggregation = .pna_dual_balanced,
        .ffn_hidden = &.{16},
        .task = .regression,
        .n_tasks = 1,
    };
    var layout = try net.Layout.init(gpa, arch);
    defer layout.deinit(gpa);
    const src_params = try gpa.alloc(f32, layout.total);
    defer gpa.free(src_params);
    net.initParams(arch, layout, src_params, 42);
    const tw = [_]f32{1};
    const mean = [_]f32{0.0};
    const scale = [_]f32{1.0};
    const cols = [_][]const u8{"y"};
    const file = try zp.writer.write(gpa, .{
        .arch = arch,
        .layout = layout,
        .params = src_params,
        .bn_mean = null,
        .bn_var = null,
        .bn_batches = 0,
        .task_weights = &tw,
        .out_mean = &mean,
        .out_scale = &scale,
        .output_columns = &cols,
        .warmup_epochs = 1,
        .init_lr = 1e-4,
        .max_lr = 1e-3,
        .final_lr = 1e-4,
    });
    defer gpa.free(file);

    var diag: zp.model.Diagnostic = .{};
    var fm = try zp.model.load(gpa, file, .{}, &diag);
    defer fm.deinit();

    const ft_params = try gpa.alloc(f32, layout.total);
    defer gpa.free(ft_params);
    const fresh = try gpa.alloc(f32, layout.total);
    defer gpa.free(fresh);
    net.initParams(arch, layout, fresh, 99);
    @memcpy(ft_params, fresh);
    train.copyFoundationWeights(arch, layout, ft_params, &fm);

    // Encoder and learned readout parameters match src_params bit-for-bit.
    const ffn_start = layout.ffn_w[0];
    try testing.expectEqualSlices(f32, src_params[0..ffn_start], ft_params[0..ffn_start]);
    // FFN parameters remain untouched (match fresh initParams seed 99).
    try testing.expectEqualSlices(f32, fresh[ffn_start..], ft_params[ffn_start..]);

    // Net forward fingerprint (at z_out, checking end-to-end training with foundation) works cleanly.
    var threaded: std.Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const team = try zp.team.Team.init(gpa, threaded.io(), 2);
    defer team.deinit();
    var log_buf: [256]u8 = undefined;
    var discard: std.Io.Writer.Discarding = .init(&log_buf);
    const n_rows = ds.graphs.len;
    const rows = try arena.alloc(u32, n_rows);
    for (rows, 0..) |*x, i| x.* = @intCast(i);
    const n_tr = n_rows - 4;
    const sets: train.Sets = .{
        .train = rows[0..n_tr],
        .val = rows[n_tr .. n_tr + 2],
        .@"test" = rows[n_tr + 2 ..],
    };
    const settings: train.Settings = .{
        .arch = arch,
        .epochs = 2,
        .warmup_epochs = 1,
        .batch_size = 6,
        .metrics = &.{.mse},
        .pytorch_seed = 99,
        .task_weights = &tw,
        .output_columns = &cols,
        .foundation = &fm,
    };
    var rep = try train.Replicate.init(.{ .gpa = gpa, .arena = arena, .team = team, .log = &discard.writer, .quiet = true }, &ds, sets, &settings, 0);
    const res = try rep.trainModel(0);

    var reloaded = try zp.model.load(gpa, res.file, .{}, &diag);
    defer reloaded.deinit();
    try testing.expectEqual(net.MpType.modern_dmpnn, reloaded.mp_type);
    var bg = featurize.BatchGraph.init(72, 14);
    defer bg.deinit(gpa);
    for (sets.@"test") |r_idx| try bg.append(gpa, &ds.graphs[r_idx]);
    var ws: zp.model.Workspace = .{};
    defer ws.deinit(gpa);
    const out = try gpa.alloc(f32, res.test_preds.len);
    defer gpa.free(out);
    try zp.model.predict(&reloaded, gpa, &ws, &bg, out);
    try testing.expectEqualSlices(f32, res.test_preds, out);
}
