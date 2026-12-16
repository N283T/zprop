//! Writing a trained model as chemprop's `best.pt` (`chemprop.models.utils.
//! save_model`): a `torch.save` zip archive, stored, with the pickle in
//! `archive/data.pkl`, one storage per tensor in `archive/data/<key>` and
//! `archive/version`. Python chemprop loads it with
//! `MPNN.load_from_file` (strict), and so does `model.zig`.
//!
//! The pickle is protocol 2 and holds plain data: dicts, lists, numbers,
//! strings, the classes chemprop rebuilds the modules from (as `GLOBAL`s),
//! `UnscaleTransform(mean, scale)` and, for a LeakyReLU, the torch module
//! with its slope, as calls (`REDUCE`), and the tensors as
//! `torch._utils._rebuild_tensor_v2` calls on persistent storages.
//! `metrics` and `criterion` are `None` (chemprop rebuilds the defaults on
//! loading); the criterion's task weights are in the state dict.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const net = @import("net.zig");

comptime {
    // Storages are written as the bytes of the f32 slices: torch's files
    // are little-endian.
    std.debug.assert(builtin.cpu.arch.endian() == .little);
}

pub const Model = struct {
    arch: net.Arch,
    layout: net.Layout,
    params: []const f32,
    bn_mean: ?[]const f32 = null,
    bn_var: ?[]const f32 = null,
    bn_batches: i64 = 0,
    task_weights: []const f32,
    /// The regression output transform (`UnscaleTransform`).
    out_mean: ?[]const f32 = null,
    out_scale: ?[]const f32 = null,
    output_columns: []const []const u8,
    warmup_epochs: i64,
    init_lr: f64,
    max_lr: f64,
    final_lr: f64,
};

const Storage = struct {
    key: usize,
    bytes: []const u8,
    dtype: enum { f32, i64 },
    numel: usize,
};

const Pickler = struct {
    gpa: Allocator,
    out: std.ArrayList(u8) = .empty,
    storages: std.ArrayList(Storage) = .empty,
    /// Bytes of storages created here (the i64 scalar), freed at the end.
    owned: std.ArrayList([]u8) = .empty,

    fn deinit(self: *Pickler) void {
        self.out.deinit(self.gpa);
        self.storages.deinit(self.gpa);
        for (self.owned.items) |b| self.gpa.free(b);
        self.owned.deinit(self.gpa);
    }

    fn op(self: *Pickler, bytes: []const u8) !void {
        try self.out.appendSlice(self.gpa, bytes);
    }

    fn none(self: *Pickler) !void {
        try self.op("N");
    }

    fn boolean(self: *Pickler, b: bool) !void {
        try self.op(if (b) "\x88" else "\x89");
    }

    fn int(self: *Pickler, v: i64) !void {
        if (v >= 0 and v < 256) {
            try self.op(&.{ 'K', @intCast(v) });
        } else if (v >= std.math.minInt(i32) and v <= std.math.maxInt(i32)) {
            var b: [5]u8 = undefined;
            b[0] = 'J';
            std.mem.writeInt(i32, b[1..5], @intCast(v), .little);
            try self.op(&b);
        } else {
            var b: [10]u8 = undefined;
            b[0] = 0x8a;
            b[1] = 8;
            std.mem.writeInt(i64, b[2..10], v, .little);
            try self.op(&b);
        }
    }

    fn float(self: *Pickler, v: f64) !void {
        var b: [9]u8 = undefined;
        b[0] = 'G';
        std.mem.writeInt(u64, b[1..9], @bitCast(v), .big);
        try self.op(&b);
    }

    fn string(self: *Pickler, s: []const u8) !void {
        var b: [5]u8 = undefined;
        b[0] = 'X';
        std.mem.writeInt(u32, b[1..5], @intCast(s.len), .little);
        try self.op(&b);
        try self.op(s);
    }

    fn global(self: *Pickler, module: []const u8, name: []const u8) !void {
        try self.op("c");
        try self.op(module);
        try self.op("\n");
        try self.op(name);
        try self.op("\n");
    }

    fn mark(self: *Pickler) !void {
        try self.op("(");
    }

    /// Starts a dict: `}(`; end it with `endDict`.
    fn dict(self: *Pickler) !void {
        try self.op("}(");
    }

    fn endDict(self: *Pickler) !void {
        try self.op("u");
    }

    fn key(self: *Pickler, k: []const u8) !void {
        try self.string(k);
    }

    fn floatList(self: *Pickler, v: []const f32) !void {
        try self.op("](");
        for (v) |x| try self.float(x);
        try self.op("e");
    }

    fn intList(self: *Pickler, v: []const usize) !void {
        try self.op("](");
        for (v) |x| try self.int(@intCast(x));
        try self.op("e");
    }

    /// `torch._utils._rebuild_tensor_v2(storage, 0, shape, stride, False,
    /// OrderedDict())`, contiguous.
    fn tensor(self: *Pickler, data: []const u8, dtype: @FieldType(Storage, "dtype"), numel: usize, shape: []const usize) !void {
        const k = self.storages.items.len;
        try self.storages.append(self.gpa, .{ .key = k, .bytes = data, .dtype = dtype, .numel = numel });
        try self.global("torch._utils", "_rebuild_tensor_v2");
        try self.mark();
        // Persistent id: ('storage', torch.FloatStorage, key, 'cpu', numel).
        try self.mark();
        try self.string("storage");
        try self.global("torch", if (dtype == .f32) "FloatStorage" else "LongStorage");
        var kb: [24]u8 = undefined;
        try self.string(std.fmt.bufPrint(&kb, "{d}", .{k}) catch unreachable);
        try self.string("cpu");
        try self.int(@intCast(numel));
        try self.op("t");
        try self.op("Q");
        try self.int(0);
        try self.mark();
        for (shape) |d| try self.int(@intCast(d));
        try self.op("t");
        try self.mark();
        var stride: usize = 1;
        var strides: [4]usize = undefined;
        var i = shape.len;
        while (i > 0) {
            i -= 1;
            strides[i] = stride;
            stride *= shape[i];
        }
        for (strides[0..shape.len]) |s| try self.int(@intCast(s));
        try self.op("t");
        try self.boolean(false);
        try self.global("collections", "OrderedDict");
        try self.op(")R");
        try self.op("tR");
    }

    fn floats(self: *Pickler, name: []const u8, v: []const f32, shape: []const usize) !void {
        try self.key(name);
        try self.tensor(std.mem.sliceAsBytes(v), .f32, v.len, shape);
    }
};

fn activationValue(p: *Pickler, act: net.Activation) !void {
    switch (act) {
        .relu => try p.string("relu"),
        .tanh => try p.string("tanh"),
        .prelu => try p.string("prelu"),
        .silu => try p.string("silu"),
        .gelu => try p.string("gelu"),
        // chemprop's string "elu" builds nn.ELU() (alpha 1); another alpha
        // needs the module.
        .elu => |alpha| if (alpha == 1.0) try p.string("elu") else {
            try p.global("torch.nn.modules.activation", "ELU");
            try p.mark();
            try p.float(alpha);
            try p.op("tR");
        },
        // chemprop's string "leakyrelu" means a slope of 0.1, the CLI's
        // LEAKYRELU 0.01: write the module with its slope.
        .leaky_relu => |s| {
            try p.global("torch.nn.modules.activation", "LeakyReLU");
            try p.mark();
            try p.float(s);
            try p.op("tR");
        },
    }
}

fn archSpecActName(act: net.Activation) []const u8 {
    return switch (act) {
        .relu => "relu",
        .tanh => "tanh",
        .prelu => "prelu",
        .silu => "silu",
        .gelu => "gelu",
        .elu => "elu",
        .leaky_relu => "leakyrelu",
    };
}

fn predictorClass(t: net.Task) []const u8 {
    return switch (t) {
        .regression => "RegressionFFN",
        .classification => "BinaryClassificationFFN",
        .multiclass => "MulticlassClassificationFFN",
    };
}

/// The file's bytes.
pub fn write(gpa: Allocator, m: Model) ![]u8 {
    var p: Pickler = .{ .gpa = gpa };
    defer p.deinit();
    const a = m.arch;
    const l = m.layout;
    const is_modern_spec = a.mp_type != .dmpnn or a.aggregation.isLearned() or a.activation == .silu or a.activation == .gelu;
    try p.op("\x80\x02");
    try p.dict();

    if (is_modern_spec) {
        try p.key("arch_spec");
        try p.dict();
        try p.key("d_v");
        try p.int(@intCast(a.d_v));
        try p.key("d_e");
        try p.int(@intCast(a.d_e));
        try p.key("d_h");
        try p.int(@intCast(a.d_h));
        try p.key("depth");
        try p.int(@intCast(a.depth));
        try p.key("mp_type");
        try p.string(@tagName(a.mp_type));
        try p.key("agg_type");
        try p.string(@tagName(a.aggregation));
        try p.key("activation");
        try p.string(archSpecActName(a.activation));
        try p.key("bias");
        try p.boolean(a.message_bias or a.isModern());
        try p.key("undirected");
        try p.boolean(a.undirected);
        try p.endDict();
    }

    // hyper_parameters
    try p.key("hyper_parameters");
    try p.dict();
    try p.key("batch_norm");
    try p.boolean(a.batch_norm);
    try p.key("metrics");
    try p.none();
    try p.key("warmup_epochs");
    try p.int(m.warmup_epochs);
    try p.key("init_lr");
    try p.float(m.init_lr);
    try p.key("max_lr");
    try p.float(m.max_lr);
    try p.key("final_lr");
    try p.float(m.final_lr);
    try p.key("X_d_transform");
    try p.none();
    try p.key("message_passing");
    try p.dict();
    inline for (.{ .{ "d_v", a.d_v }, .{ "d_e", a.d_e }, .{ "d_h", a.d_h } }) |kv| {
        try p.key(kv[0]);
        try p.int(@intCast(kv[1]));
    }
    try p.key("bias");
    try p.boolean(a.message_bias or a.isModern());
    try p.key("depth");
    try p.int(@intCast(a.depth));
    try p.key("dropout");
    try p.float(a.dropout);
    try p.key("activation");
    try activationValue(&p, a.activation);
    try p.key("undirected");
    try p.boolean(a.undirected);
    try p.key("d_vd");
    try p.none();
    try p.key("V_d_transform");
    try p.none();
    try p.key("graph_transform");
    try p.none();
    try p.key("cls");
    try p.global("chemprop.nn.message_passing.base", "BondMessagePassing");
    try p.endDict();
    try p.key("agg");
    try p.dict();
    try p.key("dim");
    try p.int(0);
    if (a.aggregation == .norm) {
        try p.key("norm");
        try p.float(a.aggregation_norm);
    }
    try p.key("cls");
    try p.global("chemprop.nn.agg", switch (a.aggregation) {
        .mean => "MeanAggregation",
        .sum => "SumAggregation",
        .norm => "NormAggregation",
        else => "MeanAggregation",
    });
    try p.endDict();
    try p.key("predictor");
    try p.dict();
    try p.key("n_tasks");
    try p.int(@intCast(a.n_tasks));
    try p.key("input_dim");
    try p.int(@intCast(a.d_h));
    try p.key("hidden_dim");
    try p.intList(a.ffn_hidden);
    try p.key("n_layers");
    try p.int(@intCast(a.ffn_hidden.len));
    try p.key("dropout");
    try p.float(a.dropout);
    try p.key("activation");
    try activationValue(&p, a.activation);
    try p.key("task_weights");
    try p.none();
    try p.key("threshold");
    try p.none();
    try p.key("criterion");
    try p.none();
    try p.key("output_transform");
    if (m.out_mean) |mean| {
        try p.global("chemprop.nn.transforms", "UnscaleTransform");
        try p.mark();
        try p.floatList(mean);
        try p.floatList(m.out_scale.?);
        try p.op("tR");
    } else try p.none();
    if (a.task == .multiclass) {
        try p.key("n_classes");
        try p.int(@intCast(a.n_classes));
    }
    try p.key("cls");
    try p.global("chemprop.nn.predictors", predictorClass(a.task));
    try p.endDict();
    try p.endDict();

    // state_dict
    try p.key("state_dict");
    try p.dict();
    const params = m.params;
    const dh = a.d_h;
    const dvde = a.d_v + a.d_e;
    var name_buf: [96]u8 = undefined;
    try p.floats("message_passing.W_i.weight", params[l.w_i..][0 .. dh * dvde], &.{ dh, dvde });
    if (l.b_i) |o| try p.floats("message_passing.W_i.bias", params[o..][0..dh], &.{dh});
    if (!a.isModern()) {
        try p.floats("message_passing.W_h.weight", params[l.w_h..][0 .. dh * dh], &.{ dh, dh });
        if (l.b_h) |o| try p.floats("message_passing.W_h.bias", params[o..][0..dh], &.{dh});
        if (l.hop_logits) |o| try p.floats("message_passing.hop_logits", params[o..][0 .. a.depth * dh], &.{ a.depth, dh });
        if (l.vn_init) |o| {
            try p.floats("message_passing.vn_init", params[o..][0..dh], &.{ 1, dh });
            try p.floats("message_passing.vn_norm.weight", params[l.vn_norm_w.?..][0..dh], &.{dh});
            try p.floats("message_passing.vn_mlp.0.weight", params[l.vn_mlp_w1.?..][0 .. dh * dh], &.{ dh, dh });
            try p.floats("message_passing.vn_mlp.0.bias", params[l.vn_mlp_b1.?..][0..dh], &.{dh});
            try p.floats("message_passing.vn_mlp.2.weight", params[l.vn_mlp_w2.?..][0 .. dh * dh], &.{ dh, dh });
            try p.floats("message_passing.vn_mlp.2.bias", params[l.vn_mlp_b2.?..][0..dh], &.{dh});
            try p.floats("message_passing.vn_to_edge.weight", params[l.vn_to_edge.?..][0 .. dh * dh], &.{ dh, dh });
        }
    } else {
        for (0..a.depth - 1) |s| {
            try p.floats(try std.fmt.bufPrint(&name_buf, "message_passing.norms.{d}.weight", .{s}), params[l.hop_norm_w[s]..][0..dh], &.{dh});
            try p.floats(try std.fmt.bufPrint(&name_buf, "message_passing.W_hs.{d}.weight", .{s}), params[l.hop_wh[s]..][0 .. dh * dh], &.{ dh, dh });
            try p.floats(try std.fmt.bufPrint(&name_buf, "message_passing.W_hs.{d}.bias", .{s}), params[l.hop_bh[s]..][0..dh], &.{dh});
            try p.floats(try std.fmt.bufPrint(&name_buf, "message_passing.W_0s.{d}.weight", .{s}), params[l.hop_w0[s]..][0 .. dh * dh], &.{ dh, dh });
        }
        if (l.vn_init) |o| {
            try p.floats("message_passing.vn_init", params[o..][0..dh], &.{ 1, dh });
            for (0..a.depth - 1) |s| {
                try p.floats(try std.fmt.bufPrint(&name_buf, "message_passing.vn_norms.{d}.weight", .{s}), params[l.vn_norms_w[s]..][0..dh], &.{dh});
                try p.floats(try std.fmt.bufPrint(&name_buf, "message_passing.vn_mlps.{d}.0.weight", .{s}), params[l.vn_mlps_w1[s]..][0 .. dh * dh], &.{ dh, dh });
                try p.floats(try std.fmt.bufPrint(&name_buf, "message_passing.vn_mlps.{d}.0.bias", .{s}), params[l.vn_mlps_b1[s]..][0..dh], &.{dh});
                try p.floats(try std.fmt.bufPrint(&name_buf, "message_passing.vn_mlps.{d}.2.weight", .{s}), params[l.vn_mlps_w2[s]..][0 .. dh * dh], &.{ dh, dh });
                try p.floats(try std.fmt.bufPrint(&name_buf, "message_passing.vn_mlps.{d}.2.bias", .{s}), params[l.vn_mlps_b2[s]..][0..dh], &.{dh});
                try p.floats(try std.fmt.bufPrint(&name_buf, "message_passing.vn_to_edges.{d}.weight", .{s}), params[l.vn_to_edges[s]..][0 .. dh * dh], &.{ dh, dh });
            }
        }
        if (l.hop_logits) |o| try p.floats("message_passing.hop_logits", params[o..][0 .. a.depth * dh], &.{ a.depth, dh });
        if (l.out_norm_w) |o| try p.floats("message_passing.out_norm.weight", params[o..][0..a.mpOutIn()], &.{a.mpOutIn()});
    }
    const wo_in = a.mpOutIn();
    try p.floats("message_passing.W_o.weight", params[l.w_o..][0 .. dh * wo_in], &.{ dh, wo_in });
    try p.floats("message_passing.W_o.bias", params[l.b_o..][0..dh], &.{dh});
    if (l.prelu) |o| try p.floats("message_passing.tau.weight", params[o..][0..1], &.{1});
    if (a.batch_norm) {
        try p.floats("bn.weight", params[l.bn_w.?..][0..dh], &.{dh});
        try p.floats("bn.bias", params[l.bn_b.?..][0..dh], &.{dh});
        try p.floats("bn.running_mean", m.bn_mean.?, &.{dh});
        try p.floats("bn.running_var", m.bn_var.?, &.{dh});
        const nb = try gpa.alloc(u8, 8);
        try p.owned.append(gpa, nb);
        std.mem.writeInt(i64, nb[0..8], m.bn_batches, .little);
        try p.key("bn.num_batches_tracked");
        try p.tensor(nb, .i64, 1, &.{});
    }
    for (l.ffn_w, l.ffn_b, l.ffn_in, l.ffn_out, 0..) |w, b, in, out, k| {
        const sub: usize = if (k == 0) 0 else 2;
        if (k > 0) if (l.prelu) |o| {
            try p.floats(try std.fmt.bufPrint(&name_buf, "predictor.ffn.{d}.0.weight", .{k}), params[o..][0..1], &.{1});
        };
        try p.floats(try std.fmt.bufPrint(&name_buf, "predictor.ffn.{d}.{d}.weight", .{ k, sub }), params[w..][0 .. in * out], &.{ out, in });
        try p.floats(try std.fmt.bufPrint(&name_buf, "predictor.ffn.{d}.{d}.bias", .{ k, sub }), params[b..][0..out], &.{out});
    }
    try p.floats("predictor.criterion.task_weights", m.task_weights, &.{ 1, a.n_tasks });
    if (m.out_mean) |mean| {
        try p.floats("predictor.output_transform.mean", mean, &.{ 1, a.n_tasks });
        try p.floats("predictor.output_transform.scale", m.out_scale.?, &.{ 1, a.n_tasks });
    }
    try p.endDict();

    if (a.aggregation.isLearned()) {
        try p.key("agg_state_dict");
        try p.dict();
        if (l.agg_ln_mean_w) |o| {
            try p.floats("ln_mean.weight", params[o..][0..dh], &.{dh});
            try p.floats("ln_mean.bias", params[l.agg_ln_mean_b.?..][0..dh], &.{dh});
            try p.floats("ln_max.weight", params[l.agg_ln_max_w.?..][0..dh], &.{dh});
            try p.floats("ln_max.bias", params[l.agg_ln_max_b.?..][0..dh], &.{dh});
            try p.floats("ln_std.weight", params[l.agg_ln_std_w.?..][0..dh], &.{dh});
            try p.floats("ln_std.bias", params[l.agg_ln_std_b.?..][0..dh], &.{dh});
            if (l.agg_ln_sum_w) |so| {
                try p.floats("ln_sum.weight", params[so..][0..dh], &.{dh});
                try p.floats("ln_sum.bias", params[l.agg_ln_sum_b.?..][0..dh], &.{dh});
            }
        }
        if (l.agg_gate_w1) |w1| {
            const d_mid = dh / 2;
            try p.floats("attn_gate.0.weight", params[w1..][0 .. d_mid * dh], &.{ d_mid, dh });
            try p.floats("attn_gate.0.bias", params[l.agg_gate_b1.?..][0..d_mid], &.{d_mid});
            try p.floats("attn_gate.2.weight", params[l.agg_gate_w2.?..][0 .. 4 * d_mid], &.{ 4, d_mid });
            try p.floats("attn_gate.2.bias", params[l.agg_gate_b2.?..][0..4], &.{4});
            try p.floats("val_proj.weight", params[l.agg_val_w.?..][0 .. dh * dh], &.{ dh, dh });
            try p.floats("val_proj.bias", params[l.agg_val_b.?..][0..dh], &.{dh});
        }
        if (l.agg_p_logit) |o| try p.floats("p_logit", params[o..][0..dh], &.{dh});
        const proj_in = a.aggregation.pnaFeatMult() * dh;
        try p.floats("proj.weight", params[l.agg_proj_w.?..][0 .. dh * proj_in], &.{ dh, proj_in });
        try p.floats("proj.bias", params[l.agg_proj_b.?..][0..dh], &.{dh});
        try p.endDict();
    }

    try p.key("output_columns");
    try p.op("](");
    for (m.output_columns) |c| try p.string(c);
    try p.op("e");
    try p.endDict();
    try p.op(".");

    // The archive.
    var names: std.ArrayList([]const u8) = .empty;
    defer {
        for (names.items[1..]) |n| gpa.free(n);
        names.deinit(gpa);
    }
    var datas: std.ArrayList([]const u8) = .empty;
    defer datas.deinit(gpa);
    try names.append(gpa, "archive/data.pkl");
    try datas.append(gpa, p.out.items);
    for (p.storages.items) |s| {
        try names.append(gpa, try std.fmt.allocPrint(gpa, "archive/data/{d}", .{s.key}));
        try datas.append(gpa, s.bytes);
    }
    try names.append(gpa, try gpa.dupe(u8, "archive/version"));
    try datas.append(gpa, "3\n");
    return zipStored(gpa, names.items, datas.items);
}

/// A zip archive of stored (uncompressed) entries.
pub fn zipStored(gpa: Allocator, names: []const []const u8, datas: []const []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var offsets: std.ArrayList(u32) = .empty;
    defer offsets.deinit(gpa);
    const local_sig = 0x04034b50;
    const central_sig = 0x02014b50;
    const eocd_sig = 0x06054b50;
    for (names, datas) |name, data| {
        if (out.items.len > std.math.maxInt(u32) or data.len > std.math.maxInt(u32)) return error.FileTooBig;
        try offsets.append(gpa, @intCast(out.items.len));
        var h: [30]u8 = @splat(0);
        std.mem.writeInt(u32, h[0..4], local_sig, .little);
        std.mem.writeInt(u16, h[4..6], 20, .little);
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
        std.mem.writeInt(u16, h[4..6], 20, .little);
        std.mem.writeInt(u16, h[6..8], 20, .little);
        std.mem.writeInt(u32, h[16..20], std.hash.Crc32.hash(data), .little);
        std.mem.writeInt(u32, h[20..24], @intCast(data.len), .little);
        std.mem.writeInt(u32, h[24..28], @intCast(data.len), .little);
        std.mem.writeInt(u16, h[28..30], @intCast(name.len), .little);
        std.mem.writeInt(u32, h[42..46], off, .little);
        try out.appendSlice(gpa, &h);
        try out.appendSlice(gpa, name);
    }
    if (out.items.len > std.math.maxInt(u32) or names.len > std.math.maxInt(u16)) return error.FileTooBig;
    var t: [22]u8 = @splat(0);
    std.mem.writeInt(u32, t[0..4], eocd_sig, .little);
    std.mem.writeInt(u16, t[8..10], @intCast(names.len), .little);
    std.mem.writeInt(u16, t[10..12], @intCast(names.len), .little);
    std.mem.writeInt(u32, t[12..16], @intCast(out.items.len - cd_start), .little);
    std.mem.writeInt(u32, t[16..20], @intCast(cd_start), .little);
    try out.appendSlice(gpa, &t);
    return out.toOwnedSlice(gpa);
}
