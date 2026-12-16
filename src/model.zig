//! chemprop's `MPNN` for single molecules: message passing
//! (`BondMessagePassing`, `AtomMessagePassing`), aggregation, optional
//! batch normalization and a predictor head (`chemprop/nn`,
//! `chemprop/models/model.py`), evaluated in f32 as chemprop does in eval
//! mode.
//!
//! `load` builds a model from a chemprop v2 `.pt` or `.ckpt` file. It
//! checks every hyperparameter it reads and every tensor shape, and
//! refuses anything it does not implement with an error that names it
//! (`Diagnostic`): a model it cannot evaluate exactly must never give a
//! prediction.

const std = @import("std");
const Allocator = std.mem.Allocator;
const tensor = @import("tensor.zig");
const Matrix = tensor.Matrix;
const Buffer = tensor.Buffer;
const Linear = tensor.Linear;
const LayerNorm = tensor.LayerNorm;
const RmsNorm = tensor.RmsNorm;
const Activation = tensor.Activation;
const arch_ops = @import("arch_ops.zig");
const net = @import("net.zig");
const gemm_mod = @import("gemm.zig");
const featurize = @import("featurize.zig");
const AtomMode = featurize.AtomMode;
const BatchGraph = featurize.BatchGraph;
const torchfile = @import("torchfile.zig");
const TorchFile = torchfile.TorchFile;
const pickle = @import("pickle.zig");
const Value = pickle.Value;

pub const MpType = net.MpType;
pub const MessagePassing = enum { bond, atom };

pub const PnaNorms = struct {
    ln_mean: LayerNorm,
    ln_max: LayerNorm,
    ln_std: LayerNorm,
    ln_sum: ?LayerNorm = null,
};

pub const PnaReadout = struct {
    norms: ?PnaNorms = null,
    proj: Linear,
};

pub const GatedAttnReadout = struct {
    gate_w1: Linear,
    gate_w2: Linear,
    val_proj: Linear,
    proj: Linear,
};

pub const GemReadout = struct {
    p_logit: []f32,
    proj: Linear,
};

pub const VnBlock = struct {
    norm: RmsNorm,
    mlp1: Linear,
    mlp2: Linear,
    to_edge: Linear,
};

pub const ModernHop = struct {
    norm: RmsNorm,
    W_h: Linear,
    W_0: Linear,
    vn: ?VnBlock = null,
};

pub const Aggregation = union(enum) {
    mean,
    sum,
    /// `NormAggregation`: the sum divided by `norm`.
    norm: f32,
    /// `AttentiveAggregation`: a softmax over the atoms of each molecule of
    /// `exp(W h)`.
    attentive: Linear,
    mean_sum: Linear,
    pna_sum: Linear,
    pna_log: PnaReadout,
    pna_dual: PnaReadout,
    pna_dual_smooth: PnaReadout,
    pna_dual_balanced: PnaReadout,
    gated_attn_sum: GatedAttnReadout,
    gem_sum: GemReadout,
};

pub const Predictor = enum {
    regression,
    mve,
    evidential,
    quantile,
    classification,
    classification_dirichlet,
    multiclass,
    multiclass_dirichlet,
    spectral,

    /// chemprop's class name.
    pub fn className(self: Predictor) []const u8 {
        return switch (self) {
            .regression => "RegressionFFN",
            .mve => "MveFFN",
            .evidential => "EvidentialFFN",
            .quantile => "QuantileFFN",
            .classification => "BinaryClassificationFFN",
            .classification_dirichlet => "BinaryDirichletFFN",
            .multiclass => "MulticlassClassificationFFN",
            .multiclass_dirichlet => "MulticlassDirichletFFN",
            .spectral => "SpectralFFN",
        };
    }

    /// Outputs of the last FFN layer per task (`n_targets`, or the number
    /// of classes).
    fn ffnPerTask(self: Predictor, n_classes: usize) usize {
        return switch (self) {
            .regression, .classification, .spectral => 1,
            .mve, .quantile, .classification_dirichlet => 2,
            .evidential => 4,
            .multiclass, .multiclass_dirichlet => n_classes,
        };
    }

    /// Values of the prediction per task: chemprop's output is
    /// `n x tasks` or `n x tasks x this`.
    pub fn valuesPerTask(self: Predictor, n_classes: usize) usize {
        return self.ffnPerTask(n_classes);
    }

    /// Whether the regression output transform (`UnscaleTransform`) is
    /// applied by `forward`.
    fn unscales(self: Predictor) bool {
        return switch (self) {
            .regression, .mve, .evidential, .quantile => true,
            else => false,
        };
    }
};

pub const SpectralActivation = enum { softplus, exp };

/// Scale (`(x - mean) / scale`) of the vertex and edge features before
/// message passing (`GraphTransform`).
pub const FeatureScale = struct { mean: []f32, scale: []f32 };

pub const BatchNorm = struct {
    /// `invstd * weight` and `bias - mean * alpha`, as torch's inference
    /// kernel computes them.
    alpha: []f32,
    beta: []f32,
};

pub const Model = struct {
    atom_mode: AtomMode,
    message_passing: MessagePassing,
    mp_type: MpType = .dmpnn,
    is_encoder_only: bool = false,
    d_v: usize,
    d_e: usize,
    d_h: usize,
    depth: usize,
    undirected: bool,
    tau: Activation,
    W_i: Linear,
    W_h: Linear,
    W_o: Linear,
    hop_logits: ?[]f32 = null,
    vn_init: ?[]f32 = null,
    vn_shared: ?VnBlock = null,
    modern_hops: []ModernHop = &.{},
    out_norm: ?RmsNorm = null,
    V_scale: ?FeatureScale = null,
    E_scale: ?FeatureScale = null,
    agg: Aggregation,
    bn: ?BatchNorm = null,
    /// The FFN's linear layers; an activation comes before every one but
    /// the first.
    ffn: []Linear,
    ffn_act: Activation,
    predictor: Predictor,
    n_tasks: usize,
    n_classes: usize = 0,
    spectral_activation: SpectralActivation = .softplus,
    /// `UnscaleTransform` of the regression heads.
    out_mean: ?[]f32 = null,
    out_scale: ?[]f32 = null,
    /// `output_columns` saved with the model, if any.
    output_columns: ?[]const []const u8 = null,
    /// Everything above that points to memory lives here.
    arena: std.heap.ArenaAllocator,

    pub fn deinit(self: *Model) void {
        self.arena.deinit();
        self.* = undefined;
    }

    /// Number of prediction values per molecule (`n_tasks *
    /// valuesPerTask`).
    pub fn outputSize(self: *const Model) usize {
        return self.n_tasks * self.predictor.valuesPerTask(self.n_classes);
    }

    /// Number of modules of the predictor's `ffn` sequence (the
    /// spectral activation counts as one), for `encode`'s index.
    pub fn ffnModules(self: *const Model) usize {
        return self.ffn.len + @intFromBool(self.predictor == .spectral);
    }

    /// The width of `encode(i)`'s output.
    pub fn encodingSize(self: *const Model, i: i64) usize {
        const stop = self.encodeStop(i);
        if (stop == 0) return self.d_h;
        const blocks = @min(stop, self.ffn.len);
        return self.ffn[blocks - 1].out_features;
    }

    /// Python's `ffn[:i]` stop index.
    pub fn encodeStop(self: *const Model, i: i64) usize {
        const len: i64 = @intCast(self.ffnModules());
        const s = if (i < 0) @max(len + i, 0) else @min(i, len);
        return @intCast(s);
    }
};

/// What `load` found wrong, for the message.
pub const Diagnostic = struct {
    buf: [512]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Diagnostic) []const u8 {
        return self.buf[0..self.len];
    }

    fn set(self: *Diagnostic, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch blk: {
            break :blk self.buf[0..];
        };
        self.len = s.len;
    }
};

pub const LoadError = error{
    /// The file is a chemprop model zprop does not implement (the
    /// diagnostic names the feature).
    UnsupportedModel,
    /// The file is not a valid chemprop v2 model (missing or inconsistent
    /// hyperparameters or tensors).
    InvalidModel,
} || torchfile.Error || Allocator.Error;

pub const LoadOptions = struct {
    /// The atom featurizer; by default the one whose width matches the
    /// model's `d_v`.
    atom_mode: ?AtomMode = null,
};

/// Loads a chemprop v2 model file (`save_model`'s `.pt` or a Lightning
/// `.ckpt`) held in `bytes`.
pub fn load(gpa: Allocator, bytes: []const u8, options: LoadOptions, diag: *Diagnostic) LoadError!Model {
    var file = TorchFile.open(gpa, bytes) catch |err| {
        switch (err) {
            error.NotATorchZipFile => diag.set("not a zip-format torch file (chemprop v1 and torch < 1.6 files are not supported)", .{}),
            error.UnsupportedCompression => diag.set("the archive has compressed entries, which torch never writes", .{}),
            else => diag.set("cannot read the file: {t}", .{err}),
        }
        return err;
    };
    defer file.deinit(gpa);
    var loader: Loader = .{ .gpa = gpa, .file = &file, .diag = diag, .arena = .init(gpa) };
    errdefer loader.arena.deinit();
    defer loader.used.deinit(gpa);
    defer loader.agg_used.deinit(gpa);
    return loader.build(options);
}

const Loader = struct {
    gpa: Allocator,
    file: *TorchFile,
    diag: *Diagnostic,
    arena: std.heap.ArenaAllocator,
    state: Value = .none,
    used: std.StringHashMapUnmanaged(void) = .empty,
    agg_state: Value = .none,
    agg_used: std.StringHashMapUnmanaged(void) = .empty,

    fn unsupported(self: *Loader, comptime fmt: []const u8, args: anytype) LoadError {
        self.diag.set("unsupported model: " ++ fmt, args);
        return error.UnsupportedModel;
    }

    fn invalid(self: *Loader, comptime fmt: []const u8, args: anytype) LoadError {
        self.diag.set("invalid model file: " ++ fmt, args);
        return error.InvalidModel;
    }

    // --- hyperparameters --------------------------------------------------

    fn dict(self: *Loader, parent: Value, comptime where: []const u8, key: []const u8) LoadError!Value {
        const v = parent.get(key) orelse return self.invalid("no '{s}' in {s}", .{ key, where });
        if (v.dictItems() == null) return self.invalid("'{s}' in {s} is not a dict", .{ key, where });
        return v;
    }

    fn int(self: *Loader, parent: Value, comptime where: []const u8, key: []const u8, default: ?i64) LoadError!i64 {
        const v = parent.get(key) orelse return default orelse self.invalid("no '{s}' in {s}", .{ key, where });
        return switch (v) {
            .int => |i| i,
            .bool => |b| @intFromBool(b),
            .none => default orelse self.invalid("'{s}' in {s} is None", .{ key, where }),
            else => self.invalid("'{s}' in {s} is not an integer", .{ key, where }),
        };
    }

    fn size(self: *Loader, parent: Value, comptime where: []const u8, key: []const u8, default: ?i64, max: i64) LoadError!usize {
        const i = try self.int(parent, where, key, default);
        if (i < 0 or i > max) return self.unsupported("{s}.{s} = {d} (outside 0..{d})", .{ where, key, i, max });
        return @intCast(i);
    }

    fn boolean(self: *Loader, parent: Value, comptime where: []const u8, key: []const u8, default: ?bool) LoadError!bool {
        const v = parent.get(key) orelse return default orelse self.invalid("no '{s}' in {s}", .{ key, where });
        return switch (v) {
            .bool => |b| b,
            .int => |i| i != 0,
            .none => default orelse self.invalid("'{s}' in {s} is None", .{ key, where }),
            else => self.invalid("'{s}' in {s} is not a bool", .{ key, where }),
        };
    }

    fn float(self: *Loader, parent: Value, comptime where: []const u8, key: []const u8, default: ?f64) LoadError!f64 {
        const v = parent.get(key) orelse return default orelse self.invalid("no '{s}' in {s}", .{ key, where });
        return switch (v) {
            .float => |f| f,
            .int => |i| @floatFromInt(i),
            .none => default orelse self.invalid("'{s}' in {s} is None", .{ key, where }),
            else => self.invalid("'{s}' in {s} is not a number", .{ key, where }),
        };
    }

    /// The class an hparams dict names under `cls`.
    fn class(self: *Loader, hp: Value, comptime where: []const u8) LoadError!pickle.Global {
        const v = hp.get("cls") orelse return self.invalid("no 'cls' in {s}", .{where});
        return switch (v) {
            .global => |g| g.*,
            else => self.invalid("'cls' in {s} is not a class", .{where}),
        };
    }

    /// True for None, a missing key, or an `nn.Identity` object.
    fn isIdentity(v: ?Value) bool {
        const x = v orelse return true;
        return switch (x) {
            .none => true,
            .object => |o| if (o.class()) |g| g.is("torch.nn.modules.linear", "Identity") else false,
            else => false,
        };
    }

    fn objectClassName(v: Value) []const u8 {
        return switch (v) {
            .object => |o| if (o.class()) |g| g.name else "?",
            .global => |g| g.name,
            .string => |s| s,
            else => @tagName(v),
        };
    }

    /// A child module of a pickled `nn.Module` (`_modules[name]`).
    fn child(module: Value, name: []const u8) ?Value {
        const o = switch (module) {
            .object => |o| o,
            else => return null,
        };
        const state = o.state orelse return null;
        const modules = state.get("_modules") orelse return null;
        return modules.get(name);
    }

    // --- tensors ------------------------------------------------------------

    fn has(self: *Loader, key: []const u8) bool {
        return self.state.get(key) != null;
    }

    fn markUsed(self: *Loader, key: []const u8) LoadError!void {
        if (self.used.contains(key)) return;
        try self.used.put(self.gpa, try self.arena.allocator().dupe(u8, key), {});
    }

    fn tensorFrom(self: *Loader, dict_v: Value, used_map: *std.StringHashMapUnmanaged(void), key: []const u8, shape: []const u64) LoadError![]f32 {
        const v = dict_v.get(key) orelse return self.invalid("no tensor '{s}' in the state dict", .{key});
        if (!used_map.contains(key)) {
            try used_map.put(self.gpa, try self.arena.allocator().dupe(u8, key), {});
        }
        return self.file.floats(self.arena.allocator(), v, shape) catch |err| switch (err) {
            error.TensorShapeMismatch => {
                const t = self.file.tensor(v) catch return err;
                return self.invalid("tensor '{s}' has shape {any}, expected {any}", .{ key, t.shape, shape });
            },
            error.UnsupportedDtype => return self.unsupported("tensor '{s}' is not a floating-point tensor of a known type", .{key}),
            else => return err,
        };
    }

    /// A tensor of the state dict with the given shape, as f32.
    fn tensorOf(self: *Loader, key: []const u8, shape: []const u64) LoadError![]f32 {
        return self.tensorFrom(self.state, &self.used, key, shape);
    }

    fn linear(self: *Loader, prefix: []const u8, in: usize, out: usize, with_bias: bool) LoadError!Linear {
        return self.linearFrom(self.state, &self.used, prefix, in, out, with_bias);
    }

    fn linearFrom(self: *Loader, dict_v: Value, used_map: *std.StringHashMapUnmanaged(void), prefix: []const u8, in: usize, out: usize, with_bias: bool) LoadError!Linear {
        var buf: [128]u8 = undefined;
        const wkey = std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}) catch unreachable;
        const w = try self.tensorFrom(dict_v, used_map, wkey, &.{ out, in });
        var b: ?[]f32 = null;
        const bkey = try std.fmt.allocPrint(self.arena.allocator(), "{s}.bias", .{prefix});
        if (with_bias) {
            b = try self.tensorFrom(dict_v, used_map, bkey, &.{out});
        } else if (dict_v.get(bkey) != null) {
            return self.invalid("'{s}' present for a layer without bias", .{bkey});
        }
        return Linear.init(self.arena.allocator(), in, out, w, b);
    }

    fn layerNormFrom(self: *Loader, dict_v: Value, used_map: *std.StringHashMapUnmanaged(void), prefix: []const u8, dim: usize) LoadError!LayerNorm {
        const a = self.arena.allocator();
        const wk = try std.fmt.allocPrint(a, "{s}.weight", .{prefix});
        const bk = try std.fmt.allocPrint(a, "{s}.bias", .{prefix});
        return .{ .dim = dim, .weight = try self.tensorFrom(dict_v, used_map, wk, &.{dim}), .bias = try self.tensorFrom(dict_v, used_map, bk, &.{dim}) };
    }

    fn rmsNormFrom(self: *Loader, dict_v: Value, used_map: *std.StringHashMapUnmanaged(void), prefix: []const u8, dim: usize) LoadError!RmsNorm {
        const a = self.arena.allocator();
        const wk = try std.fmt.allocPrint(a, "{s}.weight", .{prefix});
        return .{ .dim = dim, .weight = try self.tensorFrom(dict_v, used_map, wk, &.{dim}) };
    }

    fn tensorVecOrRow(self: *Loader, key: []const u8, len: usize) LoadError![]f32 {
        const v = self.state.get(key) orelse return self.invalid("no tensor '{s}' in the state dict", .{key});
        const ref = try self.file.tensor(v);
        if (ref.shape.len == 2 and ref.shape[0] == 1 and ref.shape[1] == len) {
            return self.tensorOf(key, &.{ 1, len });
        }
        return self.tensorOf(key, &.{len});
    }

    fn activation(self: *Loader, v: ?Value, comptime where: []const u8, prelu_key: ?[]const u8, width: usize) LoadError!Activation {
        const x = v orelse return .relu;
        var name: []const u8 = "";
        var module: ?*pickle.Object = null;
        switch (x) {
            .string => |s| name = s,
            .object => |o| {
                const g = o.class() orelse return self.unsupported("{s} activation of unknown kind", .{where});
                if (g.is("chemprop.nn.utils", "Activation")) {
                    const args = o.args.tuple;
                    if (args.len != 1 or args[0] != .string) return self.invalid("{s} activation enum", .{where});
                    name = args[0].string;
                } else if (std.mem.eql(u8, g.module, "torch.nn.modules.activation")) {
                    name = g.name;
                    module = o;
                } else return self.unsupported("{s} activation {s}.{s}", .{ where, g.module, g.name });
            },
            else => return self.invalid("{s} activation is not a name or a module", .{where}),
        }
        var lower: [32]u8 = undefined;
        if (name.len > lower.len) return self.unsupported("{s} activation '{s}'", .{ where, name });
        const n = std.ascii.lowerString(&lower, name);
        if (std.mem.eql(u8, n, "relu")) return .relu;
        if (std.mem.eql(u8, n, "tanh")) return .tanh;
        if (std.mem.eql(u8, n, "selu")) return .selu;
        if (std.mem.eql(u8, n, "silu")) return .silu;
        if (std.mem.eql(u8, n, "gelu")) return .gelu;
        if (std.mem.eql(u8, n, "leakyrelu")) {
            const slope: f64 = if (module) |o| try self.moduleFloat(o, where, "negative_slope") else 0.1;
            return .{ .leaky_relu = @floatCast(slope) };
        }
        if (std.mem.eql(u8, n, "elu")) {
            const alpha: f64 = if (module) |o| try self.moduleFloat(o, where, "alpha") else 1.0;
            return .{ .elu = @floatCast(alpha) };
        }
        if (std.mem.eql(u8, n, "prelu")) {
            const key = prelu_key orelse return self.unsupported("{s} activation PReLU without its weight", .{where});
            const t = self.state.get(key) orelse return self.invalid("no tensor '{s}' for the PReLU of {s}", .{ key, where });
            const ref = try self.file.tensor(t);
            if (ref.shape.len != 1 or (ref.shape[0] != 1 and ref.shape[0] != width))
                return self.invalid("PReLU weight '{s}' has shape {any}", .{ key, ref.shape });
            return .{ .prelu = try self.tensorOf(key, ref.shape) };
        }
        return self.unsupported("{s} activation '{s}'", .{ where, name });
    }

    /// A float attribute of a pickled activation module: from its state
    /// (`torch.save` of the module), or the first argument of the call
    /// that built it (`LeakyReLU(0.01)`, as zprop writes it).
    fn moduleFloat(self: *Loader, o: *pickle.Object, comptime where: []const u8, key: []const u8) LoadError!f64 {
        if (o.state) |state| return self.float(state, where, key, null);
        if (!o.newobj) if (o.args.sequence()) |args| if (args.len == 1) return switch (args[0]) {
            .float => |f| f,
            .int => |i| @floatFromInt(i),
            else => self.invalid("{s} activation argument is not a number", .{where}),
        };
        return self.invalid("{s} activation module without state", .{where});
    }

    fn scaleTransform(self: *Loader, prefix: []const u8, width: usize) LoadError!FeatureScale {
        const mk = try std.fmt.allocPrint(self.arena.allocator(), "{s}.mean", .{prefix});
        const sk = try std.fmt.allocPrint(self.arena.allocator(), "{s}.scale", .{prefix});
        return .{ .mean = try self.tensorOf(mk, &.{ 1, width }), .scale = try self.tensorOf(sk, &.{ 1, width }) };
    }

    // --- the model ----------------------------------------------------------

    fn strOpt(self: *Loader, parent: Value, comptime where: []const u8, key: []const u8, default: ?[]const u8) LoadError![]const u8 {
        const v = parent.get(key) orelse return default orelse self.invalid("no '{s}' in {s}", .{ key, where });
        return switch (v) {
            .string => |s| s,
            .none => default orelse self.invalid("'{s}' in {s} is None", .{ key, where }),
            else => self.invalid("'{s}' in {s} is not a string", .{ key, where }),
        };
    }

    fn loadVnBlock(self: *Loader, prefix: []const u8, d_h: usize) LoadError!VnBlock {
        const a = self.arena.allocator();
        return .{
            .norm = try self.rmsNormFrom(self.state, &self.used, try std.fmt.allocPrint(a, "{s}norm", .{prefix}), d_h),
            .mlp1 = try self.linear(try std.fmt.allocPrint(a, "{s}mlp.0", .{prefix}), d_h, d_h, true),
            .mlp2 = try self.linear(try std.fmt.allocPrint(a, "{s}mlp.2", .{prefix}), d_h, d_h, true),
            .to_edge = try self.linear(try std.fmt.allocPrint(a, "{s}to_edge", .{prefix}), d_h, d_h, false),
        };
    }

    fn loadLearnedAgg(self: *Loader, agg_v: Value, agg_name: []const u8, d_h: usize) LoadError!Aggregation {
        const a = self.arena.allocator();
        _ = a;
        if (std.mem.eql(u8, agg_name, "mean_sum")) {
            return .{ .mean_sum = try self.linearFrom(agg_v, &self.agg_used, "proj", 2 * d_h, d_h, true) };
        }
        if (std.mem.eql(u8, agg_name, "pna_sum")) {
            return .{ .pna_sum = try self.linearFrom(agg_v, &self.agg_used, "proj", 4 * d_h, d_h, true) };
        }
        if (std.mem.eql(u8, agg_name, "pna_log")) {
            return .{ .pna_log = .{
                .norms = .{
                    .ln_mean = try self.layerNormFrom(agg_v, &self.agg_used, "ln_mean", d_h),
                    .ln_max = try self.layerNormFrom(agg_v, &self.agg_used, "ln_max", d_h),
                    .ln_std = try self.layerNormFrom(agg_v, &self.agg_used, "ln_std", d_h),
                },
                .proj = try self.linearFrom(agg_v, &self.agg_used, "proj", 4 * d_h, d_h, true),
            } };
        }
        if (std.mem.eql(u8, agg_name, "pna_dual")) {
            return .{ .pna_dual = .{
                .norms = .{
                    .ln_mean = try self.layerNormFrom(agg_v, &self.agg_used, "ln_mean", d_h),
                    .ln_max = try self.layerNormFrom(agg_v, &self.agg_used, "ln_max", d_h),
                    .ln_std = try self.layerNormFrom(agg_v, &self.agg_used, "ln_std", d_h),
                },
                .proj = try self.linearFrom(agg_v, &self.agg_used, "proj", 5 * d_h, d_h, true),
            } };
        }
        if (std.mem.eql(u8, agg_name, "pna_dual_smooth")) {
            return .{ .pna_dual_smooth = .{
                .norms = .{
                    .ln_mean = try self.layerNormFrom(agg_v, &self.agg_used, "ln_mean", d_h),
                    .ln_max = try self.layerNormFrom(agg_v, &self.agg_used, "ln_max", d_h),
                    .ln_std = try self.layerNormFrom(agg_v, &self.agg_used, "ln_std", d_h),
                },
                .proj = try self.linearFrom(agg_v, &self.agg_used, "proj", 5 * d_h, d_h, true),
            } };
        }
        if (std.mem.eql(u8, agg_name, "pna_dual_balanced")) {
            return .{ .pna_dual_balanced = .{
                .norms = .{
                    .ln_mean = try self.layerNormFrom(agg_v, &self.agg_used, "ln_mean", d_h),
                    .ln_max = try self.layerNormFrom(agg_v, &self.agg_used, "ln_max", d_h),
                    .ln_std = try self.layerNormFrom(agg_v, &self.agg_used, "ln_std", d_h),
                    .ln_sum = try self.layerNormFrom(agg_v, &self.agg_used, "ln_sum", d_h),
                },
                .proj = try self.linearFrom(agg_v, &self.agg_used, "proj", 5 * d_h, d_h, true),
            } };
        }
        if (std.mem.eql(u8, agg_name, "gated_attn_sum")) {
            if (d_h < 4 or d_h % 4 != 0) return self.invalid("gated_attn_sum requires d_h divisible by 4, got {d}", .{d_h});
            const d_mid = d_h / 2;
            return .{ .gated_attn_sum = .{
                .gate_w1 = try self.linearFrom(agg_v, &self.agg_used, "attn_gate.0", d_h, d_mid, true),
                .gate_w2 = try self.linearFrom(agg_v, &self.agg_used, "attn_gate.2", d_mid, 4, true),
                .val_proj = try self.linearFrom(agg_v, &self.agg_used, "val_proj", d_h, d_h, true),
                .proj = try self.linearFrom(agg_v, &self.agg_used, "proj", 2 * d_h, d_h, true),
            } };
        }
        if (std.mem.eql(u8, agg_name, "gem_sum")) {
            return .{ .gem_sum = .{
                .p_logit = try self.tensorFrom(agg_v, &self.agg_used, "p_logit", &.{d_h}),
                .proj = try self.linearFrom(agg_v, &self.agg_used, "proj", 2 * d_h, d_h, true),
            } };
        }
        return self.unsupported("aggregation '{s}'", .{agg_name});
    }

    fn build(self: *Loader, options: LoadOptions) LoadError!Model {
        const root = self.file.root;
        if (root.dictItems() == null) return self.invalid("the pickle is not a dict", .{});
        if (root.get("args") != null and root.get("hyper_parameters") == null and root.get("arch_spec") == null)
            return self.unsupported("chemprop v1 checkpoint (convert it with 'chemprop convert')", .{});
        self.state = try self.dict(root, "the file", "state_dict");

        const a = self.arena.allocator();
        const limit = 1 << 20;
        const arch_spec_opt = root.get("arch_spec");
        const hp_opt = root.get("hyper_parameters");
        const is_legacy_chemeleon = if (arch_spec_opt == null and hp_opt != null)
            (hp_opt.?.get("message_passing") == null and hp_opt.?.get("predictor") == null)
        else
            false;

        var d_v: usize = undefined;
        var d_e: usize = undefined;
        var d_h: usize = undefined;
        var depth: usize = undefined;
        var bias: bool = false;
        var undirected: bool = false;
        var kind: MessagePassing = .bond;
        var mp_type: MpType = .dmpnn;
        var mp_pfx: []const u8 = "message_passing.";
        var is_encoder_only: bool = false;
        var mp_dict: Value = .none;
        var act_val: ?Value = null;
        var agg_name_opt: ?[]const u8 = null;

        if (arch_spec_opt) |spec| {
            if (spec.dictItems() == null) return self.invalid("'arch_spec' is not a dict", .{});
            d_v = try self.size(spec, "arch_spec", "d_v", 72, limit);
            d_e = try self.size(spec, "arch_spec", "d_e", 14, limit);
            d_h = try self.size(spec, "arch_spec", "d_h", null, limit);
            depth = try self.size(spec, "arch_spec", "depth", null, 1000);
            const mp_str = try self.strOpt(spec, "arch_spec", "mp_type", "dmpnn");
            if (std.mem.eql(u8, mp_str, "dmpnn")) {
                mp_type = .dmpnn;
            } else if (std.mem.eql(u8, mp_str, "jk_dmpnn")) {
                mp_type = .jk_dmpnn;
            } else if (std.mem.eql(u8, mp_str, "vn_dmpnn")) {
                mp_type = .vn_dmpnn;
            } else if (std.mem.eql(u8, mp_str, "modern_dmpnn")) {
                mp_type = .modern_dmpnn;
            } else if (std.mem.eql(u8, mp_str, "modern_novn")) {
                mp_type = .modern_novn;
            } else return self.unsupported("arch_spec.mp_type = '{s}'", .{mp_str});
            agg_name_opt = try self.strOpt(spec, "arch_spec", "agg_type", "mean");
            bias = try self.boolean(spec, "arch_spec", "bias", mp_type == .modern_dmpnn or mp_type == .modern_novn);
            undirected = try self.boolean(spec, "arch_spec", "undirected", false);
            act_val = spec.get("activation");

            const has_full_hp = if (hp_opt) |hp| (hp.get("predictor") != null) else false;
            if (has_full_hp) {
                const hp = hp_opt.?;
                if (hp.get("message_passing")) |m| {
                    if (m.dictItems() != null) {
                        mp_dict = m;
                        bias = try self.boolean(m, "message_passing", "bias", bias);
                        undirected = try self.boolean(m, "message_passing", "undirected", undirected);
                        if (m.get("activation")) |av| act_val = av;
                    }
                }
                mp_pfx = "message_passing.";
                is_encoder_only = false;
            } else {
                mp_pfx = "";
                is_encoder_only = true;
            }
        } else if (is_legacy_chemeleon) {
            const mp = hp_opt.?;
            if (mp.dictItems() == null) return self.invalid("'hyper_parameters' is not a dict", .{});
            mp_dict = mp;
            d_v = try self.size(mp, "hyper_parameters", "d_v", null, limit);
            d_e = try self.size(mp, "hyper_parameters", "d_e", null, limit);
            d_h = try self.size(mp, "hyper_parameters", "d_h", null, limit);
            depth = try self.size(mp, "hyper_parameters", "depth", null, 1000);
            bias = try self.boolean(mp, "hyper_parameters", "bias", false);
            undirected = try self.boolean(mp, "hyper_parameters", "undirected", false);
            const d_vd = try self.size(mp, "hyper_parameters", "d_vd", 0, limit);
            if (d_vd != 0) return self.unsupported("extra atom descriptors (d_vd = {d})", .{d_vd});
            if (!isIdentity(mp.get("V_d_transform"))) return self.unsupported("atom descriptor scaling (V_d_transform)", .{});
            act_val = mp.get("activation");
            mp_pfx = "";
            is_encoder_only = true;
            agg_name_opt = "mean";
        } else {
            const hp = try self.dict(root, "the file", "hyper_parameters");
            const mp = hp.get("message_passing") orelse return self.invalid("no 'message_passing' hyperparameters", .{});
            if (mp.dictItems() == null) return self.invalid("'message_passing' hyperparameters are not a dict", .{});
            mp_dict = mp;
            const mp_cls = try self.class(mp, "message_passing");
            kind = if (mp_cls.is("chemprop.nn.message_passing.base", "BondMessagePassing"))
                .bond
            else if (mp_cls.is("chemprop.nn.message_passing.base", "AtomMessagePassing"))
                .atom
            else
                return self.unsupported("message passing class {s}.{s} (multicomponent and mol-atom-bond models are not supported)", .{ mp_cls.module, mp_cls.name });
            if (hp.get("predictor") == null) return self.unsupported("model without a 'predictor' (mol-atom-bond models are not supported)", .{});
            d_v = try self.size(mp, "message_passing", "d_v", null, limit);
            d_e = try self.size(mp, "message_passing", "d_e", null, limit);
            d_h = try self.size(mp, "message_passing", "d_h", null, limit);
            depth = try self.size(mp, "message_passing", "depth", null, 1000);
            bias = try self.boolean(mp, "message_passing", "bias", false);
            undirected = try self.boolean(mp, "message_passing", "undirected", false);
            const d_vd = try self.size(mp, "message_passing", "d_vd", 0, limit);
            if (d_vd != 0) return self.unsupported("extra atom descriptors (message_passing.d_vd = {d})", .{d_vd});
            if (!isIdentity(mp.get("V_d_transform"))) return self.unsupported("atom descriptor scaling (V_d_transform)", .{});
            act_val = mp.get("activation");
        }

        if (depth == 0) return self.unsupported("message passing depth 0", .{});

        // The atom featurizer: its width must be d_v, and the bonds' d_e.
        const mode = options.atom_mode orelse AtomMode.fromAtomDim(d_v) orelse
            return self.unsupported("atom feature width d_v = {d} matches no atom featurizer (V2 72, V1 133, ORGANIC 44, RIGR 52); reaction (CGR) models and extra atom features are not supported", .{d_v});
        if (mode.atomDim() != d_v)
            return self.unsupported("the {t} atom featurizer has {d} features but the model expects d_v = {d}", .{ mode, mode.atomDim(), d_v });
        if (mode.bondDim() != d_e)
            return self.unsupported("bond feature width d_e = {d} (the {t} featurizer gives {d}); extra bond features are not supported", .{ d_e, mode, mode.bondDim() });

        var model: Model = .{
            .atom_mode = mode,
            .message_passing = kind,
            .mp_type = mp_type,
            .is_encoder_only = is_encoder_only,
            .d_v = d_v,
            .d_e = d_e,
            .d_h = d_h,
            .depth = depth,
            .undirected = undirected,
            .tau = .relu,
            .W_i = .{ .in_features = 0, .out_features = 0, .weight = &.{}, .bias = null },
            .W_h = .{ .in_features = 0, .out_features = 0, .weight = &.{}, .bias = null },
            .W_o = .{ .in_features = 0, .out_features = 0, .weight = &.{}, .bias = null },
            .agg = .mean,
            .ffn = &.{},
            .ffn_act = .relu,
            .predictor = .regression,
            .n_tasks = 1,
            .arena = undefined,
        };
        const tau_key = try std.fmt.allocPrint(a, "{s}tau.weight", .{mp_pfx});
        model.tau = try self.activation(act_val, "message_passing", tau_key, d_h);

        const wi_key = try std.fmt.allocPrint(a, "{s}W_i", .{mp_pfx});
        const wh_key = try std.fmt.allocPrint(a, "{s}W_h", .{mp_pfx});
        const wo_key = try std.fmt.allocPrint(a, "{s}W_o", .{mp_pfx});
        const wd_key = try std.fmt.allocPrint(a, "{s}W_d.weight", .{mp_pfx});
        if (self.has(wd_key)) return self.unsupported("extra atom descriptors ({s})", .{wd_key});

        switch (mp_type) {
            .dmpnn => {
                switch (kind) {
                    .bond => {
                        model.W_i = try self.linear(wi_key, d_v + d_e, d_h, bias);
                        model.W_h = try self.linear(wh_key, d_h, d_h, bias);
                    },
                    .atom => {
                        model.W_i = try self.linear(wi_key, d_v, d_h, bias);
                        model.W_h = try self.linear(wh_key, d_e + d_h, d_h, bias);
                    },
                }
                model.W_o = try self.linear(wo_key, d_v + d_h, d_h, true);
            },
            .jk_dmpnn => {
                model.W_i = try self.linear(wi_key, d_v + d_e, d_h, bias);
                model.W_h = try self.linear(wh_key, d_h, d_h, bias);
                model.hop_logits = try self.tensorOf(try std.fmt.allocPrint(a, "{s}hop_logits", .{mp_pfx}), &.{ depth, d_h });
                model.W_o = try self.linear(wo_key, d_v + 2 * d_h, d_h, true);
            },
            .vn_dmpnn => {
                model.W_i = try self.linear(wi_key, d_v + d_e, d_h, bias);
                model.W_h = try self.linear(wh_key, d_h, d_h, bias);
                model.vn_init = try self.tensorVecOrRow(try std.fmt.allocPrint(a, "{s}vn_init", .{mp_pfx}), d_h);
                model.vn_shared = try self.loadVnBlock(try std.fmt.allocPrint(a, "{s}vn_", .{mp_pfx}), d_h);
                model.W_o = try self.linear(wo_key, d_v + 2 * d_h, d_h, true);
            },
            .modern_dmpnn, .modern_novn => {
                const use_vn = mp_type == .modern_dmpnn;
                model.W_i = try self.linear(wi_key, d_v + d_e, d_h, true);
                const hops = depth - 1;
                const m_hops = try a.alloc(ModernHop, hops);
                if (use_vn) model.vn_init = try self.tensorVecOrRow(try std.fmt.allocPrint(a, "{s}vn_init", .{mp_pfx}), d_h);
                for (m_hops, 0..) |*mh, s| {
                    mh.* = .{
                        .norm = try self.rmsNormFrom(self.state, &self.used, try std.fmt.allocPrint(a, "{s}norms.{d}", .{ mp_pfx, s }), d_h),
                        .W_h = try self.linear(try std.fmt.allocPrint(a, "{s}W_hs.{d}", .{ mp_pfx, s }), d_h, d_h, true),
                        .W_0 = try self.linear(try std.fmt.allocPrint(a, "{s}W_0s.{d}", .{ mp_pfx, s }), d_h, d_h, false),
                        .vn = if (use_vn) .{
                            .norm = try self.rmsNormFrom(self.state, &self.used, try std.fmt.allocPrint(a, "{s}vn_norms.{d}", .{ mp_pfx, s }), d_h),
                            .mlp1 = try self.linear(try std.fmt.allocPrint(a, "{s}vn_mlps.{d}.0", .{ mp_pfx, s }), d_h, d_h, true),
                            .mlp2 = try self.linear(try std.fmt.allocPrint(a, "{s}vn_mlps.{d}.2", .{ mp_pfx, s }), d_h, d_h, true),
                            .to_edge = try self.linear(try std.fmt.allocPrint(a, "{s}vn_to_edges.{d}", .{ mp_pfx, s }), d_h, d_h, false),
                        } else null,
                    };
                }
                model.modern_hops = m_hops;
                model.hop_logits = try self.tensorOf(try std.fmt.allocPrint(a, "{s}hop_logits", .{mp_pfx}), &.{ depth, d_h });
                const wo_in = d_v + 2 * d_h + (if (use_vn) d_h else 0);
                model.out_norm = try self.rmsNormFrom(self.state, &self.used, try std.fmt.allocPrint(a, "{s}out_norm", .{mp_pfx}), wo_in);
                model.W_o = try self.linear(wo_key, wo_in, d_h, true);
            },
        }

        // Graph transform: identity, or a ScaleTransform of V and/or E.
        const gt = if (mp_dict != .none) mp_dict.get("graph_transform") else null;
        if (!isIdentity(gt)) {
            const g = gt.?;
            const g_cls = objectClassName(g);
            if (!std.mem.eql(u8, g_cls, "GraphTransform")) return self.unsupported("graph transform {s}", .{g_cls});
            inline for (.{ .{ "V_transform", "message_passing.graph_transform.V_transform", d_v, "V_scale" }, .{ "E_transform", "message_passing.graph_transform.E_transform", d_e, "E_scale" } }) |t| {
                const c = child(g, t[0]);
                const keyed = self.has(t[1] ++ ".mean");
                if (isIdentity(c) and c != null) {
                    if (keyed) return self.invalid("{s} is Identity but the state dict scales it", .{t[1]});
                } else if (c != null and std.mem.eql(u8, objectClassName(c.?), "ScaleTransform")) {
                    @field(model, t[3]) = try self.scaleTransform(t[1], t[2]);
                } else if (keyed) {
                    @field(model, t[3]) = try self.scaleTransform(t[1], t[2]);
                } else if (c != null) {
                    return self.unsupported("graph transform {s} = {s}", .{ t[0], objectClassName(c.?) });
                }
            }
        }

        // Aggregation.
        if (agg_name_opt) |agg_name| {
            if (std.mem.eql(u8, agg_name, "mean")) {
                model.agg = .mean;
            } else if (std.mem.eql(u8, agg_name, "sum")) {
                model.agg = .sum;
            } else if (std.mem.eql(u8, agg_name, "norm")) {
                var norm_v: f64 = 100.0;
                if (!is_encoder_only) {
                    if (hp_opt.?.get("agg")) |av| if (av.dictItems() != null) {
                        norm_v = try self.float(av, "agg", "norm", 100.0);
                    };
                }
                model.agg = .{ .norm = @floatCast(norm_v) };
            } else {
                const agg_v = try self.dict(root, "the file", "agg_state_dict");
                model.agg = try self.loadLearnedAgg(agg_v, agg_name, d_h);
                for (agg_v.dictItems().?) |item| {
                    const key = switch (item.key) {
                        .string => |s| s,
                        else => return self.invalid("an agg_state_dict key is not a string", .{}),
                    };
                    if (!self.agg_used.contains(key))
                        return self.unsupported("agg_state_dict entry '{s}' belongs to nothing zprop implements", .{key});
                }
            }
        } else {
            const hp = hp_opt.?;
            const agg = try self.dict(hp, "hyper_parameters", "agg");
            const agg_cls = try self.class(agg, "agg");
            if (try self.int(agg, "agg", "dim", 0) != 0) return self.unsupported("aggregation over dim != 0", .{});
            if (!std.mem.eql(u8, agg_cls.module, "chemprop.nn.agg")) return self.unsupported("aggregation {s}.{s}", .{ agg_cls.module, agg_cls.name });
            if (std.mem.eql(u8, agg_cls.name, "MeanAggregation")) {
                model.agg = .mean;
            } else if (std.mem.eql(u8, agg_cls.name, "SumAggregation")) {
                model.agg = .sum;
            } else if (std.mem.eql(u8, agg_cls.name, "NormAggregation")) {
                model.agg = .{ .norm = @floatCast(try self.float(agg, "agg", "norm", 100.0)) };
            } else if (std.mem.eql(u8, agg_cls.name, "AttentiveAggregation")) {
                const out = try self.size(agg, "agg", "output_size", null, limit);
                if (out != d_h) return self.invalid("attentive aggregation output_size {d} != d_h {d}", .{ out, d_h });
                model.agg = .{ .attentive = try self.linear("agg.W", d_h, 1, true) };
            } else return self.unsupported("aggregation {s}", .{agg_cls.name});
        }

        if (!is_encoder_only) {
            const hp = hp_opt.?;
            if (try self.boolean(hp, "hyper_parameters", "batch_norm", false)) {
                const w = try self.tensorOf("bn.weight", &.{d_h});
                const b = try self.tensorOf("bn.bias", &.{d_h});
                const mean = try self.tensorOf("bn.running_mean", &.{d_h});
                const variance = try self.tensorOf("bn.running_var", &.{d_h});
                if (self.has("bn.num_batches_tracked")) try self.markUsed("bn.num_batches_tracked");
                const eps: f32 = 1e-5;
                for (w, b, mean, variance) |*al, *bb, m, v| {
                    const invstd = 1 / @sqrt(v + eps);
                    al.* = invstd * al.*;
                    bb.* = bb.* - m * al.*;
                }
                model.bn = .{ .alpha = w, .beta = b };
            } else if (self.has("bn.weight")) return self.invalid("batch_norm is off but the state dict has bn.*", .{});

            if (!isIdentity(hp.get("X_d_transform")) or self.has("X_d_transform.mean"))
                return self.unsupported("extra molecule descriptors (X_d_transform)", .{});

            try self.buildPredictor(hp, &model, limit);
        } else {
            if (self.has("bn.weight")) return self.invalid("encoder-only checkpoint has bn.* weights", .{});
        }

        // Every tensor must have been used, except the training-only ones.
        for (self.state.dictItems().?) |item| {
            const key = switch (item.key) {
                .string => |s| s,
                else => return self.invalid("a state dict key is not a string", .{}),
            };
            if (self.used.contains(key)) continue;
            if (!is_encoder_only) {
                if (std.mem.startsWith(u8, key, "metrics.") or std.mem.startsWith(u8, key, "predictor.criterion.")) continue;
                if (std.mem.startsWith(u8, key, "predictor.output_transform.") and !model.predictor.unscales()) continue;
            }
            return self.unsupported("state dict entry '{s}' belongs to nothing zprop implements", .{key});
        }

        model.output_columns = try self.outputColumns(root);
        model.arena = self.arena;
        return model;
    }

    fn buildPredictor(self: *Loader, hp: Value, model: *Model, limit: i64) LoadError!void {
        const pr = try self.dict(hp, "hyper_parameters", "predictor");
        const cls = try self.class(pr, "predictor");
        if (!std.mem.eql(u8, cls.module, "chemprop.nn.predictors")) return self.unsupported("predictor {s}.{s}", .{ cls.module, cls.name });
        const kind: Predictor = for (std.enums.values(Predictor)) |p| {
            if (std.mem.eql(u8, cls.name, p.className())) break p;
        } else return self.unsupported("predictor {s}", .{cls.name});
        model.predictor = kind;
        const n_tasks = try self.size(pr, "predictor", "n_tasks", 1, limit);
        if (n_tasks == 0) return self.invalid("predictor.n_tasks = 0", .{});
        model.n_tasks = n_tasks;
        model.n_classes = 0;
        if (kind == .multiclass or kind == .multiclass_dirichlet) {
            model.n_classes = try self.size(pr, "predictor", "n_classes", null, limit);
            if (model.n_classes == 0) return self.invalid("predictor.n_classes = 0", .{});
        }
        model.spectral_activation = .softplus;
        if (kind == .spectral) {
            if (pr.get("spectral_activation")) |sa| switch (sa) {
                .none => {},
                .string => |s| {
                    if (std.mem.eql(u8, s, "exp")) {
                        model.spectral_activation = .exp;
                    } else if (!std.mem.eql(u8, s, "softplus")) return self.unsupported("spectral activation '{s}'", .{s});
                },
                else => return self.unsupported("spectral activation {s}", .{objectClassName(sa)}),
            };
        }
        const input_dim = try self.size(pr, "predictor", "input_dim", null, limit);
        if (input_dim != model.d_h) return self.unsupported("predictor.input_dim = {d} != d_h = {d} (extra molecule descriptors are not supported)", .{ input_dim, model.d_h });
        const n_layers = try self.size(pr, "predictor", "n_layers", 1, 1000);
        // hidden_dim: an int (repeated n_layers times) or a list.
        var hidden: std.ArrayList(usize) = .empty;
        const a = self.arena.allocator();
        const hd = pr.get("hidden_dim") orelse Value{ .int = 300 };
        switch (hd) {
            .int => |h| {
                if (h <= 0 or h > limit) return self.unsupported("predictor.hidden_dim = {d}", .{h});
                try hidden.appendNTimes(a, @intCast(h), n_layers);
            },
            .tuple, .list => for (hd.sequence().?) |x| {
                if (x != .int or x.int <= 0 or x.int > limit) return self.invalid("predictor.hidden_dim list entry", .{});
                try hidden.append(a, @intCast(x.int));
            },
            else => return self.invalid("predictor.hidden_dim is not an int or a list", .{}),
        }
        const out = std.math.mul(usize, n_tasks, kind.ffnPerTask(model.n_classes)) catch return self.invalid("output size overflows", .{});
        var dims: std.ArrayList(usize) = .empty;
        try dims.append(a, input_dim);
        try dims.appendSlice(a, hidden.items);
        try dims.append(a, out);
        const ffn = try a.alloc(Linear, dims.items.len - 1);
        for (ffn, 0..) |*l, k| {
            const prefix = try std.fmt.allocPrint(a, "predictor.ffn.{d}.{d}", .{ k, @as(usize, if (k == 0) 0 else 2) });
            l.* = try self.linear(prefix, dims.items[k], dims.items[k + 1], true);
        }
        model.ffn = ffn;
        // One activation module shared by every block after the first;
        // PReLU's weight appears once per block.
        model.ffn_act = .relu;
        if (ffn.len > 1) {
            model.ffn_act = try self.activation(pr.get("activation"), "predictor", "predictor.ffn.1.0.weight", 1);
            if (model.ffn_act == .prelu) {
                for (2..ffn.len) |k| {
                    const key = try std.fmt.allocPrint(a, "predictor.ffn.{d}.0.weight", .{k});
                    const w = try self.tensorOf(key, &.{model.ffn_act.prelu.len});
                    if (!std.mem.eql(f32, w, model.ffn_act.prelu)) return self.unsupported("FFN blocks with different PReLU weights", .{});
                }
            }
        } else if (pr.get("activation")) |act| {
            // Validate the name even if no block uses it.
            _ = act;
        }
        model.out_mean = null;
        model.out_scale = null;
        const ot = pr.get("output_transform");
        if (kind.unscales()) {
            if (self.has("predictor.output_transform.mean")) {
                model.out_mean = try self.tensorOf("predictor.output_transform.mean", &.{ 1, n_tasks });
                model.out_scale = try self.tensorOf("predictor.output_transform.scale", &.{ 1, n_tasks });
            } else if (!isIdentity(ot)) {
                return self.invalid("output transform {s} without its tensors", .{objectClassName(ot.?)});
            }
        }
    }

    fn outputColumns(self: *Loader, root: Value) LoadError!?[]const []const u8 {
        const v = root.get("output_columns") orelse return null;
        if (v == .none) return null;
        const items = v.sequence() orelse return null;
        const a = self.arena.allocator();
        const out = try a.alloc([]const u8, items.len);
        for (items, out) |x, *o| {
            if (x != .string) return null;
            o.* = try a.dupe(u8, x.string);
        }
        return out;
    }
};

// --- the forward pass --------------------------------------------------------

/// Buffers of one thread's forward passes, reused across batches.
pub const Workspace = struct {
    x: Buffer = .{},
    h0: Buffer = .{},
    h: Buffer = .{},
    tmp: Buffer = .{},
    m_atoms: Buffer = .{},
    m: Buffer = .{},
    vm: Buffer = .{},
    hv: Buffer = .{},
    z: Buffer = .{},
    f1: Buffer = .{},
    f2: Buffer = .{},
    hop_atoms: std.ArrayList(Buffer) = .empty,
    hop_w: Buffer = .{},
    m_jk: Buffer = .{},
    vn_g: Buffer = .{},
    vn_in: Buffer = .{},
    vn_normed: Buffer = .{},
    vn_mlp1: Buffer = .{},
    vn_mlp2: Buffer = .{},
    vn_bc: Buffer = .{},
    out_normed: Buffer = .{},
    agg_feat: Buffer = .{},
    agg_a: Buffer = .{},
    agg_b: Buffer = .{},
    agg_c: Buffer = .{},
    agg_d: Buffer = .{},
    agg_e: Buffer = .{},
    counts: std.ArrayList(f32) = .empty,
    gemm: ?gemm_mod.Workspace(f32) = null,

    pub fn deinit(self: *Workspace, gpa: Allocator) void {
        inline for (.{
            "x",          "h0",       "h",        "tmp",      "m_atoms",  "m",         "vm",       "hv",
            "z",          "f1",       "f2",       "hop_w",    "m_jk",     "vn_g",      "vn_in",    "vn_normed",
            "vn_mlp1",    "vn_mlp2",  "vn_bc",    "out_normed", "agg_feat", "agg_a",     "agg_b",    "agg_c",
            "agg_d",      "agg_e",
        }) |f| @field(self, f).deinit(gpa);
        for (self.hop_atoms.items) |*b| b.deinit(gpa);
        self.hop_atoms.deinit(gpa);
        self.counts.deinit(gpa);
        if (self.gemm) |*g| g.deinit();
    }

    fn hopAt(self: *Workspace, gpa: Allocator, t: usize, rows: usize, cols: usize) Allocator.Error!Matrix {
        while (self.hop_atoms.items.len <= t) try self.hop_atoms.append(gpa, .{});
        return self.hop_atoms.items[t].matrix(gpa, rows, cols);
    }

    fn products(self: *Workspace, gpa: Allocator) Allocator.Error!*gemm_mod.Workspace(f32) {
        if (self.gemm == null) self.gemm = try gemm_mod.Workspace(f32).init(gpa, 1);
        return &self.gemm.?;
    }
};

/// Applies a `ScaleTransform` in place: `(x - mean) / scale` per column.
fn scaleColumns(data: []f32, cols: usize, s: FeatureScale) void {
    var i: usize = 0;
    while (i < data.len) : (i += cols) {
        for (data[i..][0..cols], s.mean, s.scale) |*x, m, sc| x.* = (x.* - m) / sc;
    }
}

/// Sums the rows of `h` into `out` by `index` (`scatter_reduce_(..., "sum",
/// include_self=False)` on zeros), in row order.
fn scatterSum(out: Matrix, h: Matrix, index: []const u32) void {
    @memset(out.data, 0);
    for (index, 0..) |t, e| {
        const o = out.row(t);
        for (o, h.constRow(e)) |*a, b| a.* += b;
    }
}

fn atomMeansByMol(out: Matrix, mv: Matrix, batch: []const u32, counts: []const f32) void {
    scatterSum(out, mv, batch);
    for (0..out.rows) |m| {
        const c = counts[m];
        if (c > 0) for (out.row(m)) |*o| {
            o.* /= c;
        };
    }
}

fn stepVn(
    vn: VnBlock,
    tau: Activation,
    gws: *gemm_mod.Workspace(f32),
    g: Matrix,
    mv: Matrix,
    ws: *Workspace,
    gpa: Allocator,
    batch: []const u32,
    counts: []const f32,
) Allocator.Error!Matrix {
    const n_mols = g.rows;
    const d_h = g.cols;
    const vin = try ws.vn_in.matrix(gpa, n_mols, d_h);
    atomMeansByMol(vin, mv, batch, counts);
    for (vin.data, g.data) |*o, gv| o.* += gv;
    const vnorm = try ws.vn_normed.matrix(gpa, n_mols, d_h);
    vn.norm.apply(vnorm, vin);
    const m1 = try ws.vn_mlp1.matrix(gpa, n_mols, d_h);
    try vn.mlp1.forward(gws, m1, vnorm);
    tau.apply(m1);
    const m2 = try ws.vn_mlp2.matrix(gpa, n_mols, d_h);
    try vn.mlp2.forward(gws, m2, m1);
    for (g.data, m2.data) |*o, dv| o.* += dv;
    const bc = try ws.vn_bc.matrix(gpa, n_mols, d_h);
    try vn.to_edge.forward(gws, bc, g);
    return bc;
}

/// The learned representation of every molecule of `g` after aggregation
/// and batch normalization (`MPNN.fingerprint`): a `n_mols x d_h` view
/// into the workspace.
pub fn fingerprint(model: *const Model, gpa: Allocator, ws: *Workspace, g: *BatchGraph) Allocator.Error!Matrix {
    const n_atoms = g.numAtoms();
    const n_edges = g.numEdges();
    const n = g.n_mols;
    const d_v = model.d_v;
    const d_e = model.d_e;
    const d_h = model.d_h;
    if (model.V_scale) |s| scaleColumns(g.V.items, d_v, s);
    if (model.E_scale) |s| scaleColumns(g.E.items, d_e, s);
    const V = Matrix.init(g.V.items, n_atoms, d_v);
    const E = Matrix.init(g.E.items, n_edges, d_e);
    const src = g.src.items;
    const dst = g.dst.items;
    const rev = g.rev.items;
    const batch = g.batch.items;

    ws.counts.clearRetainingCapacity();
    try ws.counts.appendNTimes(gpa, 0, n);
    for (batch) |b| ws.counts.items[b] += 1;
    const counts = ws.counts.items;

    // H_0 = W_i(V[src] || E) (bond) or W_i(V[src]) (atom).
    const in_cols = model.W_i.in_features;
    const x = try ws.x.matrix(gpa, n_edges, in_cols);
    for (0..n_edges) |e| {
        const r = x.row(e);
        @memcpy(r[0..d_v], V.constRow(src[e]));
        if (model.message_passing == .bond) @memcpy(r[d_v..], E.constRow(e));
    }
    const h0 = try ws.h0.matrix(gpa, n_edges, d_h);
    const gws = try ws.products(gpa);
    try model.W_i.forward(gws, h0, x);
    const h = try ws.h.matrix(gpa, n_edges, d_h);
    @memcpy(h.data, h0.data);
    model.tau.apply(h);

    const tmp = try ws.tmp.matrix(gpa, n_edges, d_h);
    const hv = try ws.hv.matrix(gpa, n_atoms, d_h);

    switch (model.mp_type) {
        .dmpnn => {
            for (1..model.depth) |_| {
                if (model.undirected) {
                    for (0..n_edges) |e| {
                        for (tmp.row(e), h.constRow(e), h.constRow(rev[e])) |*t, a, b| t.* = (a + b) / 2;
                    }
                    @memcpy(h.data, tmp.data);
                }
                switch (model.message_passing) {
                    .bond => {
                        const ma = try ws.m_atoms.matrix(gpa, n_atoms, d_h);
                        scatterSum(ma, h, dst);
                        const m = try ws.m.matrix(gpa, n_edges, d_h);
                        for (0..n_edges) |e| {
                            for (m.row(e), ma.constRow(src[e]), h.constRow(rev[e])) |*o, a, b| o.* = a - b;
                        }
                        try model.W_h.forward(gws, tmp, m);
                    },
                    .atom => {
                        const w = d_h + d_e;
                        const hc = try ws.vm.matrix(gpa, n_edges, w);
                        for (0..n_edges) |e| {
                            @memcpy(hc.row(e)[0..d_h], h.constRow(e));
                            @memcpy(hc.row(e)[d_h..], E.constRow(e));
                        }
                        const ma = try ws.m_atoms.matrix(gpa, n_atoms, w);
                        scatterSum(ma, hc, dst);
                        const m = try ws.m.matrix(gpa, n_edges, w);
                        for (0..n_edges) |e| @memcpy(m.row(e), ma.constRow(src[e]));
                        try model.W_h.forward(gws, tmp, m);
                    },
                }
                for (h.data, h0.data, tmp.data) |*o, a, b| o.* = a + b;
                model.tau.apply(h);
            }
            const mv = try ws.m_atoms.matrix(gpa, n_atoms, d_h);
            scatterSum(mv, h, dst);
            const vm = try ws.vm.matrix(gpa, n_atoms, d_v + d_h);
            for (0..n_atoms) |i| {
                @memcpy(vm.row(i)[0..d_v], V.constRow(i));
                @memcpy(vm.row(i)[d_v..], mv.constRow(i));
            }
            try model.W_o.forward(gws, hv, vm);
            model.tau.apply(hv);
        },
        .jk_dmpnn => {
            const hat0 = try ws.hopAt(gpa, 0, n_atoms, d_h);
            scatterSum(hat0, h, dst);
            const m = try ws.m.matrix(gpa, n_edges, d_h);
            for (1..model.depth) |t| {
                const ma = try ws.hopAt(gpa, t - 1, n_atoms, d_h);
                for (0..n_edges) |e| {
                    for (m.row(e), ma.constRow(src[e]), h.constRow(rev[e])) |*o, a, b| o.* = a - b;
                }
                try model.W_h.forward(gws, tmp, m);
                for (h.data, h0.data, tmp.data) |*o, a, b| o.* = a + b;
                model.tau.apply(h);
                const hat = try ws.hopAt(gpa, t, n_atoms, d_h);
                scatterSum(hat, h, dst);
            }
            const hop_w = try ws.hop_w.matrix(gpa, model.depth, d_h);
            arch_ops.hopSoftmaxFwd(f32, model.hop_logits.?, hop_w.data, model.depth, d_h);
            const m_jk = try ws.m_jk.matrix(gpa, n_atoms, d_h);
            @memset(m_jk.data, 0);
            for (0..model.depth) |t| {
                const hat = try ws.hopAt(gpa, t, n_atoms, d_h);
                const hw = hop_w.constRow(t);
                for (0..n_atoms) |i| {
                    for (m_jk.row(i), hat.constRow(i), hw) |*o, v, wt| o.* += v * wt;
                }
            }
            const h0a = try ws.hopAt(gpa, 0, n_atoms, d_h);
            const vm = try ws.vm.matrix(gpa, n_atoms, d_v + 2 * d_h);
            for (0..n_atoms) |i| {
                const r = vm.row(i);
                @memcpy(r[0..d_v], V.constRow(i));
                @memcpy(r[d_v .. d_v + d_h], h0a.constRow(i));
                @memcpy(r[d_v + d_h ..], m_jk.constRow(i));
            }
            try model.W_o.forward(gws, hv, vm);
        },
        .vn_dmpnn => {
            const g_vn = try ws.vn_g.matrix(gpa, n, d_h);
            for (0..n) |i| @memcpy(g_vn.row(i), model.vn_init.?);
            const ma = try ws.m_atoms.matrix(gpa, n_atoms, d_h);
            const m = try ws.m.matrix(gpa, n_edges, d_h);
            for (1..model.depth) |_| {
                scatterSum(ma, h, dst);
                const bc = try stepVn(model.vn_shared.?, model.tau, gws, g_vn, ma, ws, gpa, batch, counts);
                for (0..n_edges) |e| {
                    for (m.row(e), ma.constRow(src[e]), h.constRow(rev[e])) |*o, a, b| o.* = a - b;
                }
                try model.W_h.forward(gws, tmp, m);
                for (0..n_edges) |e| {
                    const eb = batch[src[e]];
                    for (h.row(e), h0.constRow(e), tmp.constRow(e), bc.constRow(eb)) |*o, u, v, bv| o.* = u + v + bv;
                }
                model.tau.apply(h);
            }
            scatterSum(ma, h, dst);
            const vm = try ws.vm.matrix(gpa, n_atoms, d_v + 2 * d_h);
            for (0..n_atoms) |i| {
                const r = vm.row(i);
                @memcpy(r[0..d_v], V.constRow(i));
                @memcpy(r[d_v .. d_v + d_h], ma.constRow(i));
                @memcpy(r[d_v + d_h ..], g_vn.constRow(batch[i]));
            }
            try model.W_o.forward(gws, hv, vm);
        },
        .modern_dmpnn, .modern_novn => {
            const use_vn = model.mp_type == .modern_dmpnn;
            const hat0 = try ws.hopAt(gpa, 0, n_atoms, d_h);
            scatterSum(hat0, h, dst);
            var g_vn: Matrix = undefined;
            if (use_vn) {
                g_vn = try ws.vn_g.matrix(gpa, n, d_h);
                for (0..n) |i| @memcpy(g_vn.row(i), model.vn_init.?);
            }
            const me = try ws.m.matrix(gpa, n_edges, d_h);
            const m_buf = try ws.hopAt(gpa, model.depth, n_edges, d_h);
            const w0_buf = try ws.f1.matrix(gpa, n_edges, d_h);
            for (model.modern_hops, 0..) |mh, step| {
                const mv = try ws.hopAt(gpa, step, n_atoms, d_h);
                for (0..n_edges) |e| {
                    for (me.row(e), mv.constRow(src[e]), h.constRow(rev[e])) |*o, a, b| o.* = a - b;
                }
                mh.norm.apply(m_buf, me);
                model.tau.apply(m_buf);
                try mh.W_h.forward(gws, tmp, m_buf);
                try mh.W_0.forward(gws, w0_buf, h0);
                for (tmp.data, w0_buf.data) |*o, wv| o.* += wv;
                if (mh.vn) |vn_b| {
                    const bc = try stepVn(vn_b, model.tau, gws, g_vn, mv, ws, gpa, batch, counts);
                    for (0..n_edges) |e| {
                        const eb = batch[src[e]];
                        for (tmp.row(e), bc.constRow(eb)) |*o, bv| o.* += bv;
                    }
                }
                model.tau.apply(tmp);
                for (h.data, tmp.data) |*o, uv| o.* += uv;
                const hat = try ws.hopAt(gpa, step + 1, n_atoms, d_h);
                scatterSum(hat, h, dst);
            }
            const hop_w = try ws.hop_w.matrix(gpa, model.depth, d_h);
            arch_ops.hopSoftmaxFwd(f32, model.hop_logits.?, hop_w.data, model.depth, d_h);
            const m_jk = try ws.m_jk.matrix(gpa, n_atoms, d_h);
            @memset(m_jk.data, 0);
            for (0..model.depth) |t| {
                const hat = try ws.hopAt(gpa, t, n_atoms, d_h);
                const hw = hop_w.constRow(t);
                for (0..n_atoms) |i| {
                    for (m_jk.row(i), hat.constRow(i), hw) |*o, v, wt| o.* += v * wt;
                }
            }
            const h0a = try ws.hopAt(gpa, 0, n_atoms, d_h);
            const wo_in = d_v + 2 * d_h + (if (use_vn) d_h else 0);
            const vm = try ws.vm.matrix(gpa, n_atoms, wo_in);
            for (0..n_atoms) |i| {
                const r = vm.row(i);
                @memcpy(r[0..d_v], V.constRow(i));
                @memcpy(r[d_v .. d_v + d_h], h0a.constRow(i));
                @memcpy(r[d_v + d_h .. d_v + 2 * d_h], m_jk.constRow(i));
                if (use_vn) @memcpy(r[d_v + 2 * d_h ..], g_vn.constRow(batch[i]));
            }
            const onorm = try ws.out_normed.matrix(gpa, n_atoms, wo_in);
            model.out_norm.?.apply(onorm, vm);
            try model.W_o.forward(gws, hv, onorm);
        },
    }

    // Aggregation over the atoms of each molecule.
    const z = try ws.z.matrix(gpa, n, d_h);
    switch (model.agg) {
        .sum, .norm, .mean => {
            scatterSum(z, hv, batch);
            switch (model.agg) {
                .norm => |c| for (z.data) |*v| {
                    v.* /= c;
                },
                .mean => {
                    for (0..n) |i| {
                        const c = counts[i];
                        if (c > 0) for (z.row(i)) |*v| {
                            v.* /= c;
                        };
                    }
                },
                else => {},
            }
        },
        .attentive => |*w| {
            const logits = try ws.tmp.matrix(gpa, n_atoms, 1);
            try w.forward(gws, logits, hv);
            for (logits.data) |*v| v.* = @exp(v.*);
            ws.counts.clearRetainingCapacity();
            try ws.counts.appendNTimes(gpa, 0, n);
            for (batch, logits.data) |b, l| ws.counts.items[b] += l;
            @memset(z.data, 0);
            for (batch, logits.data, 0..) |b, l, i| {
                const alpha = l / ws.counts.items[b];
                for (z.row(b), hv.constRow(i)) |*o, v| o.* += alpha * v;
            }
        },
        .mean_sum => |*proj| {
            const s_m = try ws.agg_a.matrix(gpa, n, d_h);
            scatterSum(s_m, hv, batch);
            const feat = try ws.agg_feat.matrix(gpa, n, 2 * d_h);
            for (0..n) |i| {
                const c: f64 = @floatCast(@max(counts[i], 1));
                const dst_r = feat.row(i);
                const sr = s_m.constRow(i);
                for (dst_r[0..d_h], dst_r[d_h .. 2 * d_h], sr) |*om, *os, sv| {
                    om.* = @floatCast(@as(f64, @floatCast(sv)) / c);
                    os.* = sv / 20.0;
                }
            }
            try proj.forward(gws, z, feat);
        },
        .pna_sum => |*proj| {
            const s_m = try ws.agg_a.matrix(gpa, n, d_h);
            scatterSum(s_m, hv, batch);
            const mx_m = try ws.agg_b.matrix(gpa, n, d_h);
            const sd_m = try ws.agg_c.matrix(gpa, n, d_h);
            @memset(mx_m.data, -std.math.inf(f32));
            for (0..n_atoms) |i| {
                const mxr = mx_m.row(batch[i]);
                for (mxr, hv.constRow(i)) |*o, v| {
                    if (v > o.*) o.* = v;
                }
            }
            for (0..n) |i| {
                if (counts[i] == 0) @memset(mx_m.row(i), 0);
            }
            @memset(sd_m.data, 0);
            for (0..n_atoms) |i| {
                const m = batch[i];
                const c: f64 = @floatCast(@max(counts[m], 1));
                const sr = s_m.constRow(m);
                const sdr = sd_m.row(m);
                for (sdr, hv.constRow(i), sr) |*o, v, sv| {
                    const diff = @as(f64, @floatCast(v)) - @as(f64, @floatCast(sv)) / c;
                    o.* += @floatCast(diff * diff);
                }
            }
            const feat = try ws.agg_feat.matrix(gpa, n, 4 * d_h);
            for (0..n) |i| {
                const c: f64 = @floatCast(@max(counts[i], 1));
                const dst_r = feat.row(i);
                const sr = s_m.constRow(i);
                const mxr = mx_m.constRow(i);
                const sdr = sd_m.constRow(i);
                for (0..d_h) |j| {
                    dst_r[j] = @floatCast(@as(f64, @floatCast(sr[j])) / c);
                    dst_r[d_h + j] = sr[j] / 20.0;
                    dst_r[2 * d_h + j] = mxr[j];
                    dst_r[3 * d_h + j] = @floatCast(@sqrt(@max(@as(f64, @floatCast(sdr[j])) / c, 0.0) + 1e-5));
                }
            }
            try proj.forward(gws, z, feat);
        },
        .pna_log, .pna_dual, .pna_dual_smooth, .pna_dual_balanced => |*pr| {
            const mult: usize = if (model.agg == .pna_log) 4 else 5;
            const s_m = try ws.agg_a.matrix(gpa, n, d_h);
            scatterSum(s_m, hv, batch);
            const mean_m = try ws.agg_b.matrix(gpa, n, d_h);
            const mx_m = try ws.agg_c.matrix(gpa, n, d_h);
            const sd_m = try ws.agg_d.matrix(gpa, n, d_h);
            @memset(mx_m.data, -std.math.inf(f32));
            for (0..n_atoms) |i| {
                const mxr = mx_m.row(batch[i]);
                for (mxr, hv.constRow(i)) |*o, v| {
                    if (v > o.*) o.* = v;
                }
            }
            for (0..n) |i| {
                const c: f64 = @floatCast(@max(counts[i], 1));
                if (counts[i] == 0) @memset(mx_m.row(i), 0);
                for (mean_m.row(i), s_m.constRow(i)) |*o, sv| o.* = @floatCast(@as(f64, @floatCast(sv)) / c);
            }
            @memset(sd_m.data, 0);
            for (0..n_atoms) |i| {
                const m = batch[i];
                const mr = mean_m.constRow(m);
                for (sd_m.row(m), hv.constRow(i), mr) |*o, v, mv| {
                    const diff = @as(f64, @floatCast(v)) - @as(f64, @floatCast(mv));
                    o.* += @floatCast(diff * diff);
                }
            }
            for (0..n) |i| {
                const c: f64 = @floatCast(@max(counts[i], 1));
                for (sd_m.row(i)) |*o| o.* = @floatCast(@sqrt(@max(@as(f64, @floatCast(o.*)) / c, 0.0) + 1e-5));
            }
            const norms = pr.norms.?;
            const mn = try ws.agg_e.matrix(gpa, n, d_h);
            norms.ln_mean.apply(mn, mean_m);
            const mxn = try ws.vn_normed.matrix(gpa, n, d_h);
            norms.ln_max.apply(mxn, mx_m);
            const sdn = try ws.vn_mlp1.matrix(gpa, n, d_h);
            norms.ln_std.apply(sdn, sd_m);
            var lns_n: Matrix = undefined;
            if (model.agg == .pna_dual_balanced) {
                const lsin = try ws.vn_mlp2.matrix(gpa, n, d_h);
                for (lsin.data, s_m.data) |*o, sv| o.* = arch_ops.asinh(f32, sv / 40.0);
                lns_n = try ws.vn_in.matrix(gpa, n, d_h);
                norms.ln_sum.?.apply(lns_n, lsin);
            }
            const feat = try ws.agg_feat.matrix(gpa, n, mult * d_h);
            const inv_log26: f64 = 1.0 / @log(26.0);
            const inv_asinh1: f64 = 1.0 / std.math.asinh(@as(f64, 1.0));
            for (0..n) |i| {
                const c: f64 = @floatCast(@max(counts[i], 1));
                const log_scale = std.math.log1p(c) * inv_log26;
                const dst_r = feat.row(i);
                const mnr = mn.constRow(i);
                @memcpy(dst_r[0..d_h], mnr);
                for (dst_r[d_h .. 2 * d_h], mnr) |*o, mv| o.* = @floatCast(@as(f64, @floatCast(mv)) * log_scale);
                switch (model.agg) {
                    .pna_log => {
                        @memcpy(dst_r[2 * d_h .. 3 * d_h], mxn.constRow(i));
                        @memcpy(dst_r[3 * d_h .. 4 * d_h], sdn.constRow(i));
                    },
                    .pna_dual => {
                        for (dst_r[2 * d_h .. 3 * d_h], s_m.constRow(i)) |*o, sv| o.* = sv / 20.0;
                        @memcpy(dst_r[3 * d_h .. 4 * d_h], mxn.constRow(i));
                        @memcpy(dst_r[4 * d_h .. 5 * d_h], sdn.constRow(i));
                    },
                    .pna_dual_smooth => {
                        for (dst_r[2 * d_h .. 3 * d_h], s_m.constRow(i)) |*o, sv| o.* = 2.0 * arch_ops.asinh(f32, sv / 40.0);
                        @memcpy(dst_r[3 * d_h .. 4 * d_h], mxn.constRow(i));
                        @memcpy(dst_r[4 * d_h .. 5 * d_h], sdn.constRow(i));
                    },
                    .pna_dual_balanced => {
                        const asinh_scale = std.math.asinh(c / 25.0) * inv_asinh1;
                        for (dst_r[2 * d_h .. 3 * d_h], lns_n.constRow(i)) |*o, lv| {
                            o.* = @floatCast(0.5 * @as(f64, @floatCast(lv)) * asinh_scale);
                        }
                        @memcpy(dst_r[3 * d_h .. 4 * d_h], mxn.constRow(i));
                        @memcpy(dst_r[4 * d_h .. 5 * d_h], sdn.constRow(i));
                    },
                    else => unreachable,
                }
            }
            try pr.proj.forward(gws, z, feat);
        },
        .gated_attn_sum => |*ga| {
            const d_mid = d_h / 2;
            const head_dim = d_h / 4;
            const g1 = try ws.agg_a.matrix(gpa, n_atoms, d_mid);
            try ga.gate_w1.forward(gws, g1, hv);
            for (g1.data) |*v| v.* = arch_ops.silu(f32, v.*);
            const scores = try ws.agg_b.matrix(gpa, n_atoms, 4);
            try ga.gate_w2.forward(gws, scores, g1);
            const val = try ws.agg_c.matrix(gpa, n_atoms, d_h);
            try ga.val_proj.forward(gws, val, hv);

            const smax = try ws.agg_d.matrix(gpa, n, 4);
            const sexp = try ws.agg_e.matrix(gpa, n, 4);
            @memset(smax.data, -std.math.inf(f32));
            @memset(sexp.data, 0);
            for (0..n_atoms) |i| {
                const mxr = smax.row(batch[i]);
                for (mxr, scores.constRow(i)) |*o, s| {
                    if (s > o.*) o.* = s;
                }
            }
            for (0..n_atoms) |i| {
                const m = batch[i];
                const mxr = smax.constRow(m);
                const sr = sexp.row(m);
                for (0..4) |hd| {
                    const diff = std.math.clamp(@as(f64, @floatCast(scores.constRow(i)[hd])) - @as(f64, @floatCast(mxr[hd])), -20.0, 20.0);
                    sr[hd] += @floatCast(@exp(diff));
                }
            }
            const feat = try ws.agg_feat.matrix(gpa, n, 2 * d_h);
            @memset(feat.data, 0);
            for (0..n_atoms) |i| {
                const m = batch[i];
                const mxr = smax.constRow(m);
                const ser = sexp.constRow(m);
                const dst_r = feat.row(m);
                const hr = hv.constRow(i);
                const vr = val.constRow(i);
                for (0..4) |hd| {
                    const diff = std.math.clamp(@as(f64, @floatCast(scores.constRow(i)[hd])) - @as(f64, @floatCast(mxr[hd])), -20.0, 20.0);
                    const wt = @exp(diff) / @max(@as(f64, @floatCast(ser[hd])), 1e-8);
                    for (dst_r[hd * head_dim ..][0..head_dim], vr[hd * head_dim ..][0..head_dim]) |*o, vv| {
                        o.* += @floatCast(@as(f64, @floatCast(vv)) * wt);
                    }
                }
                for (dst_r[d_h .. 2 * d_h], hr) |*o, v| o.* += v / 20.0;
            }
            try ga.proj.forward(gws, z, feat);
        },
        .gem_sum => |*gm| {
            const s_m = try ws.agg_a.matrix(gpa, n, d_h);
            const sp_m = try ws.agg_b.matrix(gpa, n, d_h);
            scatterSum(s_m, hv, batch);
            @memset(sp_m.data, 0);
            for (0..n_atoms) |i| {
                const spr = sp_m.row(batch[i]);
                const hr = hv.constRow(i);
                for (0..d_h) |j| {
                    const sig = 1.0 / (1.0 + @exp(-@as(f64, @floatCast(gm.p_logit[j]))));
                    const pv = 1.0 + 4.0 * sig;
                    const v: f64 = @floatCast(hr[j]);
                    const sgn: f64 = if (v > 0) 1.0 else if (v < 0) -1.0 else 0.0;
                    spr[j] += @floatCast(sgn * std.math.pow(f64, @abs(v) + 1e-4, pv));
                }
            }
            const feat = try ws.agg_feat.matrix(gpa, n, 2 * d_h);
            for (0..n) |i| {
                const c: f64 = @floatCast(@max(counts[i], 1));
                const dst_r = feat.row(i);
                const spr = sp_m.constRow(i);
                const sr = s_m.constRow(i);
                for (0..d_h) |j| {
                    const sig = 1.0 / (1.0 + @exp(-@as(f64, @floatCast(gm.p_logit[j]))));
                    const inv_p = 1.0 / (1.0 + 4.0 * sig);
                    const msp = @as(f64, @floatCast(spr[j])) / c;
                    const sgn: f64 = if (msp > 0) 1.0 else if (msp < 0) -1.0 else 0.0;
                    dst_r[j] = @floatCast(sgn * std.math.pow(f64, @abs(msp) + 1e-6, inv_p));
                    dst_r[d_h + j] = sr[j] / 20.0;
                }
            }
            try gm.proj.forward(gws, z, feat);
        },
    }
    if (model.bn) |bn| {
        for (0..n) |i| for (z.row(i), bn.alpha, bn.beta) |*v, a, b| {
            v.* = v.* * a + b;
        };
    }
    return z;
}

/// Runs `ffn[:stop]` on `z` (Python slice semantics over the FFN's
/// modules: block 0 is a linear layer, every later block is activation
/// then linear, and a spectral model ends in its activation).
fn runFfn(model: *const Model, gpa: Allocator, ws: *Workspace, z: Matrix, stop: usize) Allocator.Error!Matrix {
    var cur = z;
    const blocks = @min(stop, model.ffn.len);
    for (model.ffn[0..blocks], 0..) |*l, k| {
        if (k > 0) model.ffn_act.apply(cur);
        const buf = if (k % 2 == 0) &ws.f1 else &ws.f2;
        const out = try buf.matrix(gpa, cur.rows, l.out_features);
        try l.forward(try ws.products(gpa), out, cur);
        cur = out;
    }
    if (stop > model.ffn.len) spectralActivation(model, cur.data);
    return cur;
}

/// The spectral activation module (the last module of a spectral model's
/// `ffn`), in place.
pub fn spectralActivation(model: *const Model, data: []f32) void {
    for (data) |*v| v.* = switch (model.spectral_activation) {
        .softplus => tensor.softplus(v.*),
        .exp => @exp(v.*),
    };
}

/// `MPNN.encoding(bmg, i=index)`: the representation after `ffn[:index]`,
/// one row per molecule, copied into `out` (`n_mols * encodingSize`).
pub fn encode(model: *const Model, gpa: Allocator, ws: *Workspace, g: *BatchGraph, index: i64, out: []f32) Allocator.Error!void {
    const z = try fingerprint(model, gpa, ws, g);
    const r = try runFfn(model, gpa, ws, z, model.encodeStop(index));
    @memcpy(out, r.data);
}

/// `MPNN.forward`: the predictions of every molecule of `g` into `out`
/// (`n_mols * outputSize`, task-major: task `t` of molecule `i` starts at
/// `(i * n_tasks + t) * valuesPerTask`).
pub fn predict(model: *const Model, gpa: Allocator, ws: *Workspace, g: *BatchGraph, out: []f32) Allocator.Error!void {
    const z = try fingerprint(model, gpa, ws, g);
    // `SpectralFFN.forward` runs `self.ffn`, which ends in the spectral
    // activation, and then applies that activation again before
    // normalizing: chemprop's behaviour, kept.
    const y = try runFfn(model, gpa, ws, z, model.ffnModules());
    applyHead(model, y, out);
}

/// The predictor head's transform of the FFN's output `y` (n x the last
/// layer's width; for a spectral model after its `ffn`'s activation) into
/// `out` (`n * outputSize`).
pub fn applyHead(model: *const Model, y: Matrix, out: []f32) void {
    const T = model.n_tasks;
    const k = model.predictor.valuesPerTask(model.n_classes);
    std.debug.assert(out.len == y.rows * T * k);
    const mean = model.out_mean;
    const scale = model.out_scale;
    for (0..y.rows) |i| {
        const r = y.constRow(i);
        const o = out[i * T * k ..][0 .. T * k];
        switch (model.predictor) {
            .regression => for (0..T) |t| {
                o[t] = unscale(r[t], mean, scale, t);
            },
            .mve => for (0..T) |t| {
                o[2 * t] = unscale(r[t], mean, scale, t);
                var v = tensor.softplus(r[T + t]);
                if (scale) |s| v = v * (s[t] * s[t]);
                o[2 * t + 1] = v;
            },
            .evidential => for (0..T) |t| {
                o[4 * t] = unscale(r[t], mean, scale, t);
                o[4 * t + 1] = tensor.softplus(r[T + t]);
                o[4 * t + 2] = tensor.softplus(r[2 * T + t]) + 1;
                var beta = tensor.softplus(r[3 * T + t]);
                if (scale) |s| beta = beta * (s[t] * s[t]);
                o[4 * t + 3] = beta;
            },
            .quantile => for (0..T) |t| {
                const lo = unscale(r[t], mean, scale, t);
                const hi = unscale(r[T + t], mean, scale, t);
                o[2 * t] = (lo + hi) / 2;
                o[2 * t + 1] = hi - lo;
            },
            .classification => for (0..T) |t| {
                o[t] = tensor.sigmoid(r[t]);
            },
            .classification_dirichlet => for (0..T) |t| {
                const a0 = tensor.softplus(r[2 * t]) + 1;
                const a1 = tensor.softplus(r[2 * t + 1]) + 1;
                const s = a0 + a1;
                o[2 * t] = a1 / s;
                o[2 * t + 1] = 2 / s;
            },
            .multiclass => {
                @memcpy(o, r);
                for (0..T) |t| tensor.softmax(o[t * k ..][0..k]);
            },
            .multiclass_dirichlet => for (0..T) |t| {
                const seg = o[t * k ..][0..k];
                var s: f32 = 0;
                for (seg, r[t * k ..][0..k]) |*a, x| {
                    a.* = tensor.softplus(x) + 1;
                    s += a.*;
                }
                for (seg) |*a| a.* /= s;
            },
            .spectral => {
                // The second application of the activation, then the sum
                // to one.
                var s: f32 = 0;
                for (o, r) |*a, x| {
                    a.* = switch (model.spectral_activation) {
                        .softplus => tensor.softplus(x),
                        .exp => @exp(x),
                    };
                    s += a.*;
                }
                for (o) |*a| a.* /= s;
            },
        }
    }
}

fn unscale(x: f32, mean: ?[]f32, scale: ?[]f32, t: usize) f32 {
    const s = scale orelse return x;
    return x * s[t] + mean.?[t];
}
