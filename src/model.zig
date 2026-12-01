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
const Activation = tensor.Activation;
const gemm_mod = @import("gemm.zig");
const featurize = @import("featurize.zig");
const AtomMode = featurize.AtomMode;
const BatchGraph = featurize.BatchGraph;
const torchfile = @import("torchfile.zig");
const TorchFile = torchfile.TorchFile;
const pickle = @import("pickle.zig");
const Value = pickle.Value;

pub const MessagePassing = enum { bond, atom };

pub const Aggregation = union(enum) {
    mean,
    sum,
    /// `NormAggregation`: the sum divided by `norm`.
    norm: f32,
    /// `AttentiveAggregation`: a softmax over the atoms of each molecule of
    /// `exp(W h)`.
    attentive: Linear,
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
    d_v: usize,
    d_e: usize,
    d_h: usize,
    depth: usize,
    undirected: bool,
    tau: Activation,
    W_i: Linear,
    W_h: Linear,
    W_o: Linear,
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
    /// The file is a chemprop model zchemprop does not implement (the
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
    return loader.build(options);
}

const Loader = struct {
    gpa: Allocator,
    file: *TorchFile,
    diag: *Diagnostic,
    arena: std.heap.ArenaAllocator,
    state: Value = .none,
    used: std.StringHashMapUnmanaged(void) = .empty,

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

    /// A tensor of the state dict with the given shape, as f32.
    fn tensorOf(self: *Loader, key: []const u8, shape: []const u64) LoadError![]f32 {
        const v = self.state.get(key) orelse return self.invalid("no tensor '{s}' in the state dict", .{key});
        try self.markUsed(key);
        return self.file.floats(self.arena.allocator(), v, shape) catch |err| switch (err) {
            error.TensorShapeMismatch => {
                const t = self.file.tensor(v) catch return err;
                return self.invalid("tensor '{s}' has shape {any}, expected {any}", .{ key, t.shape, shape });
            },
            error.UnsupportedDtype => return self.unsupported("tensor '{s}' is not a floating-point tensor of a known type", .{key}),
            else => return err,
        };
    }

    fn linear(self: *Loader, prefix: []const u8, in: usize, out: usize, with_bias: bool) LoadError!Linear {
        var buf: [128]u8 = undefined;
        const wkey = std.fmt.bufPrint(&buf, "{s}.weight", .{prefix}) catch unreachable;
        const w = try self.tensorOf(wkey, &.{ out, in });
        var b: ?[]f32 = null;
        const bkey = try std.fmt.allocPrint(self.arena.allocator(), "{s}.bias", .{prefix});
        if (with_bias) {
            b = try self.tensorOf(bkey, &.{out});
        } else if (self.has(bkey)) {
            return self.invalid("'{s}' present for a layer without bias", .{bkey});
        }
        return Linear.init(self.arena.allocator(), in, out, w, b);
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
    /// that built it (`LeakyReLU(0.01)`, as zchemprop writes it).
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

    fn build(self: *Loader, options: LoadOptions) LoadError!Model {
        const root = self.file.root;
        if (root.dictItems() == null) return self.invalid("the pickle is not a dict", .{});
        if (root.get("args") != null and root.get("hyper_parameters") == null)
            return self.unsupported("chemprop v1 checkpoint (convert it with 'chemprop convert')", .{});
        const hp = try self.dict(root, "the file", "hyper_parameters");
        self.state = try self.dict(root, "the file", "state_dict");

        const mp = hp.get("message_passing") orelse return self.invalid("no 'message_passing' hyperparameters", .{});
        if (mp.dictItems() == null) return self.invalid("'message_passing' hyperparameters are not a dict", .{});
        const mp_cls = try self.class(mp, "message_passing");
        const kind: MessagePassing = if (mp_cls.is("chemprop.nn.message_passing.base", "BondMessagePassing"))
            .bond
        else if (mp_cls.is("chemprop.nn.message_passing.base", "AtomMessagePassing"))
            .atom
        else
            return self.unsupported("message passing class {s}.{s} (multicomponent and mol-atom-bond models are not supported)", .{ mp_cls.module, mp_cls.name });
        if (hp.get("predictor") == null) return self.unsupported("model without a 'predictor' (mol-atom-bond models are not supported)", .{});

        const limit = 1 << 20;
        const d_v = try self.size(mp, "message_passing", "d_v", null, limit);
        const d_e = try self.size(mp, "message_passing", "d_e", null, limit);
        const d_h = try self.size(mp, "message_passing", "d_h", null, limit);
        const depth = try self.size(mp, "message_passing", "depth", null, 1000);
        if (depth == 0) return self.unsupported("message passing depth 0", .{});
        const bias = try self.boolean(mp, "message_passing", "bias", false);
        const undirected = try self.boolean(mp, "message_passing", "undirected", false);
        const d_vd = try self.size(mp, "message_passing", "d_vd", 0, limit);
        if (d_vd != 0) return self.unsupported("extra atom descriptors (message_passing.d_vd = {d})", .{d_vd});
        if (!isIdentity(mp.get("V_d_transform"))) return self.unsupported("atom descriptor scaling (V_d_transform)", .{});

        // The atom featurizer: its width must be d_v, and the bonds' d_e.
        const mode = options.atom_mode orelse AtomMode.fromAtomDim(d_v) orelse
            return self.unsupported("atom feature width d_v = {d} matches no atom featurizer (V2 72, V1 133, ORGANIC 44, RIGR 52); reaction (CGR) models and extra atom features are not supported", .{d_v});
        if (mode.atomDim() != d_v)
            return self.unsupported("the {t} atom featurizer has {d} features but the model expects d_v = {d}", .{ mode, mode.atomDim(), d_v });
        if (mode.bondDim() != d_e)
            return self.unsupported("bond feature width d_e = {d} (the {t} featurizer gives {d}); extra bond features are not supported", .{ d_e, mode, mode.bondDim() });

        var model: Model = undefined;
        model.atom_mode = mode;
        model.message_passing = kind;
        model.d_v = d_v;
        model.d_e = d_e;
        model.d_h = d_h;
        model.depth = depth;
        model.undirected = undirected;
        model.tau = try self.activation(mp.get("activation"), "message_passing", "message_passing.tau.weight", d_h);
        switch (kind) {
            .bond => {
                model.W_i = try self.linear("message_passing.W_i", d_v + d_e, d_h, bias);
                model.W_h = try self.linear("message_passing.W_h", d_h, d_h, bias);
            },
            .atom => {
                model.W_i = try self.linear("message_passing.W_i", d_v, d_h, bias);
                model.W_h = try self.linear("message_passing.W_h", d_e + d_h, d_h, bias);
            },
        }
        model.W_o = try self.linear("message_passing.W_o", d_v + d_h, d_h, true);
        if (self.has("message_passing.W_d.weight")) return self.unsupported("extra atom descriptors (message_passing.W_d)", .{});

        // Graph transform: identity, or a ScaleTransform of V and/or E.
        model.V_scale = null;
        model.E_scale = null;
        const gt = mp.get("graph_transform");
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

        // Batch normalization (eval: running statistics).
        model.bn = null;
        if (try self.boolean(hp, "hyper_parameters", "batch_norm", false)) {
            const w = try self.tensorOf("bn.weight", &.{d_h});
            const b = try self.tensorOf("bn.bias", &.{d_h});
            const mean = try self.tensorOf("bn.running_mean", &.{d_h});
            const variance = try self.tensorOf("bn.running_var", &.{d_h});
            if (self.has("bn.num_batches_tracked")) try self.markUsed("bn.num_batches_tracked");
            const eps: f32 = 1e-5;
            for (w, b, mean, variance) |*a, *bb, m, v| {
                const invstd = 1 / @sqrt(v + eps);
                a.* = invstd * a.*;
                bb.* = bb.* - m * a.*;
            }
            model.bn = .{ .alpha = w, .beta = b };
        } else if (self.has("bn.weight")) return self.invalid("batch_norm is off but the state dict has bn.*", .{});

        if (!isIdentity(hp.get("X_d_transform")) or self.has("X_d_transform.mean"))
            return self.unsupported("extra molecule descriptors (X_d_transform)", .{});

        try self.buildPredictor(hp, &model, limit);

        // Every tensor must have been used, except the training-only ones.
        for (self.state.dictItems().?) |item| {
            const key = switch (item.key) {
                .string => |s| s,
                else => return self.invalid("a state dict key is not a string", .{}),
            };
            if (self.used.contains(key)) continue;
            if (std.mem.startsWith(u8, key, "metrics.") or std.mem.startsWith(u8, key, "predictor.criterion.")) continue;
            if (std.mem.startsWith(u8, key, "predictor.output_transform.") and !model.predictor.unscales()) continue;
            return self.unsupported("state dict entry '{s}' belongs to nothing zchemprop implements", .{key});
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
    counts: std.ArrayList(f32) = .empty,
    gemm: ?gemm_mod.Workspace(f32) = null,

    pub fn deinit(self: *Workspace, gpa: Allocator) void {
        inline for (.{ "x", "h0", "h", "tmp", "m_atoms", "m", "vm", "hv", "z", "f1", "f2" }) |f| @field(self, f).deinit(gpa);
        self.counts.deinit(gpa);
        if (self.gemm) |*g| g.deinit();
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

/// The learned representation of every molecule of `g` after aggregation
/// and batch normalization (`MPNN.fingerprint`): a `n_mols x d_h` view
/// into the workspace.
pub fn fingerprint(model: *const Model, gpa: Allocator, ws: *Workspace, g: *BatchGraph) Allocator.Error!Matrix {
    const n_atoms = g.numAtoms();
    const n_edges = g.numEdges();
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
    for (1..model.depth) |_| {
        if (model.undirected) {
            for (0..n_edges) |e| {
                for (tmp.row(e), h.constRow(e), h.constRow(rev[e])) |*t, a, b| t.* = (a + b) / 2;
            }
            @memcpy(h.data, tmp.data);
        }
        switch (model.message_passing) {
            .bond => {
                // M = (sum of H into each atom)[src] - H[rev]
                const ma = try ws.m_atoms.matrix(gpa, n_atoms, d_h);
                scatterSum(ma, h, dst);
                const m = try ws.m.matrix(gpa, n_edges, d_h);
                for (0..n_edges) |e| {
                    for (m.row(e), ma.constRow(src[e]), h.constRow(rev[e])) |*o, a, b| o.* = a - b;
                }
                try model.W_h.forward(gws, tmp, m);
            },
            .atom => {
                // M = (sum of (H || E) into each atom)[src]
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
    // Readout: M_v = sum of H into each atom; H_v = tau(W_o(V || M_v)).
    const mv = try ws.m_atoms.matrix(gpa, n_atoms, d_h);
    scatterSum(mv, h, dst);
    const vm = try ws.vm.matrix(gpa, n_atoms, d_v + d_h);
    for (0..n_atoms) |i| {
        @memcpy(vm.row(i)[0..d_v], V.constRow(i));
        @memcpy(vm.row(i)[d_v..], mv.constRow(i));
    }
    const hv = try ws.hv.matrix(gpa, n_atoms, d_h);
    try model.W_o.forward(gws, hv, vm);
    model.tau.apply(hv);

    // Aggregation over the atoms of each molecule.
    const n = g.n_mols;
    const z = try ws.z.matrix(gpa, n, d_h);
    const batch = g.batch.items;
    switch (model.agg) {
        .sum, .norm, .mean => {
            scatterSum(z, hv, batch);
            switch (model.agg) {
                .norm => |c| for (z.data) |*v| {
                    v.* /= c;
                },
                .mean => {
                    ws.counts.clearRetainingCapacity();
                    try ws.counts.appendNTimes(gpa, 0, n);
                    for (batch) |b| ws.counts.items[b] += 1;
                    for (0..n) |i| {
                        const c = ws.counts.items[i];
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
