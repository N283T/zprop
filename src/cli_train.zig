//! `zprop train`: chemprop's `train` command for single-molecule
//! regression, binary classification and multiclass models. Option names
//! are chemprop's; options zprop does not implement are refused by
//! name, never ignored.
//!
//! Outputs follow chemprop's layout:
//!
//!     OUTPUT/config.toml       the settings (and the seed when it was drawn)
//!     OUTPUT/splits.json       one {"train","val","test"} object per replicate
//!     OUTPUT/[replicate_R/]model_J/best.pt
//!     OUTPUT/[replicate_R/]model_J/test_predictions.csv
//!     OUTPUT/[replicate_R/]model_J/metrics.csv   one row per epoch
//!
//! (`replicate_R/` only with several replicates, as in chemprop; no
//! Lightning checkpoints, logs or TensorBoard files.)

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const zp = @import("zprop");
const featurize = zp.featurize;
const net = zp.net;
const train = zp.train;
const model_mod = zp.model;
const split = zp.split;
const Metric = zp.metrics.Metric;
const csv = zp.csv;
const main = @import("main.zig");
const Cli = main.Cli;

pub const usage =
    \\usage: zprop train -i DATA.csv [OPTIONS]
    \\
    \\Trains chemprop v2 models (single molecules; regression, classification,
    \\multiclass) as `chemprop train` does, with chemprop's option names.
    \\
    \\Data:
    \\  -i, --data-path FILE           input CSV (one file)
    \\  -o, --output-dir, --save-dir DIR
    \\                                 default chemprop_training/STEM/TIME (UTC)
    \\  -s, --smiles-columns NAME      the SMILES column (default: the first)
    \\  --target-columns NAME...       default: every other column
    \\  --ignore-columns NAME...
    \\  --no-header-row
    \\  -w, --weight-column NAME       per-row loss weights
    \\  --task-weights W...            per-task loss weights
    \\  --multi-hot-atom-featurizer-mode V1|V2|ORGANIC|RIGR, --keep-h, --ignore-stereo
    \\Task:
    \\  --task-type regression|classification|multiclass  (chemprop's -t)
    \\  -l, --loss-function mse|bce|ce the task's default only
    \\  --multiclass-num-classes N     default 3
    \\  --metrics, --metric M...       mse mae rmse r2 | roc prc accuracy f1
    \\                                 binary-mcc | multiclass-mcc
    \\  --tracking-metric M            default val_loss
    \\  --show-individual-scores       test scores per task
    \\  --save-smiles-splits           train/val/test_smiles.csv per replicate
    \\Splits:
    \\  --split, --split-type random|scaffold_balanced
    \\  --split-sizes TRAIN VAL TEST   default 0.8 0.1 0.1
    \\  --splits-column NAME           train/val/test per row
    \\  --splits-file FILE             JSON list of {"train","val","test"}
    \\  --data-seed N                  default 0 (replicate r: N + r)
    \\  --num-replicates N             default 1
    \\Model:
    \\  --mp-type TYPE                 dmpnn|jk_dmpnn|vn_dmpnn|modern_dmpnn|modern_novn
    \\  --from-foundation FILE         initialize encoder (and matching readout) from .pt/.ckpt
    \\  --message-hidden-dim N  --depth N  --message-bias  --undirected
    \\  --dropout P  --batch-norm
    \\  --aggregation, --agg NAME      mean|sum|norm|mean_sum|pna_sum|pna_log|pna_dual|
    \\                                 pna_dual_smooth|pna_dual_balanced|gated_attn_sum|gem_sum
    \\  --aggregation-norm X  --activation RELU|LEAKYRELU|ELU|TANH|PRELU|SILU|GELU
    \\  --ffn-hidden-dim N...  --ffn-num-layers N
    \\Optimization:
    \\  --epochs N (50)  --warmup-epochs N (2)  --init-lr --max-lr --final-lr
    \\  -b, --batch-size N (64)  --patience N  --min-delta X  --grad-clip X
    \\  --ensemble-size N  --pytorch-seed N (default: drawn, printed and recorded)
    \\Other:
    \\  -t, --threads N                worker threads (default and most: one per
    \\                                 logical CPU); the results do not depend on it
    \\  --accelerator cpu|auto|gpu|cuda|mps|metal
    \\                                 cpu and auto (default): the CPU, the same bytes
    \\                                 for any -t; gpu, cuda, mps and metal: the GPU
    \\                                 via Metal (macOS) or CUDA (Linux/NVIDIA)
    \\                                 (float32 results differ only in rounding)
    \\  --devices auto|1               one device (others are refused)
    \\  --precision fp32|tf32|bf16     GPU matrix precision (default: fp32;
    \\                                 tf32 and bf16 use NVIDIA Tensor Cores
    \\                                 with float32 accumulation)
    \\  --remove-checkpoints, --no-cache,
    \\  -n, --num-workers N            accepted, no effect
    \\  -q                             no per-epoch log
    \\  --timing                       featurization and training time
    \\  --profile                      time per phase (data, products, losses, ...)
    \\  --trace                        for testing: model_J/init.pt (initial
    \\                                 weights) and model_J/trace.json (batch
    \\                                 orders, per-step learning rate and loss)
    \\  --perturb-init SEED             for testing: move every initial weight
    \\                                 by one ulp (random direction)
    \\
;

/// chemprop `train` options with an effect zprop does not implement.
const refused = [_][]const u8{
    "--logfile",                         "--log",                             "-v",
    "-r",                                "--reaction-columns",                "--rxn-mode",
    "--reaction-mode",                   "--add-h",                           "--reorder-atoms",
    "--molecule-featurizers",            "--features-generators",             "--descriptors-path",
    "--descriptors-columns",             "--no-descriptor-scaling",           "--no-atom-feature-scaling",
    "--no-atom-descriptor-scaling",      "--no-bond-feature-scaling",         "--no-bond-descriptor-scaling",
    "--atom-features-path",              "--atom-descriptors-path",           "--bond-features-path",
    "--bond-descriptors-path",           "--constraints-path",                "--constraints-to-targets",
    "--use-cuikmolmaker-featurization",  "--config-path",                     "--checkpoint",
    "--freeze-encoder",                  "--model-frzn",                      "--frzn-ffn-layers",
    "--mpn-shared",                      "--atom-messages",                   "--activation-args",
    "--atom-task-weights",               "--atom-ffn-hidden-dim",             "--atom-ffn-num-layers",
    "--atom-multiclass-num-classes",     "--bond-task-weights",               "--bond-ffn-hidden-dim",
    "--bond-ffn-num-layers",             "--bond-multiclass-num-classes",     "--atom-constrainer-ffn-hidden-dim",
    "--atom-constrainer-ffn-num-layers", "--bond-constrainer-ffn-hidden-dim", "--bond-constrainer-ffn-num-layers",
    "--mol-target-columns",              "--atom-target-columns",             "--bond-target-columns",
    "--v-kl",                            "--evidential-regularization",       "--eps",
    "--alpha",                           "--class-balance",                   "--split-key-molecule",
    "-k",                                "--num-folds",                       "--save-data-splits",
};

const Options = struct {
    data_path: ?[]const u8 = null,
    output_dir: ?[]const u8 = null,
    smiles_column: ?[]const u8 = null,
    target_columns: ?[]const []const u8 = null,
    ignore_columns: []const []const u8 = &.{},
    no_header: bool = false,
    weight_column: ?[]const u8 = null,
    task_weights: ?[]const f64 = null,
    atom_mode: featurize.AtomMode = .v2,
    mol: featurize.MolOptions = .{},
    task: net.Task = .regression,
    n_classes: usize = 3,
    metrics: ?[]const Metric = null,
    tracking: ?[]const u8 = null,
    show_individual: bool = false,
    split_type: enum { random, scaffold_balanced } = .random,
    split_sizes: [3]f64 = .{ 0.8, 0.1, 0.1 },
    splits_column: ?[]const u8 = null,
    splits_file: ?[]const u8 = null,
    data_seed: u64 = 0,
    num_replicates: usize = 1,
    d_h: usize = 300,
    depth: usize = 3,
    mp_type: net.MpType = .dmpnn,
    from_foundation: ?[]const u8 = null,
    message_bias: bool = false,
    undirected: bool = false,
    dropout: f64 = 0,
    batch_norm: bool = false,
    aggregation: net.Aggregation = .norm,
    aggregation_norm: f64 = 100,
    activation: net.Activation = .relu,
    activation_name: []const u8 = "RELU",
    set_atom_mode: bool = false,
    set_mp_type: bool = false,
    set_d_h: bool = false,
    set_depth: bool = false,
    set_message_bias: bool = false,
    set_undirected: bool = false,
    set_activation: bool = false,
    set_aggregation: bool = false,
    ffn_hidden: []const usize = &.{300},
    ffn_layers: usize = 1,
    epochs: usize = 50,
    warmup_epochs: usize = 2,
    init_lr: f64 = 1e-4,
    max_lr: f64 = 1e-3,
    final_lr: f64 = 1e-4,
    batch_size: usize = 64,
    patience: ?usize = null,
    min_delta: f64 = 0,
    grad_clip: ?f64 = null,
    ensemble_size: usize = 1,
    pytorch_seed: ?u64 = null,
    threads: usize = 0,
    quiet: bool = false,
    timing: bool = false,
    profile: bool = false,
    trace: bool = false,
    save_smiles_splits: bool = false,
    perturb_init: ?u64 = null,
    loss_function: ?[]const u8 = null,
    accelerator: main.Accelerator = .cpu,
    precision: zp.gpu.Precision = .fp32,
};

fn eqlAny(a: []const u8, names: []const []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, a, n)) return true;
    return false;
}

fn value(cli: *Cli, args: []const [:0]const u8, i: *usize, name: []const u8) ![]const u8 {
    if (i.* + 1 >= args.len) return cli.fail("{s} needs a value", .{name});
    i.* += 1;
    return args[i.*];
}

/// The values after an option up to the next option (`nargs="+"`).
fn values(cli: *Cli, args: []const [:0]const u8, i: *usize, name: []const u8) ![]const []const u8 {
    const start = i.* + 1;
    while (i.* + 1 < args.len and !isOption(args[i.* + 1])) i.* += 1;
    if (i.* + 1 == start) return cli.fail("{s} needs at least one value", .{name});
    const out: []const []const u8 = @ptrCast(args[start .. i.* + 1]);
    return out;
}

/// An option name (a negative number is a value).
fn isOption(a: []const u8) bool {
    if (a.len < 2 or a[0] != '-') return false;
    return !(std.ascii.isDigit(a[1]) or a[1] == '.');
}

fn parseUsize(cli: *Cli, text: []const u8, name: []const u8, min: usize, max: usize) !usize {
    const v = std.fmt.parseInt(usize, text, 10) catch return cli.fail("{s}: '{s}' is not a whole number", .{ name, text });
    if (v < min or v > max) return cli.fail("{s} must be {d} to {d} (got {d})", .{ name, min, max, v });
    return v;
}

fn parseF64(cli: *Cli, text: []const u8, name: []const u8) !f64 {
    const v = std.fmt.parseFloat(f64, text) catch return cli.fail("{s}: '{s}' is not a number", .{ name, text });
    if (!std.math.isFinite(v)) return cli.fail("{s} must be finite", .{name});
    return v;
}

fn parseArgs(cli: *Cli, args: []const [:0]const u8, o: *Options) !bool {
    const arena = cli.init.arena.allocator();
    var i: usize = 0;
    var hidden_given: ?[]const usize = null;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (eqlAny(a, &.{ "-h", "--help" })) {
            try cli.stdout.writeAll(usage);
            return true;
        } else if (eqlAny(a, &.{ "-i", "--data-path" })) {
            const v = try values(cli, args, &i, a);
            if (v.len > 1) return cli.fail("--data-path: several data files (separate validation or test files) are not supported", .{});
            o.data_path = v[0];
        } else if (eqlAny(a, &.{ "-o", "--output-dir", "--save-dir" })) {
            o.output_dir = try value(cli, args, &i, a);
        } else if (eqlAny(a, &.{ "-s", "--smiles-columns" })) {
            const v = try values(cli, args, &i, a);
            if (v.len > 1) return cli.fail("several SMILES columns (multicomponent models) are not supported", .{});
            o.smiles_column = v[0];
        } else if (eqlAny(a, &.{"--target-columns"})) {
            o.target_columns = try values(cli, args, &i, a);
        } else if (eqlAny(a, &.{"--ignore-columns"})) {
            o.ignore_columns = try values(cli, args, &i, a);
        } else if (eqlAny(a, &.{"--no-header-row"})) {
            o.no_header = true;
        } else if (eqlAny(a, &.{ "-w", "--weight-column" })) {
            o.weight_column = try value(cli, args, &i, a);
        } else if (eqlAny(a, &.{"--task-weights"})) {
            const v = try values(cli, args, &i, a);
            const w = try arena.alloc(f64, v.len);
            for (w, v) |*x, t| x.* = try parseF64(cli, t, a);
            o.task_weights = w;
        } else if (eqlAny(a, &.{"--multi-hot-atom-featurizer-mode"})) {
            const v = try value(cli, args, &i, a);
            o.atom_mode = featurize.AtomMode.parse(v) orelse return cli.fail("unknown atom featurizer mode '{s}' (V1, V2, ORGANIC, RIGR)", .{v});
            o.set_atom_mode = true;
        } else if (eqlAny(a, &.{"--keep-h"})) {
            o.mol.keep_h = true;
        } else if (eqlAny(a, &.{"--ignore-stereo"})) {
            o.mol.ignore_stereo = true;
        } else if (eqlAny(a, &.{"--task-type"})) {
            const v = try value(cli, args, &i, a);
            o.task = std.meta.stringToEnum(net.Task, v) orelse
                return cli.fail("--task-type {s} is not supported (regression, classification, multiclass)", .{v});
        } else if (eqlAny(a, &.{ "-l", "--loss-function" })) {
            const v = try value(cli, args, &i, a);
            if (!eqlAny(v, &.{ "mse", "bce", "ce" })) return cli.fail("--loss-function {s} is not supported (only each task's default: mse, bce, ce)", .{v});
            o.loss_function = v;
        } else if (eqlAny(a, &.{"--multiclass-num-classes"})) {
            o.n_classes = try parseUsize(cli, try value(cli, args, &i, a), a, 2, 64);
        } else if (eqlAny(a, &.{ "--metrics", "--metric" })) {
            const v = try values(cli, args, &i, a);
            const ms = try arena.alloc(Metric, v.len);
            for (ms, v) |*m, t| m.* = Metric.parse(t) orelse return cli.fail("--metrics {s} is not supported (mse, mae, rmse, r2, roc, prc, accuracy, f1, binary-mcc, multiclass-mcc)", .{t});
            o.metrics = ms;
        } else if (eqlAny(a, &.{"--tracking-metric"})) {
            o.tracking = try value(cli, args, &i, a);
        } else if (eqlAny(a, &.{"--show-individual-scores"})) {
            o.show_individual = true;
        } else if (eqlAny(a, &.{ "--split", "--split-type" })) {
            const v = try value(cli, args, &i, a);
            var lower: [32]u8 = undefined;
            if (v.len > lower.len) return cli.fail("--split {s} is not supported", .{v});
            const l = std.ascii.lowerString(&lower, v);
            if (std.mem.eql(u8, l, "random")) {
                o.split_type = .random;
            } else if (std.mem.eql(u8, l, "scaffold_balanced")) {
                o.split_type = .scaffold_balanced;
            } else return cli.fail("--split {s} is not supported (random, scaffold_balanced)", .{v});
        } else if (eqlAny(a, &.{"--split-sizes"})) {
            const v = try values(cli, args, &i, a);
            if (v.len != 3) return cli.fail("--split-sizes takes three values", .{});
            for (&o.split_sizes, v) |*x, t| {
                x.* = try parseF64(cli, t, a);
                if (x.* < 0) return cli.fail("--split-sizes must not be negative", .{});
            }
        } else if (eqlAny(a, &.{"--splits-column"})) {
            o.splits_column = try value(cli, args, &i, a);
        } else if (eqlAny(a, &.{"--splits-file"})) {
            o.splits_file = try value(cli, args, &i, a);
        } else if (eqlAny(a, &.{"--data-seed"})) {
            o.data_seed = try parseUsize(cli, try value(cli, args, &i, a), a, 0, std.math.maxInt(u32));
        } else if (eqlAny(a, &.{"--num-replicates"})) {
            o.num_replicates = try parseUsize(cli, try value(cli, args, &i, a), a, 1, 10000);
        } else if (eqlAny(a, &.{"--mp-type"})) {
            const v = try value(cli, args, &i, a);
            o.mp_type = std.meta.stringToEnum(net.MpType, v) orelse
                return cli.fail("--mp-type {s} is not supported (dmpnn, jk_dmpnn, vn_dmpnn, modern_dmpnn, modern_novn)", .{v});
            o.set_mp_type = true;
        } else if (eqlAny(a, &.{"--from-foundation"})) {
            o.from_foundation = try value(cli, args, &i, a);
        } else if (eqlAny(a, &.{"--message-hidden-dim"})) {
            const v = try values(cli, args, &i, a);
            if (v.len > 1) return cli.fail("--message-hidden-dim: one value (multicomponent models are not supported)", .{});
            o.d_h = try parseUsize(cli, v[0], a, 1, 1 << 16);
            o.set_d_h = true;
        } else if (eqlAny(a, &.{"--depth"})) {
            const v = try values(cli, args, &i, a);
            if (v.len > 1) return cli.fail("--depth: one value (multicomponent models are not supported)", .{});
            o.depth = try parseUsize(cli, v[0], a, 1, 100);
            o.set_depth = true;
        } else if (eqlAny(a, &.{"--message-bias"})) {
            o.message_bias = true;
            o.set_message_bias = true;
        } else if (eqlAny(a, &.{"--undirected"})) {
            o.undirected = true;
            o.set_undirected = true;
        } else if (eqlAny(a, &.{"--dropout"})) {
            o.dropout = try parseF64(cli, try value(cli, args, &i, a), a);
            if (o.dropout < 0 or o.dropout >= 1) return cli.fail("--dropout must be in [0, 1)", .{});
        } else if (eqlAny(a, &.{"--batch-norm"})) {
            o.batch_norm = true;
        } else if (eqlAny(a, &.{ "--aggregation", "--agg" })) {
            const v = try value(cli, args, &i, a);
            o.aggregation = std.meta.stringToEnum(net.Aggregation, v) orelse
                return cli.fail("--aggregation {s} is not supported (mean, sum, norm, mean_sum, pna_sum, pna_log, pna_dual, pna_dual_smooth, pna_dual_balanced, gated_attn_sum, gem_sum)", .{v});
            o.set_aggregation = true;
        } else if (eqlAny(a, &.{"--aggregation-norm"})) {
            o.aggregation_norm = try parseF64(cli, try value(cli, args, &i, a), a);
            if (o.aggregation_norm == 0) return cli.fail("--aggregation-norm must not be 0", .{});
        } else if (eqlAny(a, &.{"--activation"})) {
            const v = try value(cli, args, &i, a);
            var up: [32]u8 = undefined;
            if (v.len > up.len) return cli.fail("--activation {s} is not supported", .{v});
            const u = std.ascii.upperString(&up, v);
            o.activation = if (std.mem.eql(u8, u, "RELU"))
                .relu
            else if (std.mem.eql(u8, u, "LEAKYRELU"))
                .{ .leaky_relu = 0.01 }
            else if (std.mem.eql(u8, u, "ELU"))
                .{ .elu = 1.0 }
            else if (std.mem.eql(u8, u, "TANH"))
                .tanh
            else if (std.mem.eql(u8, u, "PRELU"))
                .prelu
            else if (std.mem.eql(u8, u, "SILU"))
                .silu
            else if (std.mem.eql(u8, u, "GELU"))
                .gelu
            else
                return cli.fail("--activation {s} is not supported (RELU, LEAKYRELU, ELU, TANH, PRELU, SILU, GELU)", .{v});
            o.activation_name = try arena.dupe(u8, u);
            o.set_activation = true;
        } else if (eqlAny(a, &.{"--ffn-hidden-dim"})) {
            const v = try values(cli, args, &i, a);
            const h = try arena.alloc(usize, v.len);
            for (h, v) |*x, t| x.* = try parseUsize(cli, t, a, 1, 1 << 16);
            hidden_given = h;
        } else if (eqlAny(a, &.{"--ffn-num-layers"})) {
            o.ffn_layers = try parseUsize(cli, try value(cli, args, &i, a), a, 0, 100);
        } else if (eqlAny(a, &.{"--epochs"})) {
            const v = try value(cli, args, &i, a);
            if (std.mem.eql(u8, v, "-1")) return cli.fail("--epochs -1 (train until early stopping) is not supported", .{});
            o.epochs = try parseUsize(cli, v, a, 1, 1 << 20);
        } else if (eqlAny(a, &.{"--warmup-epochs"})) {
            o.warmup_epochs = try parseUsize(cli, try value(cli, args, &i, a), a, 0, 1 << 20);
        } else if (eqlAny(a, &.{"--init-lr"})) {
            o.init_lr = try parseF64(cli, try value(cli, args, &i, a), a);
        } else if (eqlAny(a, &.{"--max-lr"})) {
            o.max_lr = try parseF64(cli, try value(cli, args, &i, a), a);
        } else if (eqlAny(a, &.{"--final-lr"})) {
            o.final_lr = try parseF64(cli, try value(cli, args, &i, a), a);
        } else if (eqlAny(a, &.{ "-b", "--batch-size" })) {
            o.batch_size = try parseUsize(cli, try value(cli, args, &i, a), a, 1, 1 << 16);
        } else if (eqlAny(a, &.{"--patience"})) {
            o.patience = try parseUsize(cli, try value(cli, args, &i, a), a, 0, 1 << 20);
        } else if (eqlAny(a, &.{"--min-delta"})) {
            o.min_delta = try parseF64(cli, try value(cli, args, &i, a), a);
        } else if (eqlAny(a, &.{"--grad-clip"})) {
            const c = try parseF64(cli, try value(cli, args, &i, a), a);
            if (c <= 0) return cli.fail("--grad-clip must be positive", .{});
            o.grad_clip = c;
        } else if (eqlAny(a, &.{"--ensemble-size"})) {
            o.ensemble_size = try parseUsize(cli, try value(cli, args, &i, a), a, 1, 1000);
        } else if (eqlAny(a, &.{"--pytorch-seed"})) {
            o.pytorch_seed = try parseUsize(cli, try value(cli, args, &i, a), a, 0, std.math.maxInt(u63));
        } else if (eqlAny(a, &.{ "-t", "--threads" })) {
            const v = try value(cli, args, &i, a);
            o.threads = std.fmt.parseInt(usize, v, 10) catch
                return cli.fail("bad thread count '{s}' (zprop's -t is --threads; chemprop's -t is --task-type here)", .{v});
        } else if (eqlAny(a, &.{"-q"})) {
            o.quiet = true;
        } else if (eqlAny(a, &.{"--timing"})) {
            o.timing = true;
        } else if (eqlAny(a, &.{"--profile"})) {
            o.profile = true;
        } else if (eqlAny(a, &.{"--save-smiles-splits"})) {
            o.save_smiles_splits = true;
        } else if (eqlAny(a, &.{"--trace"})) {
            o.trace = true;
        } else if (eqlAny(a, &.{"--perturb-init"})) {
            o.perturb_init = try parseUsize(cli, try value(cli, args, &i, a), a, 0, std.math.maxInt(u32));
        } else if (eqlAny(a, &.{ "--remove-checkpoints", "--no-cache" })) {
            // No effect: zprop writes no checkpoints and always keeps
            // the featurized molecules.
        } else if (eqlAny(a, &.{"--accelerator"})) {
            o.accelerator = try main.parseAccelerator(cli, try value(cli, args, &i, a));
        } else if (eqlAny(a, &.{"--devices"})) {
            try main.checkDevices(cli, try value(cli, args, &i, a));
        } else if (eqlAny(a, &.{"--precision"})) {
            o.precision = try main.parsePrecision(cli, try value(cli, args, &i, a));
        } else if (eqlAny(a, &.{ "-n", "--num-workers" })) {
            _ = try value(cli, args, &i, a);
        } else if (eqlAny(a, &refused)) {
            return cli.fail("{s} is not supported by zprop train", .{a});
        } else {
            return cli.fail("unknown option '{s}' (see zprop train --help)", .{a});
        }
    }
    if (o.data_path == null) return cli.fail("missing -i/--data-path", .{});
    // chemprop's `_process_ffn_hidden_dims`.
    if (hidden_given) |h| {
        if (h.len == 1) {
            const all = try arena.alloc(usize, o.ffn_layers);
            @memset(all, h[0]);
            o.ffn_hidden = all;
        } else {
            if (h.len != o.ffn_layers) return cli.fail("--ffn-hidden-dim has {d} values but --ffn-num-layers={d}; pass --ffn-num-layers {d}", .{ h.len, o.ffn_layers, h.len });
            o.ffn_hidden = h;
        }
    } else {
        const all = try arena.alloc(usize, o.ffn_layers);
        @memset(all, 300);
        o.ffn_hidden = all;
    }
    if (o.loss_function) |l| {
        const want: []const u8 = switch (o.task) {
            .regression => "mse",
            .classification => "bce",
            .multiclass => "ce",
        };
        if (!std.mem.eql(u8, l, want)) return cli.fail("--loss-function {s} with --task-type {t} is not supported (only {s})", .{ l, o.task, want });
    }
    if (o.epochs <= o.warmup_epochs) return cli.fail("--epochs ({d}) must be larger than --warmup-epochs ({d})", .{ o.epochs, o.warmup_epochs });
    if (o.splits_column != null and o.splits_file != null) return cli.fail("--splits-column and --splits-file cannot be combined", .{});
    if (o.init_lr <= 0 or o.max_lr <= 0 or o.final_lr <= 0) return cli.fail("learning rates must be positive", .{});
    if (o.accelerator == .cpu and o.precision != .fp32) return cli.fail("--precision {t} requires a CUDA GPU (--accelerator cuda)", .{o.precision});
    return false;
}

// --- data ----------------------------------------------------------------------

/// pandas' default missing-value strings.
const na_values = [_][]const u8{ "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null" };

const NumberError = error{ NotANumber, Infinite };

/// A target or weight cell as pandas reads it: a missing-value string
/// gives NaN; otherwise a decimal number (f64, then f32 as chemprop's
/// `to_numpy(np.single)`); True/False as 1/0.
fn parseCell(text_raw: []const u8) NumberError!f32 {
    const text = std.mem.trim(u8, text_raw, " \t");
    for (na_values) |na| if (std.mem.eql(u8, text, na)) return std.math.nan(f32);
    if (eqlAny(text, &.{ "True", "TRUE", "true" })) return 1;
    if (eqlAny(text, &.{ "False", "FALSE", "false" })) return 0;
    for (text) |c| if (!(std.ascii.isDigit(c) or c == '.' or c == 'e' or c == 'E' or c == '+' or c == '-')) {
        if (eqlAny(text, &.{ "inf", "-inf", "+inf", "Inf", "-Inf", "Infinity", "-Infinity", "INF" })) return error.Infinite;
        return error.NotANumber;
    };
    const v = std.fmt.parseFloat(f64, text) catch return error.NotANumber;
    if (!std.math.isFinite(v)) return error.Infinite;
    const f: f32 = @floatCast(v);
    if (!std.math.isFinite(f)) return error.Infinite;
    return f;
}

const Table = struct {
    header: []const []const u8,
    rows: []const []const []const u8,
    smiles_col: usize,
    smiles_name: []const u8,
    target_cols: []usize,
    target_names: []const []const u8,
    weight_col: ?usize,
    splits_col: ?usize,
};

fn readTable(cli: *Cli, o: *const Options) !Table {
    const arena = cli.init.arena.allocator();
    const path = o.data_path.?;
    if (!std.mem.endsWith(u8, path, ".csv")) return cli.fail("input data must be a CSV file (got '{s}')", .{path});
    const text = Io.Dir.cwd().readFileAlloc(cli.init.io, path, arena, .unlimited) catch |err|
        return cli.fail("cannot read '{s}': {t}", .{ path, err });
    const table = csv.parse(arena, text) catch |err| return cli.fail("cannot read '{s}' as CSV: {t}", .{ path, err });
    // pandas skips blank lines.
    var kept: std.ArrayList([]const []const u8) = .empty;
    for (table.rows) |r| {
        if (r.len == 1 and std.mem.trim(u8, r[0], " \t").len == 0) continue;
        try kept.append(arena, r);
    }
    var rows: []const []const []const u8 = kept.items;
    var header: []const []const u8 = undefined;
    if (o.no_header) {
        if (rows.len == 0) return cli.fail("'{s}' is empty", .{path});
        // pandas numbers the columns 0, 1, ...
        var width: usize = 0;
        for (rows) |r| width = @max(width, r.len);
        const h = try arena.alloc([]const u8, width);
        for (h, 0..) |*x, k| x.* = try std.fmt.allocPrint(arena, "{d}", .{k});
        header = h;
    } else {
        if (rows.len < 2) return cli.fail("'{s}' has no data rows", .{path});
        header = rows[0];
        rows = rows[1..];
    }
    for (header, 0..) |h, k| for (header[0..k]) |h2| {
        if (std.mem.eql(u8, h, h2)) return cli.fail("'{s}': the column name '{s}' appears twice", .{ path, h });
    };
    for (rows, 0..) |r, i| if (r.len != header.len)
        return cli.fail("'{s}' row {d}: {d} fields, the header has {d}", .{ path, i + 1, r.len, header.len });
    const find = struct {
        fn f(c: *Cli, hdr: []const []const u8, name: []const u8, what: []const u8, p: []const u8) !usize {
            for (hdr, 0..) |h, k| if (std.mem.eql(u8, h, name)) return k;
            return c.fail("{s}: no column '{s}' in '{s}'", .{ what, name, p });
        }
    }.f;
    const smiles_col = if (o.smiles_column) |n| try find(cli, header, n, "--smiles-columns", path) else 0;
    const weight_col = if (o.weight_column) |n| try find(cli, header, n, "--weight-column", path) else null;
    const splits_col = if (o.splits_column) |n| try find(cli, header, n, "--splits-column", path) else null;
    for (o.ignore_columns) |n| _ = try find(cli, header, n, "--ignore-columns", path);
    var targets: std.ArrayList(usize) = .empty;
    if (o.target_columns) |names| {
        for (names) |n| try targets.append(arena, try find(cli, header, n, "--target-columns", path));
    } else {
        for (header, 0..) |h, k| {
            if (k == smiles_col or k == weight_col or k == splits_col) continue;
            if (eqlAny(h, o.ignore_columns)) continue;
            try targets.append(arena, k);
        }
    }
    if (targets.items.len == 0) return cli.fail("'{s}': no target columns", .{path});
    const names = try arena.alloc([]const u8, targets.items.len);
    for (names, targets.items, 0..) |*n, k, t| {
        // chemprop names the targets of a file without header pred_0, ...
        n.* = if (o.no_header) try std.fmt.allocPrint(arena, "pred_{d}", .{t}) else header[k];
    }
    return .{
        .header = header,
        .rows = rows,
        .smiles_col = smiles_col,
        .smiles_name = if (o.no_header) "SMILES" else header[smiles_col],
        .target_cols = targets.items,
        .target_names = names,
        .weight_col = weight_col,
        .splits_col = splits_col,
    };
}

fn readTargets(cli: *Cli, o: *const Options, tbl: *const Table) !struct { y: []f32, w: []f32 } {
    const arena = cli.init.arena.allocator();
    const n = tbl.rows.len;
    const t = tbl.target_cols.len;
    const y = try arena.alloc(f32, n * t);
    const w = try arena.alloc(f32, n);
    for (tbl.rows, 0..) |r, i| {
        for (tbl.target_cols, 0..) |c, k| {
            const v = parseCell(r[c]) catch |err| return cli.fail("row {d}, column '{s}': {s} target '{s}'", .{ i + 1, tbl.target_names[k], if (err == error.Infinite) "infinite" else "non-numeric", r[c] });
            switch (o.task) {
                .regression => {},
                .classification => if (!std.math.isNan(v) and v != 0 and v != 1)
                    return cli.fail("row {d}, column '{s}': classification targets must be 0 or 1 (got '{s}')", .{ i + 1, tbl.target_names[k], r[c] }),
                .multiclass => if (!std.math.isNan(v) and (v < 0 or v >= @as(f32, @floatFromInt(o.n_classes)) or @floor(v) != v))
                    return cli.fail("row {d}, column '{s}': multiclass targets must be class numbers 0 to {d} (got '{s}')", .{ i + 1, tbl.target_names[k], o.n_classes - 1, r[c] }),
            }
            y[i * t + k] = v;
        }
        w[i] = 1;
        if (tbl.weight_col) |c| {
            const v = parseCell(r[c]) catch return cli.fail("row {d}: weight '{s}' is not a finite number", .{ i + 1, r[c] });
            if (std.math.isNan(v)) return cli.fail("row {d}: the weight is missing", .{i + 1});
            if (v < 0) return cli.fail("row {d}: negative weight {d}", .{ i + 1, v });
            w[i] = v;
        }
    }
    return .{ .y = y, .w = w };
}

fn featurizeRows(cli: *Cli, o: *const Options, tbl: *const Table) ![]featurize.MolGraph {
    const gpa = cli.init.gpa;
    const arena = cli.init.arena.allocator();
    const n = tbl.rows.len;
    const smiles = try arena.alloc([]const u8, n);
    for (smiles, tbl.rows) |*s, r| s.* = std.mem.trim(u8, r[tbl.smiles_col], " \t");
    var pool = try zchem.parallel.Pool.init(gpa, cli.init.io, @min(o.threads, std.Thread.getCpuCount() catch 1));
    defer pool.deinit();
    const f = try main.featurizeAll(gpa, &pool, smiles, o.atom_mode, o.mol, arena);
    for (f.errors, 0..) |e, i| if (e) |msg| {
        main.freeGraphs(gpa, f);
        return cli.fail("row {d}: cannot read SMILES '{s}': {s}", .{ i + 1, smiles[i], msg });
    };
    const graphs = try arena.alloc(featurize.MolGraph, n);
    for (graphs, f.graphs) |*g, x| g.* = x.?;
    return graphs;
}

/// Murcko scaffold keys (`MurckoScaffoldSmiles(includeChirality=False)`:
/// canonical SMILES of the scaffold without stereo or isotopes, atom maps
/// cleared) as group numbers by first appearance.
fn scaffoldGroups(cli: *Cli, tbl: *const Table) ![]u32 {
    const gpa = cli.init.gpa;
    const arena = cli.init.arena.allocator();
    var map: std.StringHashMapUnmanaged(u32) = .empty;
    const groups = try arena.alloc(u32, tbl.rows.len);
    for (tbl.rows, groups, 0..) |r, *g, i| {
        const text = std.mem.trim(u8, r[tbl.smiles_col], " \t");
        const key = scaffoldKey(gpa, arena, text) catch |err| return cli.fail("row {d}: no scaffold for '{s}': {t}", .{ i + 1, text, err });
        const gop = try map.getOrPut(arena, key);
        if (!gop.found_existing) gop.value_ptr.* = @intCast(map.count() - 1);
        g.* = gop.value_ptr.*;
    }
    return groups;
}

fn scaffoldKey(gpa: Allocator, arena: Allocator, smiles: []const u8) ![]const u8 {
    const parts = zchem.cxsmiles.split(smiles);
    var mol = try zchem.parseSmiles(gpa, parts.smiles, .{ .smiles_dialect = .rdkit });
    defer mol.deinit();
    try zchem.standardize.clearAtomMaps(gpa, &mol);
    var sc = try zchem.scaffold.murckoScaffold(gpa, &mol);
    defer sc.deinit();
    if (sc.numAtoms() == 0) return "";
    try zchem.standardize.removeStereo(&sc);
    try zchem.standardize.removeIsotopes(gpa, &sc);
    const text = try zchem.writeSmiles(gpa, &sc, .{ .isomeric = false });
    defer gpa.free(text);
    return arena.dupe(u8, text);
}

const ReplicateSets = struct { train: []u32, val: []u32, @"test": []u32 };

fn makeSplits(cli: *Cli, o: *Options, tbl: *const Table) ![]ReplicateSets {
    const gpa = cli.init.gpa;
    const arena = cli.init.arena.allocator();
    const n = tbl.rows.len;
    if (tbl.splits_col) |c| {
        var sets: [3]std.ArrayList(u32) = .{ .empty, .empty, .empty };
        for (tbl.rows, 0..) |r, i| {
            var lower: [8]u8 = undefined;
            const v = r[c];
            if (v.len > lower.len) continue;
            const l = std.ascii.lowerString(&lower, v);
            const which: ?usize = if (std.mem.eql(u8, l, "train")) 0 else if (std.mem.eql(u8, l, "val")) 1 else if (std.mem.eql(u8, l, "test")) 2 else null;
            if (which) |k| try sets[k].append(arena, @intCast(i));
        }
        if (o.num_replicates > 1) return cli.fail("--splits-column gives one split; --num-replicates must be 1", .{});
        const out = try arena.alloc(ReplicateSets, 1);
        out[0] = .{ .train = sets[0].items, .val = sets[1].items, .@"test" = sets[2].items };
        return out;
    }
    if (o.splits_file) |path| return readSplitsFile(cli, o, path, n);
    const groups = if (o.split_type == .scaffold_balanced) try scaffoldGroups(cli, tbl) else &[_]u32{};
    const out = try arena.alloc(ReplicateSets, o.num_replicates);
    for (out, 0..) |*rs, r| {
        const seed = o.data_seed + r;
        if (seed > std.math.maxInt(u32)) return cli.fail("--data-seed + replicate exceeds 2^32 - 1", .{});
        var s = (if (o.split_type == .random)
            split.random(gpa, n, o.split_sizes, @intCast(seed))
        else
            split.scaffoldBalanced(gpa, groups, o.split_sizes, @intCast(seed))) catch |err| switch (err) {
            error.InvalidSizes => return cli.fail("--split-sizes {d} {d} {d} are not valid (astartes)", .{ o.split_sizes[0], o.split_sizes[1], o.split_sizes[2] }),
            error.EmptySet => return cli.fail("the split of {d} rows with sizes {d} {d} {d} leaves a set empty", .{ n, o.split_sizes[0], o.split_sizes[1], o.split_sizes[2] }),
            else => |e| return e,
        };
        defer s.deinit(gpa);
        rs.* = .{ .train = try arena.dupe(u32, s.train), .val = try arena.dupe(u32, s.val), .@"test" = try arena.dupe(u32, s.@"test") };
    }
    return out;
}

fn readSplitsFile(cli: *Cli, o: *Options, path: []const u8, n: usize) ![]ReplicateSets {
    const arena = cli.init.arena.allocator();
    const text = Io.Dir.cwd().readFileAlloc(cli.init.io, path, arena, .limited(1 << 30)) catch |err|
        return cli.fail("cannot read '{s}': {t}", .{ path, err });
    const parsed = std.json.parseFromSliceLeaky(std.json.Value, arena, text, .{}) catch
        return cli.fail("'{s}' is not valid JSON", .{path});
    if (parsed != .array or parsed.array.items.len == 0) return cli.fail("'{s}': expected a non-empty list of objects", .{path});
    const out = try arena.alloc(ReplicateSets, parsed.array.items.len);
    for (parsed.array.items, out, 0..) |item, *rs, r| {
        if (item != .object) return cli.fail("'{s}': entry {d} is not an object", .{ path, r });
        var sets: [3][]u32 = .{ &.{}, &.{}, &.{} };
        for ([_][]const u8{ "train", "val", "test" }, 0..) |key, k| {
            const v = item.object.get(key) orelse {
                if (k == 0) return cli.fail("'{s}': entry {d} has no 'train'", .{ path, r });
                continue;
            };
            var list: std.ArrayList(u32) = .empty;
            switch (v) {
                .array => |arr| for (arr.items) |x| {
                    if (x != .integer or x.integer < 0) return cli.fail("'{s}': entry {d} '{s}' has a value that is not a row index", .{ path, r, key });
                    try list.append(arena, std.math.cast(u32, x.integer) orelse return cli.fail("'{s}': index too large", .{path}));
                },
                .string => |s| list = split.parseIndexText(arena, s) catch
                    return cli.fail("'{s}': entry {d} '{s}': cannot read '{s}'", .{ path, r, key, s }),
                else => return cli.fail("'{s}': entry {d} '{s}' is not a list or a string", .{ path, r, key }),
            }
            for (list.items) |x| if (x >= n) return cli.fail("'{s}': entry {d} '{s}' has row {d}, the data have {d} rows", .{ path, r, key, x, n });
            sets[k] = list.items;
        }
        rs.* = .{ .train = sets[0], .val = sets[1], .@"test" = sets[2] };
    }
    o.num_replicates = out.len;
    return out;
}

// --- output --------------------------------------------------------------------

fn writeSplitsJson(cli: *Cli, dir: []const u8, sets: []const ReplicateSets) !void {
    var out: main.OutputFile = .{};
    try out.create(cli, try std.fs.path.join(cli.init.arena.allocator(), &.{ dir, "splits.json" }));
    errdefer out.abort();
    const w = &out.writer.interface;
    try w.writeByte('[');
    for (sets, 0..) |s, r| {
        if (r > 0) try w.writeAll(", ");
        try w.writeByte('{');
        for ([_][]const u32{ s.train, s.val, s.@"test" }, [_][]const u8{ "train", "val", "test" }, 0..) |list, key, k| {
            if (k > 0) try w.writeAll(", ");
            try w.print("\"{s}\": [", .{key});
            for (list, 0..) |x, i| {
                if (i > 0) try w.writeAll(", ");
                try w.print("{d}", .{x});
            }
            try w.writeByte(']');
        }
        try w.writeByte('}');
    }
    try w.writeByte(']');
    try out.finish(cli);
}

fn writeConfig(cli: *Cli, dir: []const u8, o: *const Options, seed: u64, seed_drawn: bool, tbl: *const Table) !void {
    var out: main.OutputFile = .{};
    try out.create(cli, try std.fs.path.join(cli.init.arena.allocator(), &.{ dir, "config.toml" }));
    errdefer out.abort();
    const w = &out.writer.interface;
    try w.print("# zprop train\ndata-path = [\"{s}\"]\n", .{o.data_path.?});
    try w.print("smiles-columns = [\"{s}\"]\ntarget-columns = [", .{tbl.smiles_name});
    for (tbl.target_names, 0..) |n, k| try w.print("{s}\"{s}\"", .{ if (k > 0) ", " else "", n });
    try w.writeAll("]\n");
    if (o.weight_column) |c| try w.print("weight-column = \"{s}\"\n", .{c});
    if (o.task_weights) |tw| {
        try w.writeAll("task-weights = [");
        for (tw, 0..) |x, k| try w.print("{s}{d}", .{ if (k > 0) ", " else "", x });
        try w.writeAll("]\n");
    }
    try w.print("task-type = \"{t}\"\n", .{o.task});
    if (o.task == .multiclass) try w.print("multiclass-num-classes = {d}\n", .{o.n_classes});
    try w.print("multi-hot-atom-featurizer-mode = \"{t}\"\nkeep-h = {}\nignore-stereo = {}\n", .{ o.atom_mode, o.mol.keep_h, o.mol.ignore_stereo });
    try w.print("mp-type = \"{t}\"\n", .{o.mp_type});
    if (o.from_foundation) |ff| try w.print("from-foundation = \"{s}\"\n", .{ff});
    try w.print("message-hidden-dim = [{d}]\ndepth = [{d}]\nmessage-bias = {}\nundirected = {}\ndropout = {d}\n", .{ o.d_h, o.depth, o.message_bias, o.undirected, o.dropout });
    try w.print("activation = \"{s}\"\naggregation = \"{t}\"\naggregation-norm = {d}\nbatch-norm = {}\n", .{ o.activation_name, o.aggregation, o.aggregation_norm, o.batch_norm });
    try w.writeAll("ffn-hidden-dim = [");
    for (o.ffn_hidden, 0..) |x, k| try w.print("{s}{d}", .{ if (k > 0) ", " else "", x });
    try w.print("]\nffn-num-layers = {d}\n", .{o.ffn_layers});
    try w.print("epochs = {d}\nwarmup-epochs = {d}\ninit-lr = {d}\nmax-lr = {d}\nfinal-lr = {d}\nbatch-size = {d}\n", .{ o.epochs, o.warmup_epochs, o.init_lr, o.max_lr, o.final_lr, o.batch_size });
    if (o.patience) |p| try w.print("patience = {d}\n", .{p});
    try w.print("min-delta = {d}\n", .{o.min_delta});
    if (o.grad_clip) |c| try w.print("grad-clip = {d}\n", .{c});
    try w.print("ensemble-size = {d}\nnum-replicates = {d}\n", .{ o.ensemble_size, o.num_replicates });
    try w.print("split = \"{t}\"\nsplit-sizes = [{d}, {d}, {d}]\n", .{ o.split_type, o.split_sizes[0], o.split_sizes[1], o.split_sizes[2] });
    if (o.splits_column) |c| try w.print("splits-column = \"{s}\"\n", .{c});
    if (o.splits_file) |c| try w.print("splits-file = \"{s}\"\n", .{c});
    try w.print("data-seed = {d}\npytorch-seed = {d}\n", .{ o.data_seed, seed });
    if (seed_drawn) try w.writeAll("# pytorch-seed was not given; zprop drew it\n");
    if (o.metrics) |ms| {
        try w.writeAll("metrics = [");
        for (ms, 0..) |m, k| try w.print("{s}\"{s}\"", .{ if (k > 0) ", " else "", m.name() });
        try w.writeAll("]\n");
    }
    try w.print("tracking-metric = \"{s}\"\n", .{o.tracking orelse "val_loss"});
    try out.finish(cli);
}

fn writeMetricsCsv(cli: *Cli, dir: []const u8, metrics: []const Metric, res: *const train.ModelResult) !void {
    var out: main.OutputFile = .{};
    try out.create(cli, try std.fs.path.join(cli.init.arena.allocator(), &.{ dir, "metrics.csv" }));
    errdefer out.abort();
    const w = &out.writer.interface;
    try w.writeAll("epoch,step,train_loss_epoch,val_loss");
    for (metrics) |m| try w.print(",val/{s}", .{m.name()});
    try w.writeAll(",lr\n");
    for (res.epochs) |row| {
        try w.print("{d},{d},", .{ row.epoch, row.step });
        try writeNum(w, row.train_loss);
        try w.writeByte(',');
        if (row.val_loss) |v| try writeNum(w, v);
        for (row.metrics) |v| {
            try w.writeByte(',');
            if (row.val_loss != null) try writeNum(w, v);
        }
        try w.writeByte(',');
        try writeNum(w, row.lr);
        try w.writeByte('\n');
    }
    try out.finish(cli);
}

/// chemprop's `save_smiles_splits`: the SMILES of each set as given, one
/// column headed by the `-s` name (by `0` without `-s`: chemprop passes no
/// column name to pandas then); the validation and test files only when
/// the set is not empty.
fn writeSmilesSplits(cli: *Cli, dir: []const u8, o: *const Options, tbl: *const Table, s: ReplicateSets) !void {
    const arena = cli.init.arena.allocator();
    for ([_][]const u32{ s.train, s.val, s.@"test" }, [_][]const u8{ "train", "val", "test" }, 0..) |rows, name, k| {
        if (k > 0 and rows.len == 0) continue;
        var out: main.OutputFile = .{};
        try out.create(cli, try std.fmt.allocPrint(arena, "{s}/{s}_smiles.csv", .{ dir, name }));
        errdefer out.abort();
        const w = &out.writer.interface;
        try csv.writeField(w, o.smiles_column orelse "0");
        try w.writeByte('\n');
        for (rows) |r| {
            try csv.writeField(w, tbl.rows[r][tbl.smiles_col]);
            try w.writeByte('\n');
        }
        try out.finish(cli);
    }
}

fn writeTrace(cli: *Cli, dir: []const u8, tr: *const train.Trace) !void {
    const arena = cli.init.arena.allocator();
    try main.writeFileAtomic(cli, try std.fs.path.join(arena, &.{ dir, "init.pt" }), tr.init_file);
    var out: main.OutputFile = .{};
    try out.create(cli, try std.fs.path.join(arena, &.{ dir, "trace.json" }));
    errdefer out.abort();
    const w = &out.writer.interface;
    try w.writeAll("{\"orders\": [");
    for (tr.orders.items, 0..) |o, e| {
        if (e > 0) try w.writeAll(", ");
        try w.writeByte('[');
        for (o, 0..) |x, i| try w.print("{s}{d}", .{ if (i > 0) ", " else "", x });
        try w.writeByte(']');
    }
    try w.writeAll("],\n\"lr\": [");
    for (tr.lr.items, 0..) |x, i| try w.print("{s}{e}", .{ if (i > 0) ", " else "", x });
    try w.writeAll("],\n\"loss\": [");
    for (tr.loss.items, 0..) |x, i| {
        if (i > 0) try w.writeAll(", ");
        if (std.math.isNan(x)) try w.writeAll("NaN") else try w.print("{e}", .{x});
    }
    try w.writeAll("],\n\"count\": [");
    for (tr.count.items, 0..) |x, i| try w.print("{s}{d}", .{ if (i > 0) ", " else "", x });
    try w.writeAll("]}\n");
    try out.finish(cli);
}

fn writeNum(w: *Io.Writer, x: f64) !void {
    if (std.math.isNan(x)) return w.writeAll("nan");
    try w.print("{e}", .{x});
}

fn writeTestPredictions(cli: *Cli, dir: []const u8, o: *const Options, tbl: *const Table, rows: []const u32, preds: []const f32) !void {
    var out: main.OutputFile = .{};
    try out.create(cli, try std.fs.path.join(cli.init.arena.allocator(), &.{ dir, "test_predictions.csv" }));
    errdefer out.abort();
    const w = &out.writer.interface;
    try csv.writeField(w, tbl.smiles_name);
    for (tbl.target_names) |n| {
        try w.writeByte(',');
        try csv.writeField(w, n);
    }
    const t = tbl.target_names.len;
    if (o.task == .multiclass) for (tbl.target_names) |n| {
        try w.writeByte(',');
        var buf: [1024]u8 = undefined;
        try csv.writeField(w, std.fmt.bufPrint(&buf, "{s}_prob", .{n}) catch n);
    };
    try w.writeByte('\n');
    const k = if (o.task == .multiclass) o.n_classes else 1;
    for (rows, 0..) |r, i| {
        try csv.writeField(w, tbl.rows[r][tbl.smiles_col]);
        const p = preds[i * t * k ..][0 .. t * k];
        if (o.task == .multiclass) {
            for (0..t) |j| try w.print(",{d}", .{std.mem.indexOfMax(f32, p[j * k ..][0..k])});
            for (0..t) |j| {
                try w.writeAll(",\"");
                for (p[j * k ..][0..k], 0..) |x, c| {
                    if (c > 0) try w.writeByte(',');
                    try main.writeSci6(w, x);
                }
                try w.writeByte('"');
            }
        } else {
            for (p) |x| {
                try w.writeByte(',');
                try main.writeFloat(w, x);
            }
        }
        try w.writeByte('\n');
    }
    try out.finish(cli);
}

fn utcStamp(io: Io, buf: []u8) []const u8 {
    const ns = Io.Timestamp.now(io, .real).nanoseconds;
    const secs: u64 = @intCast(@max(0, @divTrunc(ns, std.time.ns_per_s)));
    const es: std.time.epoch.EpochSeconds = .{ .secs = secs };
    const day = es.getEpochDay().calculateYearDay();
    const md = day.calculateMonthDay();
    const ds = es.getDaySeconds();
    return std.fmt.bufPrint(buf, "{d:0>4}-{d:0>2}-{d:0>2}T{d:0>2}-{d:0>2}-{d:0>2}", .{ day.year, md.month.numeric(), md.day_index + 1, ds.getHoursIntoDay(), ds.getMinutesIntoHour(), ds.getSecondsIntoMinute() }) catch "now";
}

fn validateAndInheritFoundation(cli: *Cli, o: *Options, fm: *const model_mod.Model) !void {
    if (fm.message_passing != .bond) return cli.fail("--from-foundation: atom message passing in checkpoint is not supported", .{});
    if (fm.V_scale != null or fm.E_scale != null) return cli.fail("--from-foundation: GraphTransform scaling in checkpoint is not supported", .{});
    if (o.set_atom_mode and o.atom_mode != fm.atom_mode)
        return cli.fail("--from-foundation: checkpoint uses {t} atom featurizer, conflicting with --multi-hot-atom-featurizer-mode {t}", .{ fm.atom_mode, o.atom_mode });
    o.atom_mode = fm.atom_mode;
    if (o.set_mp_type and o.mp_type != fm.mp_type)
        return cli.fail("--from-foundation: checkpoint has mp_type '{t}', conflicting with --mp-type '{t}'", .{ fm.mp_type, o.mp_type });
    o.mp_type = fm.mp_type;
    if (o.set_d_h and o.d_h != fm.d_h)
        return cli.fail("--from-foundation: checkpoint has message hidden dim {d}, conflicting with --message-hidden-dim {d}", .{ fm.d_h, o.d_h });
    o.d_h = fm.d_h;
    if (o.set_depth and o.depth != fm.depth)
        return cli.fail("--from-foundation: checkpoint has depth {d}, conflicting with --depth {d}", .{ fm.depth, o.depth });
    o.depth = fm.depth;
    if (o.set_undirected and o.undirected != fm.undirected)
        return cli.fail("--from-foundation: checkpoint has undirected={}, conflicting with --undirected", .{fm.undirected});
    o.undirected = fm.undirected;

    const is_modern = fm.mp_type == .modern_dmpnn or fm.mp_type == .modern_novn;
    if (!is_modern) {
        const bias_i = fm.W_i.bias != null;
        if (fm.depth > 1 and bias_i != (fm.W_h.bias != null))
            return cli.fail("--from-foundation: checkpoint W_i and W_h bias presence do not match", .{});
        if (o.set_message_bias and !bias_i)
            return cli.fail("--from-foundation: checkpoint has no message bias, conflicting with --message-bias", .{});
        o.message_bias = bias_i;
    } else {
        o.message_bias = true;
    }

    const fm_act: net.Activation = switch (fm.tau) {
        .relu => .relu,
        .leaky_relu => |s| .{ .leaky_relu = s },
        .elu => |a| if (@abs(a - 1.0) > 1e-6)
            return cli.fail("--from-foundation: ELU alpha={d} in checkpoint is not supported for training (only 1.0)", .{a})
        else
            .{ .elu = a },
        .tanh => .tanh,
        .prelu => |w| if (w.len != 1)
            return cli.fail("--from-foundation: per-column PReLU in checkpoint is not supported for training", .{})
        else
            .prelu,
        .silu => .silu,
        .gelu => .gelu,
        .selu => return cli.fail("--from-foundation: SELU activation in checkpoint is not supported for training", .{}),
    };
    const fm_act_name: []const u8 = switch (fm_act) {
        .relu => "RELU",
        .leaky_relu => "LEAKYRELU",
        .elu => "ELU",
        .tanh => "TANH",
        .prelu => "PRELU",
        .silu => "SILU",
        .gelu => "GELU",
    };
    if (o.set_activation and !std.mem.eql(u8, o.activation_name, fm_act_name))
        return cli.fail("--from-foundation: checkpoint uses {s}, conflicting with --activation {s}", .{ fm_act_name, o.activation_name });
    o.activation = fm_act;
    o.activation_name = fm_act_name;

    const fm_agg: net.Aggregation = switch (fm.agg) {
        .mean => .mean,
        .sum => .sum,
        .norm => .norm,
        .mean_sum => .mean_sum,
        .pna_sum => .pna_sum,
        .pna_log => .pna_log,
        .pna_dual => .pna_dual,
        .pna_dual_smooth => .pna_dual_smooth,
        .pna_dual_balanced => .pna_dual_balanced,
        .gated_attn_sum => .gated_attn_sum,
        .gem_sum => .gem_sum,
        .attentive => return cli.fail("--from-foundation: attentive aggregation in checkpoint is not supported for training", .{}),
    };
    if (fm_agg.isLearned()) {
        if (o.set_aggregation and o.aggregation != fm_agg)
            return cli.fail("--from-foundation: checkpoint has learned readout '{t}', conflicting with --aggregation '{t}'", .{ fm_agg, o.aggregation });
        o.aggregation = fm_agg;
    } else if (!o.set_aggregation) {
        o.aggregation = fm_agg;
        switch (fm.agg) {
            .norm => |nv| o.aggregation_norm = nv,
            else => {},
        }
    }
}

fn validateArch(cli: *Cli, o: *const Options) !void {
    if (o.mp_type != .dmpnn and o.undirected)
        return cli.fail("--undirected is only supported with --mp-type dmpnn", .{});
    if ((o.mp_type == .modern_dmpnn or o.mp_type == .modern_novn) and o.depth < 2)
        return cli.fail("--mp-type {t} requires --depth >= 2", .{o.mp_type});
    if (o.aggregation == .gated_attn_sum and o.d_h % 4 != 0)
        return cli.fail("--aggregation gated_attn_sum requires --message-hidden-dim ({d}) divisible by 4", .{o.d_h});
}

// --- the command ---------------------------------------------------------------

pub fn run(cli: *Cli, args: []const [:0]const u8) !u8 {
    const gpa = cli.init.gpa;
    const io = cli.init.io;
    const arena = cli.init.arena.allocator();
    var o: Options = .{};
    if (try parseArgs(cli, args, &o)) return 0;
    var foundation_model: ?model_mod.Model = null;
    defer if (foundation_model) |*fm| fm.deinit();
    if (o.from_foundation) |path| {
        if (!(std.mem.endsWith(u8, path, ".pt") or std.mem.endsWith(u8, path, ".ckpt")))
            return cli.fail("--from-foundation '{s}': expected a .pt or .ckpt file", .{path});
        const bytes = Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |err|
            return cli.fail("--from-foundation: cannot read '{s}': {t}", .{ path, err });
        defer gpa.free(bytes);
        var diag: model_mod.Diagnostic = .{};
        foundation_model = model_mod.load(gpa, bytes, .{ .atom_mode = if (o.set_atom_mode) o.atom_mode else null }, &diag) catch |err|
            return cli.fail("--from-foundation '{s}': {s} ({t})", .{ path, diag.message(), err });
        try validateAndInheritFoundation(cli, &o, &foundation_model.?);
    }
    try validateArch(cli, &o);
    const t_start = Io.Clock.Timestamp.now(io, .awake);
    // The GPU first: when it cannot be used, nothing has been written.
    var gctx: ?*zp.gpu.Context = null;
    defer if (gctx) |c| c.deinit();
    if (o.accelerator != .cpu) gctx = try main.openGpu(cli, o.accelerator, o.precision, "training steps, validation and test predictions on the GPU; reading, featurization, splits, batching, metrics and writing on the CPU");
    var prof_state = zp.profile.Profile.init(io);
    const prof: ?*zp.profile.Profile = if (o.profile) &prof_state else null;

    const t_read = zp.profile.start(prof);
    const tbl = try readTable(cli, &o);
    const n = tbl.rows.len;
    const t = tbl.target_cols.len;
    const targets = try readTargets(cli, &o, &tbl);
    if (o.task_weights) |tw| if (tw.len != t) return cli.fail("--task-weights has {d} values for {d} tasks", .{ tw.len, t });

    // Metrics and the tracked value.
    const metrics: []const Metric = o.metrics orelse blk: {
        const d = try arena.alloc(Metric, 1);
        d[0] = Metric.default(o.task);
        break :blk d;
    };
    for (metrics) |m| if (!m.fitsTask(o.task)) return cli.fail("--metrics {s} does not apply to --task-type {t}", .{ m.name(), o.task });
    var tracking: train.Tracking = .val_loss;
    if (o.tracking) |tm| if (!std.mem.eql(u8, tm, "val_loss")) {
        const m = Metric.parse(tm) orelse return cli.fail("--tracking-metric {s}: not a metric zprop knows", .{tm});
        if (std.mem.indexOfScalar(Metric, metrics, m) == null) return cli.fail("--tracking-metric {s} must be one of --metrics (or val_loss)", .{tm});
        tracking = .{ .metric = m };
    };

    const sets = try makeSplits(cli, &o, &tbl);
    zp.profile.stop(prof, .read_input, t_read);
    const t_feat0 = Io.Clock.Timestamp.now(io, .awake);
    const t_featp = zp.profile.start(prof);
    const graphs = try featurizeRows(cli, &o, &tbl);
    defer for (graphs) |*g| g.deinit(gpa);
    const t_feat = main.secondsSince(io, t_feat0);
    zp.profile.stop(prof, .featurize, t_featp);

    // The seed: chemprop draws one when none is given (and its runs are
    // then not reproducible); zprop draws one too, prints and records it.
    var seed_drawn = false;
    const seed: u64 = o.pytorch_seed orelse blk: {
        var b: [8]u8 = undefined;
        io.random(&b);
        seed_drawn = true;
        break :blk std.mem.readInt(u64, &b, .little) >> 33;
    };
    if (seed_drawn) try cli.stderr.print("zprop: --pytorch-seed not given; using {d}\n", .{seed});

    const out_dir = o.output_dir orelse blk: {
        const path = o.data_path.?;
        const base = std.fs.path.basename(path);
        const stem = base[0 .. base.len - 4];
        var b: [32]u8 = undefined;
        break :blk try std.fs.path.join(arena, &.{ "chemprop_training", stem, utcStamp(io, &b) });
    };
    Io.Dir.cwd().createDirPath(io, out_dir) catch |err| return cli.fail("cannot create '{s}': {t}", .{ out_dir, err });
    try writeConfig(cli, out_dir, &o, seed, seed_drawn, &tbl);
    try writeSplitsJson(cli, out_dir, sets);

    const task_w = try arena.alloc(f32, t);
    for (task_w, 0..) |*x, k| x.* = if (o.task_weights) |tw| @floatCast(tw[k]) else 1;

    const arch: net.Arch = .{
        .d_v = o.atom_mode.atomDim(),
        .d_e = o.atom_mode.bondDim(),
        .d_h = o.d_h,
        .depth = o.depth,
        .mp_type = o.mp_type,
        .message_bias = o.message_bias,
        .undirected = o.undirected,
        .activation = o.activation,
        .aggregation = o.aggregation,
        .aggregation_norm = @floatCast(o.aggregation_norm),
        .batch_norm = o.batch_norm,
        .ffn_hidden = o.ffn_hidden,
        .dropout = @floatCast(o.dropout),
        .task = o.task,
        .n_tasks = t,
        .n_classes = if (o.task == .multiclass) o.n_classes else 0,
    };
    const settings: train.Settings = .{
        .arch = arch,
        .epochs = o.epochs,
        .warmup_epochs = o.warmup_epochs,
        .init_lr = o.init_lr,
        .max_lr = o.max_lr,
        .final_lr = o.final_lr,
        .batch_size = o.batch_size,
        .patience = o.patience,
        .min_delta = o.min_delta,
        .grad_clip = o.grad_clip,
        .ensemble_size = o.ensemble_size,
        .metrics = metrics,
        .tracking = tracking,
        .pytorch_seed = seed,
        .data_seed = @intCast(o.data_seed),
        .task_weights = task_w,
        .output_columns = tbl.target_names,
        .perturb_init = o.perturb_init,
        .foundation = if (foundation_model) |*fm| fm else null,
    };
    const data: train.Dataset = .{ .graphs = graphs, .y = targets.y, .w = targets.w, .t = t };

    const team = try zp.team.Team.init(gpa, io, o.threads);
    defer team.deinit();
    if (gctx) |c| c.prof = prof;
    var t_train: f64 = 0;
    for (sets, 0..) |s, r| {
        try checkSets(cli, &o, &data, s, r);
        const rep_dir = if (o.num_replicates > 1) try std.fmt.allocPrint(arena, "{s}/replicate_{d}", .{ out_dir, r }) else out_dir;
        if (!o.quiet) try cli.stderr.print("zprop: replicate {d}: train/val/test sizes {d}/{d}/{d}\n", .{ r, s.train.len, s.val.len, s.@"test".len });
        if (o.save_smiles_splits) {
            Io.Dir.cwd().createDirPath(io, rep_dir) catch |err| return cli.fail("cannot create '{s}': {t}", .{ rep_dir, err });
            try writeSmilesSplits(cli, rep_dir, &o, &tbl, s);
        }
        var rep = try train.Replicate.init(.{ .gpa = gpa, .arena = arena, .team = team, .log = cli.stderr, .quiet = o.quiet, .trace = o.trace, .prof = prof, .gpu = gctx, .memlog = cli.init.environ_map.get("ZPROP_MEMLOG") != null }, &data, .{ .train = s.train, .val = s.val, .@"test" = s.@"test" }, &settings, r);
        if (rep.stepsPerEpoch() == 0) return cli.fail("batch norm drops the last incomplete batch: {d} training molecules give no batch of {d}", .{ s.train.len, o.batch_size });
        for (0..o.ensemble_size) |j| {
            const model_dir = try std.fmt.allocPrint(arena, "{s}/model_{d}", .{ rep_dir, j });
            Io.Dir.cwd().createDirPath(io, model_dir) catch |err| return cli.fail("cannot create '{s}': {t}", .{ model_dir, err });
            const t0 = Io.Clock.Timestamp.now(io, .awake);
            const res = rep.trainModel(j) catch |err| {
                if (gctx) |c| if (c.diag.len > 0) return cli.fail("--accelerator {s}: {s} ({t})", .{ o.accelerator.flagName(), c.diag.message(), err });
                return err;
            };
            t_train += main.secondsSince(io, t0);
            const t_write = zp.profile.start(prof);
            defer zp.profile.stop(prof, .write_output, t_write);
            try main.writeFileAtomic(cli, try std.fmt.allocPrint(arena, "{s}/best.pt", .{model_dir}), res.file);
            try writeMetricsCsv(cli, model_dir, metrics, &res);
            if (res.trace) |tr| try writeTrace(cli, model_dir, tr);
            if (s.@"test".len > 0) {
                try writeTestPredictions(cli, model_dir, &o, &tbl, s.@"test", res.test_preds);
                for (metrics, res.test_scores, res.test_task_scores) |m, v, per| {
                    try cli.stderr.print("zprop: model {d}: test/{s}: {d}\n", .{ j, m.name(), v });
                    if (o.show_individual) for (per, tbl.target_names) |x, name| {
                        try cli.stderr.print("zprop: model {d}: test/{s}/{s}: {d}\n", .{ j, name, m.name(), x });
                    };
                }
            }
            if (!o.quiet) try cli.stderr.print("zprop: best epoch {d}; model written to '{s}/best.pt'\n", .{ res.best_epoch, model_dir });
        }
    }
    if (o.timing) try cli.stderr.print("zprop: {d} molecules, {d} threads: featurization {d:.3} s, training {d:.3} s, total {d:.3} s\n", .{ n, team.count(), t_feat, t_train, main.secondsSince(io, t_start) });
    if (prof) |p| try p.report(cli.stderr);
    if (gctx) |c| try c.reportKernelTimes(cli.stderr);
    return 0;
}

/// Refuses sets chemprop would train on with NaN or crash on.
fn checkSets(cli: *Cli, o: *const Options, data: *const train.Dataset, s: ReplicateSets, r: usize) !void {
    if (s.train.len == 0) return cli.fail("replicate {d}: the training set is empty", .{r});
    const t = data.t;
    for (0..t) |k| {
        var present: usize = 0;
        for (s.train) |row| present += @intFromBool(!std.math.isNan(data.y[row * t + k]));
        if (present == 0) {
            if (o.task == .regression) return cli.fail("replicate {d}: task {d} has no value in the training set (its scaling is undefined)", .{ r, k });
            try cli.stderr.print("zprop: warning: replicate {d}: task {d} has no value in the training set\n", .{ r, k });
        }
    }
    if (s.val.len > 0) {
        var any = false;
        for (s.val) |row| for (data.y[row * t ..][0..t]) |v| {
            any = any or !std.math.isNan(v);
        };
        if (!any) return cli.fail("replicate {d}: the validation set has no target values", .{r});
    }
    if (o.batch_norm and s.train.len < 2) return cli.fail("batch norm needs at least two training molecules", .{});
}
