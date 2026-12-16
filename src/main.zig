//! The `zprop` command line tool: `predict`, `fingerprint` and
//! `featurize` (the molecule graphs as text, for the differential tests).
//! Option names follow chemprop's CLI where the option means the same.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const zp = @import("zprop");
const featurize = zp.featurize;
const model_mod = zp.model;
const Model = model_mod.Model;
const csv = zp.csv;
const AtomMode = featurize.AtomMode;
const MolGraph = featurize.MolGraph;
const cli_train = @import("cli_train.zig");

pub fn main(init: std.process.Init) void {
    const code = run(init) catch |err| {
        std.debug.print("zprop: {t}\n", .{err});
        std.process.exit(1);
    };
    std.process.exit(code);
}

const usage =
    \\usage: zprop COMMAND [OPTIONS]
    \\
    \\Commands:
    \\  train        train chemprop v2 models (see zprop train --help)
    \\  predict      predictions of chemprop v2 models for the SMILES of a CSV file
    \\  fingerprint  learned representations (chemprop's `fingerprint`)
    \\  featurize    chemprop's molecule graphs as text (for testing)
    \\
    \\Common options:
    \\  -i, --test-path FILE           input CSV (featurize: one SMILES per line)
    \\  -o, --output, --preds-path FILE
    \\                                 output CSV (default: INPUT_preds.csv,
    \\                                 INPUT_fps.csv; featurize: standard output)
    \\  --model-paths, --model-path FILE...
    \\                                 chemprop v2 .pt or .ckpt files; several
    \\                                 make an ensemble (mean of the outputs)
    \\  -s, --smiles-columns NAME      the SMILES column (default: the first)
    \\  --no-header-row                the input has no header row
    \\  --multi-hot-atom-featurizer-mode V1|V2|ORGANIC|RIGR
    \\                                 default: the one matching the model
    \\  --keep-h                       keep explicit hydrogen atoms
    \\  --ignore-stereo                ignore chirality and bond stereo
    \\  -b, --batch-size N             molecules per batch (default 64)
    \\  -t, --threads N                worker threads (default: all CPUs)
    \\  --skip-invalid                 leave the outputs of unreadable SMILES
    \\                                 empty instead of failing
    \\  --timing                       report featurization and network time
    \\  --profile                      time per phase
    \\  --accelerator cpu|auto|gpu|cuda|mps|metal
    \\                                 cpu and auto (default): the CPU; gpu, cuda,
    \\                                 mps and metal: the GPU via Metal (macOS) or
    \\                                 CUDA (Linux/NVIDIA), agreeing with the CPU
    \\                                 to float32 rounding
    \\  --devices auto|1               one device (others are refused)
    \\  --precision fp32|tf32|bf16     GPU matrix precision (default: fp32;
    \\                                 tf32 and bf16 use NVIDIA Tensor Cores
    \\                                 with float32 accumulation)
    \\
    \\predict:
    \\  --raw-outputs                  write every output of the head (variance,
    \\                                 evidential parameters, interval, Dirichlet
    \\                                 uncertainty, class probabilities) as numbers
    \\fingerprint:
    \\  --ffn-block-index I            0: after aggregation (and batch norm);
    \\                                 k: output of the k-th FFN linear layer;
    \\                                 negative: from the end (default -1)
    \\  --format csv|npy               output format (default: npy if -o ends with
    \\                                 .npy, else csv; npy writes float32 (N, D))
    \\
;

const Command = enum { predict, fingerprint, featurize, train };
const FingerprintFormat = enum { auto, csv, npy };

const Options = struct {
    command: Command,
    input: ?[]const u8 = null,
    output: ?[]const u8 = null,
    model_paths: std.ArrayList([]const u8) = .empty,
    smiles_column: ?[]const u8 = null,
    no_header: bool = false,
    atom_mode: ?AtomMode = null,
    mol: featurize.MolOptions = .{},
    batch_size: usize = 64,
    threads: usize = 0,
    skip_invalid: bool = false,
    timing: bool = false,
    raw_outputs: bool = false,
    ffn_block_index: i64 = -1,
    fp_format: FingerprintFormat = .auto,
    accelerator: Accelerator = .cpu,
    precision: zp.gpu.Precision = .fp32,
    profile: bool = false,
};

/// Where the network runs.
pub const Accelerator = enum {
    cpu,
    gpu,
    metal,
    cuda,

    pub fn flagName(self: Accelerator) []const u8 {
        return switch (self) {
            .cpu => "cpu",
            .gpu => "gpu",
            .metal => "mps",
            .cuda => "cuda",
        };
    }

    pub fn backend(self: Accelerator) zp.gpu.Backend {
        return switch (self) {
            .cpu => unreachable,
            .gpu => .auto,
            .metal => .metal,
            .cuda => .cuda,
        };
    }
};

/// chemprop's (Lightning's) `--accelerator` values: `cpu` and `auto` run
/// on the CPU; `gpu` picks the platform GPU; `mps`/`metal` select Metal;
/// `cuda` selects CUDA. Anything else (`tpu`, ...) is refused.
pub fn parseAccelerator(cli: *Cli, v: []const u8) !Accelerator {
    var lower: [16]u8 = undefined;
    if (v.len > lower.len) return cli.fail("--accelerator {s} is not supported (cpu, auto, gpu, cuda, mps, metal)", .{v});
    const l = std.ascii.lowerString(&lower, v);
    if (std.mem.eql(u8, l, "cpu") or std.mem.eql(u8, l, "auto")) return .cpu;
    if (std.mem.eql(u8, l, "gpu")) return .gpu;
    if (std.mem.eql(u8, l, "mps") or std.mem.eql(u8, l, "metal")) return .metal;
    if (std.mem.eql(u8, l, "cuda")) return .cuda;
    return cli.fail("--accelerator {s} is not supported: zprop runs on the CPU (cpu, auto) or GPU (gpu, cuda, mps, metal)", .{v});
}

/// `--devices`: zprop uses one device (Lightning's `auto`, `1`, `-1`).
pub fn checkDevices(cli: *Cli, v: []const u8) !void {
    for ([_][]const u8{ "auto", "1", "-1" }) |ok| if (std.mem.eql(u8, v, ok)) return;
    return cli.fail("--devices {s} is not supported: zprop uses one device (auto, 1)", .{v});
}

/// GPU matrix precision: `fp32` (default, exact), `tf32`, or `bf16`
/// (NVIDIA Tensor Cores with float32 accumulation).
pub fn parsePrecision(cli: *Cli, v: []const u8) !zp.gpu.Precision {
    var lower: [16]u8 = undefined;
    if (v.len > lower.len) return cli.fail("--precision {s} is not supported (fp32, tf32, bf16)", .{v});
    const l = std.ascii.lowerString(&lower, v);
    if (std.mem.eql(u8, l, "fp32") or std.mem.eql(u8, l, "32") or std.mem.eql(u8, l, "32-true")) return .fp32;
    if (std.mem.eql(u8, l, "tf32")) return .tf32;
    if (std.mem.eql(u8, l, "bf16") or std.mem.eql(u8, l, "bf16-mixed")) return .bf16;
    return cli.fail("--precision {s} is not supported (fp32, tf32, bf16)", .{v});
}

/// Opens the GPU for `--accelerator`, or fails with the reason (no
/// fallback to the CPU).
pub fn openGpu(cli: *Cli, acc: Accelerator, precision: zp.gpu.Precision, what: []const u8) !*zp.gpu.Context {
    var diag: zp.gpu.Diag = .{};
    const ctx = zp.gpu.Context.initWith(cli.init.gpa, acc.backend(), &diag) catch |err| {
        return cli.fail("--accelerator {s}: cannot use the GPU: {s} ({t})", .{ acc.flagName(), diag.message(), err });
    };
    errdefer ctx.deinit();
    ctx.setPrecision(precision) catch |err| {
        return cli.fail("--precision {t}: {s} ({t})", .{ precision, ctx.diag.message(), err });
    };
    if (precision == .fp32) {
        cli.stderr.print("zprop: GPU {s} ({s}): {s}\n", .{ ctx.dev.name(), ctx.dev.backendName(), what }) catch {};
    } else {
        cli.stderr.print("zprop: GPU {s} ({s}, {t}): {s}\n", .{ ctx.dev.name(), ctx.dev.backendName(), precision, what }) catch {};
    }
    return ctx;
}

/// chemprop options that change results and that zprop does not
/// implement.
const unsupported_options = [_][]const u8{
    "--add-h",                "--reorder-atoms",         "--descriptors-path",       "--descriptors-columns",
    "--atom-features-path",   "--atom-descriptors-path", "--bond-features-path",     "--bond-descriptors-path",
    "--molecule-featurizers", "--features-generators",   "--reaction-columns",       "--rxn-mode",
    "--reaction-mode",        "--cal-path",              "--calibration-method",     "--evaluation-methods",
    "--evaluation-method",    "--constraints-path",      "--constraints-to-targets", "--use-cuikmolmaker-featurization",
    "--callback",             "--uncertainty-dropout-p", "--dropout-sampling-size",
};

/// chemprop options about devices and data loading: accepted with their
/// value and ignored.
const ignored_options = [_][]const u8{ "--num-workers", "-n" };

pub const Cli = struct {
    init: std.process.Init,
    stdout: *Io.Writer,
    stderr: *Io.Writer,

    pub fn fail(self: *Cli, comptime fmt: []const u8, args: anytype) error{Usage} {
        self.stderr.print("zprop: " ++ fmt ++ "\n", args) catch {};
        return error.Usage;
    }
};

fn run(init: std.process.Init) !u8 {
    var stdout_buffer: [64 * 1024]u8 = undefined;
    var stdout_writer: Io.File.Writer = .initStreaming(.stdout(), init.io, &stdout_buffer);
    var stderr_buffer: [4096]u8 = undefined;
    var stderr_writer: Io.File.Writer = .initStreaming(.stderr(), init.io, &stderr_buffer);
    const stderr = &stderr_writer.interface;
    defer stderr.flush() catch {};
    var cli: Cli = .{ .init = init, .stdout = &stdout_writer.interface, .stderr = stderr };
    const code = dispatch(&cli) catch |err| switch (err) {
        error.Usage => return 2,
        else => return err,
    };
    try cli.stdout.flush();
    return code;
}

fn dispatch(cli: *Cli) !u8 {
    const arena = cli.init.arena.allocator();
    const args = try cli.init.minimal.args.toSlice(arena);
    if (args.len < 2 or std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "--help")) {
        try cli.stdout.writeAll(usage);
        return if (args.len < 2) 2 else 0;
    }
    const command = std.meta.stringToEnum(Command, args[1]) orelse
        return cli.fail("unknown command '{s}' (train, predict, fingerprint, featurize)", .{args[1]});
    if (command == .train) return cli_train.run(cli, args[2..]);
    var opts: Options = .{ .command = command };
    if (try parseArgs(cli, args[2..], &opts)) return 0;
    return switch (command) {
        .predict, .fingerprint => runModels(cli, &opts),
        .featurize => runFeaturize(cli, &opts),
        .train => unreachable,
    };
}

fn isOneOf(x: []const u8, names: []const []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, x, n)) return true;
    return false;
}

fn optionValue(c: *Cli, all: []const [:0]const u8, idx: *usize, name: []const u8) ![]const u8 {
    if (idx.* + 1 >= all.len) return c.fail("{s} needs a value", .{name});
    idx.* += 1;
    return all[idx.*];
}

/// Returns true when the help was printed.
fn parseArgs(cli: *Cli, args: []const [:0]const u8, o: *Options) !bool {
    const arena = cli.init.arena.allocator();
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (isOneOf(a, &.{ "-h", "--help" })) {
            try cli.stdout.writeAll(usage);
            return true;
        } else if (isOneOf(a, &.{ "-i", "--test-path" })) {
            o.input = try optionValue(cli, args, &i, a);
        } else if (isOneOf(a, &.{ "-o", "--output", "--preds-path" })) {
            o.output = try optionValue(cli, args, &i, a);
        } else if (isOneOf(a, &.{ "--model-paths", "--model-path" })) {
            const start = i + 1;
            while (i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "-")) i += 1;
            if (i + 1 == start) return cli.fail("{s} needs at least one file", .{a});
            for (args[start .. i + 1]) |p| try o.model_paths.append(arena, p);
        } else if (isOneOf(a, &.{ "-s", "--smiles-columns" })) {
            o.smiles_column = try optionValue(cli, args, &i, a);
            if (i + 1 < args.len and !std.mem.startsWith(u8, args[i + 1], "-"))
                return cli.fail("several SMILES columns (multicomponent models) are not supported", .{});
        } else if (isOneOf(a, &.{"--no-header-row"})) {
            o.no_header = true;
        } else if (isOneOf(a, &.{"--multi-hot-atom-featurizer-mode"})) {
            const v = try optionValue(cli, args, &i, a);
            o.atom_mode = AtomMode.parse(v) orelse return cli.fail("unknown atom featurizer mode '{s}' (V1, V2, ORGANIC, RIGR)", .{v});
        } else if (isOneOf(a, &.{"--keep-h"})) {
            o.mol.keep_h = true;
        } else if (isOneOf(a, &.{"--ignore-stereo"})) {
            o.mol.ignore_stereo = true;
        } else if (isOneOf(a, &.{ "-b", "--batch-size" })) {
            const v = try optionValue(cli, args, &i, a);
            o.batch_size = std.fmt.parseInt(usize, v, 10) catch return cli.fail("bad batch size '{s}'", .{v});
            if (o.batch_size == 0 or o.batch_size > 1 << 20) return cli.fail("batch size must be 1 to 1048576", .{});
        } else if (isOneOf(a, &.{ "-t", "--threads" })) {
            const v = try optionValue(cli, args, &i, a);
            o.threads = std.fmt.parseInt(usize, v, 10) catch return cli.fail("bad thread count '{s}'", .{v});
        } else if (isOneOf(a, &.{"--skip-invalid"})) {
            o.skip_invalid = true;
        } else if (isOneOf(a, &.{"--timing"})) {
            o.timing = true;
        } else if (isOneOf(a, &.{"--profile"})) {
            o.profile = true;
        } else if (isOneOf(a, &.{"--accelerator"})) {
            o.accelerator = try parseAccelerator(cli, try optionValue(cli, args, &i, a));
        } else if (isOneOf(a, &.{"--devices"})) {
            try checkDevices(cli, try optionValue(cli, args, &i, a));
        } else if (isOneOf(a, &.{"--precision"})) {
            o.precision = try parsePrecision(cli, try optionValue(cli, args, &i, a));
        } else if (isOneOf(a, &.{"--raw-outputs"}) and o.command == .predict) {
            o.raw_outputs = true;
        } else if (isOneOf(a, &.{"--ffn-block-index"}) and o.command == .fingerprint) {
            const v = try optionValue(cli, args, &i, a);
            o.ffn_block_index = std.fmt.parseInt(i64, v, 10) catch return cli.fail("bad FFN block index '{s}'", .{v});
        } else if (isOneOf(a, &.{"--format"}) and o.command == .fingerprint) {
            const v = try optionValue(cli, args, &i, a);
            const fmt = std.meta.stringToEnum(FingerprintFormat, v) orelse
                return cli.fail("--format {s} is not supported (csv, npy)", .{v});
            if (fmt == .auto) return cli.fail("--format {s} is not supported (csv, npy)", .{v});
            o.fp_format = fmt;
        } else if (isOneOf(a, &.{"--uncertainty-method"})) {
            const v = try optionValue(cli, args, &i, a);
            if (!std.mem.eql(u8, v, "none")) return cli.fail("--uncertainty-method {s} is not supported (--raw-outputs writes the head's own outputs)", .{v});
        } else if (isOneOf(a, &unsupported_options)) {
            return cli.fail("{s} is not supported", .{a});
        } else if (isOneOf(a, &ignored_options)) {
            _ = try optionValue(cli, args, &i, a);
        } else {
            return cli.fail("unknown option '{s}' (see --help)", .{a});
        }
    }
    if (o.input == null) return cli.fail("missing -i/--test-path", .{});
    if (o.command != .featurize and o.model_paths.items.len == 0) return cli.fail("missing --model-paths", .{});
    if (o.command == .featurize and o.model_paths.items.len > 0) return cli.fail("featurize takes no model", .{});
    if (o.command == .featurize and o.accelerator != .cpu) return cli.fail("featurize runs on the CPU only (--accelerator {s} is not supported there)", .{o.accelerator.flagName()});
    if (o.accelerator == .cpu and o.precision != .fp32) return cli.fail("--precision {t} requires a CUDA GPU (--accelerator cuda)", .{o.precision});
    if (o.command == .fingerprint) {
        if (o.output) |out_p| {
            if (o.fp_format == .csv and std.mem.endsWith(u8, out_p, ".npy"))
                return cli.fail("output '{s}' ends with '.npy' but --format csv was given", .{out_p});
            if (o.fp_format == .npy and std.mem.endsWith(u8, out_p, ".csv"))
                return cli.fail("output '{s}' ends with '.csv' but --format npy was given", .{out_p});
        }
    }
    return false;
}

// --- input -------------------------------------------------------------------

const Input = struct {
    table: csv.Table,
    header: ?[]const []const u8,
    rows: []const []const []const u8,
    column: usize,

    fn smiles(self: *const Input, i: usize) []const u8 {
        const r = self.rows[i];
        return if (self.column < r.len) std.mem.trim(u8, r[self.column], " \t") else "";
    }
};

fn readInput(cli: *Cli, o: *const Options) !Input {
    const gpa = cli.init.gpa;
    const path = o.input.?;
    const text = Io.Dir.cwd().readFileAlloc(cli.init.io, path, gpa, .unlimited) catch |err|
        return cli.fail("cannot read '{s}': {t}", .{ path, err });
    defer gpa.free(text);
    var table = csv.parse(gpa, text) catch |err| return cli.fail("cannot read '{s}' as CSV: {t}", .{ path, err });
    errdefer table.deinit();
    var header: ?[]const []const u8 = null;
    var rows: []const []const []const u8 = table.rows;
    if (!o.no_header) {
        if (rows.len == 0) return cli.fail("'{s}' is empty", .{path});
        header = rows[0];
        rows = rows[1..];
    }
    var column: usize = 0;
    if (o.smiles_column) |name| {
        if (header) |h| {
            column = for (h, 0..) |f, k| {
                if (std.mem.eql(u8, f, name)) break k;
            } else return cli.fail("no column '{s}' in '{s}'", .{ name, path });
        } else {
            column = std.fmt.parseInt(usize, name, 10) catch return cli.fail("--smiles-columns with --no-header-row takes a column number", .{});
        }
    }
    return .{ .table = table, .header = header, .rows = rows, .column = column };
}

/// One SMILES per line (the first field of a whitespace-separated line).
fn readSmilesLines(cli: *Cli, path: []const u8) ![][]const u8 {
    const arena = cli.init.arena.allocator();
    const text = Io.Dir.cwd().readFileAlloc(cli.init.io, path, arena, .unlimited) catch |err|
        return cli.fail("cannot read '{s}': {t}", .{ path, err });
    var out: std.ArrayList([]const u8) = .empty;
    var it = std.mem.splitScalar(u8, text, '\n');
    while (it.next()) |line_raw| {
        const line = std.mem.trimEnd(u8, line_raw, "\r");
        if (line.len == 0 and it.peek() == null) break;
        var f = std.mem.tokenizeAny(u8, line, " \t");
        try out.append(arena, f.next() orelse "");
    }
    return out.items;
}

// --- featurization -------------------------------------------------------------

const Featurized = struct {
    graphs: []?MolGraph,
    errors: []?[]const u8,
};

pub fn featurizeAll(gpa: Allocator, pool: *zchem.parallel.Pool, smiles: []const []const u8, mode: AtomMode, mol_opts: featurize.MolOptions, arena: Allocator) !Featurized {
    const graphs = try arena.alloc(?MolGraph, smiles.len);
    errdefer arena.free(graphs);
    const errors = try arena.alloc(?[]const u8, smiles.len);
    const Ctx = struct {
        gpa: Allocator,
        smiles: []const []const u8,
        graphs: []?MolGraph,
        errors: []?[]const u8,
        mode: AtomMode,
        mol_opts: featurize.MolOptions,
        fn body(c: *const @This(), w: *zchem.parallel.Worker, i: usize) void {
            var diag: zchem.Diagnostic = .{};
            c.graphs[i] = null;
            c.errors[i] = null;
            if (featurize.fromSmiles(c.gpa, c.smiles[i], c.mode, c.mol_opts, &diag)) |g| {
                c.graphs[i] = g;
            } else |err| {
                c.errors[i] = std.fmt.allocPrint(w.allocator(), "{t}{s}{s}", .{ err, if (diag.message.len > 0) ": " else "", diag.message }) catch "OutOfMemory";
            }
        }
    };
    const ctx: Ctx = .{ .gpa = gpa, .smiles = smiles, .graphs = graphs, .errors = errors, .mode = mode, .mol_opts = mol_opts };
    pool.forEach(smiles.len, .{ .grain = 8 }, &ctx, Ctx.body);
    return .{ .graphs = graphs, .errors = errors };
}

pub fn freeGraphs(gpa: Allocator, f: Featurized) void {
    for (f.graphs) |*g| if (g.*) |*gg| gg.deinit(gpa);
}

/// `freeGraphs` and the tables themselves, for a chunk featurized with
/// `gpa` as its table allocator (so that a long input does not keep every
/// chunk's tables until the end).
pub fn freeChunk(gpa: Allocator, f: Featurized) void {
    freeGraphs(gpa, f);
    gpa.free(f.graphs);
    gpa.free(f.errors);
}

// --- models --------------------------------------------------------------------

fn loadModels(cli: *Cli, o: *const Options) ![]Model {
    const gpa = cli.init.gpa;
    const arena = cli.init.arena.allocator();
    const models = try arena.alloc(Model, o.model_paths.items.len);
    for (o.model_paths.items, models) |p, *m| {
        if (!(std.mem.endsWith(u8, p, ".pt") or std.mem.endsWith(u8, p, ".ckpt")))
            return cli.fail("'{s}': expected a .pt or .ckpt file (directories are not searched)", .{p});
        const bytes = Io.Dir.cwd().readFileAlloc(cli.init.io, p, gpa, .unlimited) catch |err|
            return cli.fail("cannot read '{s}': {t}", .{ p, err });
        defer gpa.free(bytes);
        var diag: model_mod.Diagnostic = .{};
        m.* = model_mod.load(gpa, bytes, .{ .atom_mode = o.atom_mode }, &diag) catch |err|
            return cli.fail("'{s}': {s} ({t})", .{ p, diag.message(), err });
        if (o.command == .predict and m.is_encoder_only)
            return cli.fail("'{s}' is an encoder-only checkpoint; use 'zprop fingerprint' or 'zprop train --from-foundation'", .{p});
        if (o.command == .fingerprint and m.is_encoder_only and o.ffn_block_index > 0)
            return cli.fail("'{s}' is an encoder-only checkpoint and has no FFN blocks (--ffn-block-index must be <= 0)", .{p});
    }
    for (models[1..], o.model_paths.items[1..]) |*m, p| {
        const m0 = &models[0];
        if (m.atom_mode != m0.atom_mode) return cli.fail("'{s}' uses the {t} atom featurizer, the first model {t}", .{ p, m.atom_mode, m0.atom_mode });
        if (o.command == .predict and (m.predictor != m0.predictor or m.outputSize() != m0.outputSize() or m.n_tasks != m0.n_tasks))
            return cli.fail("'{s}' has another predictor or output size than the first model; an ensemble needs the same", .{p});
    }
    return models;
}

const Workspaces = struct {
    ws: []model_mod.Workspace,
    batches: []featurize.BatchGraph,
    out: []std.ArrayList(f32),
};

/// Runs `model` over the molecules of `f` in batches, writing `width`
/// values per molecule into `dest` (rows of invalid molecules are left
/// alone).
fn runModel(gpa: Allocator, pool: *zchem.parallel.Pool, model: *const Model, f: Featurized, wss: Workspaces, batch_size: usize, width: usize, encode_index: ?i64, dest: []f32) !void {
    const n_batches = (f.graphs.len + batch_size - 1) / batch_size;
    const Ctx = struct {
        gpa: Allocator,
        model: *const Model,
        f: Featurized,
        wss: Workspaces,
        batch_size: usize,
        width: usize,
        encode_index: ?i64,
        dest: []f32,
        failed: std.atomic.Value(bool) = .init(false),
        fn body(c: *@This(), w: *zchem.parallel.Worker, b: usize) void {
            c.batch(w.id, b) catch c.failed.store(true, .monotonic);
        }
        fn batch(c: *@This(), id: usize, b: usize) !void {
            const g = &c.wss.batches[id];
            g.clear();
            const lo = b * c.batch_size;
            const hi = @min(lo + c.batch_size, c.f.graphs.len);
            for (c.f.graphs[lo..hi]) |*mg| if (mg.*) |*x| try g.append(c.gpa, x);
            if (g.n_mols == 0) return;
            const out = &c.wss.out[id];
            out.clearRetainingCapacity();
            try out.resize(c.gpa, g.n_mols * c.width);
            if (c.encode_index) |idx| {
                try model_mod.encode(c.model, c.gpa, &c.wss.ws[id], g, idx, out.items);
            } else {
                try model_mod.predict(c.model, c.gpa, &c.wss.ws[id], g, out.items);
            }
            var k: usize = 0;
            for (c.f.graphs[lo..hi], lo..) |mg, i| {
                if (mg == null) continue;
                @memcpy(c.dest[i * c.width ..][0..c.width], out.items[k * c.width ..][0..c.width]);
                k += 1;
            }
        }
    };
    var ctx: Ctx = .{ .gpa = gpa, .model = model, .f = f, .wss = wss, .batch_size = batch_size, .width = width, .encode_index = encode_index, .dest = dest };
    pool.forEach(n_batches, .{}, &ctx, Ctx.body);
    if (ctx.failed.load(.monotonic)) return error.OutOfMemory;
}

pub fn secondsSince(io: Io, start: Io.Clock.Timestamp) f64 {
    return @as(f64, @floatFromInt(start.untilNow(io).raw.nanoseconds)) / 1e9;
}

fn runModels(cli: *Cli, o: *Options) !u8 {
    const gpa = cli.init.gpa;
    const io = cli.init.io;
    const arena = cli.init.arena.allocator();
    // The GPU first: when it cannot be used, nothing has been written.
    var gctx: ?*zp.gpu.Context = null;
    defer if (gctx) |c| c.deinit();
    if (o.accelerator != .cpu) gctx = try openGpu(cli, o.accelerator, o.precision, "message passing, aggregation and the FFN on the GPU; featurization, batching and the predictor heads on the CPU");
    const models = try loadModels(cli, o);
    defer for (models) |*m| m.deinit();
    var input = try readInput(cli, o);
    defer input.table.deinit();
    const n = input.rows.len;
    const smiles = try arena.alloc([]const u8, n);
    for (smiles, 0..) |*s, i| s.* = input.smiles(i);

    const m0 = &models[0];
    const widths = try arena.alloc(usize, models.len);
    for (models, widths) |*m, *wd| wd.* = if (o.command == .fingerprint) m.encodingSize(o.ffn_block_index) else m.outputSize();
    // Per model, n x width values; NaN for invalid molecules.
    const values = try arena.alloc([]f32, models.len);
    for (values, widths) |*v, wd| {
        v.* = try gpa.alloc(f32, n * wd);
        @memset(v.*, std.math.nan(f32));
    }
    defer for (values) |v| gpa.free(v);

    var pool = try zchem.parallel.Pool.init(gpa, io, o.threads);
    defer pool.deinit();
    const nw = pool.threadCount();
    const wss: Workspaces = .{
        .ws = try arena.alloc(model_mod.Workspace, nw),
        .batches = try arena.alloc(featurize.BatchGraph, nw),
        .out = try arena.alloc(std.ArrayList(f32), nw),
    };
    for (wss.ws, wss.batches, wss.out) |*w, *b, *out| {
        w.* = .{};
        b.* = .init(m0.d_v, m0.d_e);
        out.* = .empty;
    }
    defer for (wss.ws, wss.batches, wss.out) |*w, *b, *out| {
        w.deinit(gpa);
        b.deinit(gpa);
        out.deinit(gpa);
    };

    var prof_state = zp.profile.Profile.init(io);
    const prof: ?*zp.profile.Profile = if (o.profile) &prof_state else null;
    // GPU: the network of every model (weights uploaded once); featurization,
    // batching and the heads on the CPU.
    var gmodels: []zp.gpu_model.Model = &.{};
    var runner: ?zp.gpu_model.Runner = null;
    defer {
        if (runner) |*r| r.deinit();
        for (gmodels) |*g| g.deinit();
    }
    if (gctx) |c| {
        c.prof = prof;
        const gm = try arena.alloc(zp.gpu_model.Model, models.len);
        var made: usize = 0;
        errdefer for (gm[0..made]) |*g| g.deinit();
        for (models, gm) |*m, *g| {
            g.* = zp.gpu_model.Model.init(c, gpa, m) catch |err| return cli.fail("--accelerator {s}: {s} ({t})", .{ o.accelerator.flagName(), c.diag.message(), err });
            made += 1;
        }
        gmodels = gm;
        runner = .init(c, gpa, m0.d_v, m0.d_e);
        runner.?.prof = prof;
    }

    var t_feat: f64 = 0;
    var t_net: f64 = 0;
    var n_skipped: usize = 0;
    const chunk = 16384;
    var start: usize = 0;
    if (runner) |*r| {
        // GPU: the CPU featurizes chunk k + 1 (on the pool, driven by a
        // helper thread) while the GPU runs chunk k (driven by this thread).
        const fs = try runModelsGpu(cli, o, &pool, r, gmodels, smiles, values, widths, prof, &n_skipped);
        t_feat = fs.feat;
        t_net = fs.net;
        start = n;
    }
    while (start < n) : (start += chunk) {
        const end = @min(n, start + chunk);
        const t0 = Io.Clock.Timestamp.now(io, .awake);
        const tp = zp.profile.start(prof);
        const f = try featurizeAll(gpa, &pool, smiles[start..end], m0.atom_mode, o.mol, gpa);
        defer freeChunk(gpa, f);
        t_feat += secondsSince(io, t0);
        zp.profile.stop(prof, .featurize, tp);
        for (f.errors, start..) |e, i| {
            const msg = e orelse continue;
            if (!o.skip_invalid)
                return cli.fail("row {d}: cannot read SMILES '{s}': {s} (--skip-invalid leaves its outputs empty)", .{ i + 1, smiles[i], msg });
            try cli.stderr.print("zprop: row {d}: skipped '{s}': {s}\n", .{ i + 1, smiles[i], msg });
            n_skipped += 1;
        }
        const t1 = Io.Clock.Timestamp.now(io, .awake);
        for (models, values, widths) |*m, v, wd| {
            const idx: ?i64 = if (o.command == .fingerprint) o.ffn_block_index else null;
            try runModel(gpa, &pool, m, f, wss, o.batch_size, wd, idx, v[start * wd .. end * wd]);
        }
        t_net += secondsSince(io, t1);
        pool.reset();
    }
    if (o.timing) try cli.stderr.print("zprop: {d} molecules ({d} skipped), {d} threads: featurization {d:.3} s, network {d:.3} s ({d} model{s})\n", .{ n, n_skipped, nw, t_feat, t_net, models.len, if (models.len == 1) "" else "s" });

    const t2 = Io.Clock.Timestamp.now(io, .awake);
    switch (o.command) {
        .predict => try writePredictions(cli, o, &input, models, values),
        .fingerprint => try writeFingerprints(cli, o, values, widths),
        .featurize, .train => unreachable,
    }
    if (o.timing) try cli.stderr.print("zprop: writing {d:.3} s\n", .{secondsSince(io, t2)});
    if (prof) |p| {
        p.add(.write_output, t2.raw.nanoseconds);
        try p.report(cli.stderr);
        if (gctx) |c| try cli.stderr.print("zprop: GPU: {d} command buffers, {d} dispatches\n", .{ c.committed, c.dispatches });
    }
    if (gctx) |c| {
        try c.reportKernelTimes(cli.stderr);
    }
    return 0;
}

const FeatJob = struct {
    gpa: Allocator,
    pool: *zchem.parallel.Pool,
    smiles: []const []const u8,
    mode: AtomMode,
    mol: featurize.MolOptions,
    arena: Allocator,
    io: Io,
    result: anyerror!Featurized = error.NotRun,
    seconds: f64 = 0,

    fn run(job: *FeatJob) void {
        const t0 = Io.Clock.Timestamp.now(job.io, .awake);
        job.result = featurizeAll(job.gpa, job.pool, job.smiles, job.mode, job.mol, job.arena);
        job.seconds = secondsSince(job.io, t0);
    }
};

/// `runModels`' loop on the GPU, with featurization overlapped: while this
/// thread drives the GPU through chunk k, a helper thread runs chunk k + 1's
/// featurization on the pool (the pool and the GPU never have two drivers;
/// the graphs are in `gpa`, the error texts in the pool's arenas, which are
/// reset only between chunks, after the errors of a chunk were reported).
fn runModelsGpu(cli: *Cli, o: *const Options, pool: *zchem.parallel.Pool, runner: *zp.gpu_model.Runner, gmodels: []zp.gpu_model.Model, smiles: []const []const u8, values: []const []f32, widths: []const usize, prof: ?*zp.profile.Profile, n_skipped: *usize) !struct { feat: f64, net: f64 } {
    const gpa = cli.init.gpa;
    const io = cli.init.io;
    const n = smiles.len;
    const chunk = 16384;
    const mode = gmodels[0].m.atom_mode;
    var t_feat: f64 = 0;
    var t_net: f64 = 0;
    var job: FeatJob = .{ .gpa = gpa, .pool = pool, .smiles = smiles[0..@min(n, chunk)], .mode = mode, .mol = o.mol, .arena = gpa, .io = io };
    const tp = zp.profile.start(prof);
    job.run();
    zp.profile.stop(prof, .featurize, tp);
    t_feat += job.seconds;
    var cur: ?Featurized = try job.result;
    defer if (cur) |f| freeChunk(gpa, f);
    var start: usize = 0;
    while (start < n) : (start += chunk) {
        const end = @min(n, start + chunk);
        const f = cur.?;
        for (f.errors, start..) |e, i| {
            const msg = e orelse continue;
            if (!o.skip_invalid)
                return cli.fail("row {d}: cannot read SMILES '{s}': {s} (--skip-invalid leaves its outputs empty)", .{ i + 1, smiles[i], msg });
            try cli.stderr.print("zprop: row {d}: skipped '{s}': {s}\n", .{ i + 1, smiles[i], msg });
            n_skipped.* += 1;
        }
        pool.reset();
        // The next chunk's featurization, on a helper thread.
        var helper: ?std.Thread = null;
        if (end < n) {
            job = .{ .gpa = gpa, .pool = pool, .smiles = smiles[end..@min(n, end + chunk)], .mode = mode, .mol = o.mol, .arena = gpa, .io = io };
            helper = std.Thread.spawn(.{}, FeatJob.run, .{&job}) catch null;
            if (helper == null) job.run();
        }
        const t1 = Io.Clock.Timestamp.now(io, .awake);
        var net_err: ?anyerror = null;
        for (gmodels, values, widths) |*gm, v, wd| {
            const idx: ?i64 = if (o.command == .fingerprint) o.ffn_block_index else null;
            runner.run(gm, f.graphs, o.batch_size, idx, wd, v[start * wd .. end * wd]) catch |err| {
                net_err = err;
                break;
            };
        }
        t_net += secondsSince(io, t1);
        if (helper) |h| h.join();
        if (net_err) |err| {
            if (end < n) if (job.result) |nf| freeChunk(gpa, nf) else |_| {};
            if (err == error.OutOfMemory) return err;
            return cli.fail("--accelerator {s}: {s} ({t})", .{ o.accelerator.flagName(), runner.ctx.diag.message(), err });
        }
        freeChunk(gpa, f);
        cur = null;
        if (end < n) {
            t_feat += job.seconds;
            cur = try job.result;
        }
    }
    return .{ .feat = t_feat, .net = t_net };
}

// --- output ----------------------------------------------------------------------

/// The shortest text that reads back as the same f32 (empty for NaN, which
/// marks a skipped molecule).
pub fn writeFloat(w: *Io.Writer, x: f32) !void {
    if (std.math.isNan(x)) return;
    const ax = @abs(x);
    if (x == 0 or (ax >= 1e-4 and ax < 1e16)) return w.print("{d}", .{x});
    return w.print("{e}", .{x});
}

fn defaultOutputExt(arena: Allocator, input: []const u8, suffix: []const u8, ext: []const u8) ![]const u8 {
    const stem = if (std.mem.endsWith(u8, input, ".csv")) input[0 .. input.len - 4] else input;
    return std.fmt.allocPrint(arena, "{s}{s}{s}", .{ stem, suffix, ext });
}

fn defaultOutput(arena: Allocator, input: []const u8, suffix: []const u8) ![]const u8 {
    return defaultOutputExt(arena, input, suffix, ".csv");
}

/// `PATH.csv` -> `PATH{insert}.csv`.
fn withStemSuffix(arena: Allocator, path: []const u8, insert: []const u8) ![]const u8 {
    const dot = std.mem.lastIndexOfScalar(u8, path, '.');
    const slash = std.mem.lastIndexOfScalar(u8, path, '/');
    if (dot) |d| if (slash == null or d > slash.?) return std.fmt.allocPrint(arena, "{s}{s}{s}", .{ path[0..d], insert, path[d..] });
    return std.fmt.allocPrint(arena, "{s}{s}", .{ path, insert });
}

/// An output file (`outfile.OutFile`): a regular file is replaced only when
/// complete (a temporary file in its directory, renamed), so that an
/// interrupted or failed run never leaves a truncated file under the final
/// name; devices, FIFOs and the like are written directly. Every `create`
/// is followed by `errdefer out.abort()` and ends in `finish`.
pub const OutputFile = struct {
    of: ?zp.outfile.OutFile = null,
    buf: [64 * 1024]u8 = undefined,
    writer: Io.File.Writer = undefined,

    pub fn create(self: *OutputFile, cli: *Cli, path: []const u8) !void {
        self.of = zp.outfile.OutFile.create(cli.init.gpa, cli.init.io, path) catch |err| return cli.fail("cannot create '{s}': {t}", .{ path, err });
        self.writer = .init(self.of.?.file, cli.init.io, &self.buf);
    }

    pub fn finish(self: *OutputFile, cli: *Cli) !void {
        var of = self.of orelse return;
        self.writer.interface.flush() catch |err| {
            self.abort();
            return err;
        };
        self.of = null;
        of.commit() catch |err| return cli.fail("cannot write '{s}': {t}", .{ of.path, err });
    }

    /// After a failure: the temporary file deleted, the final path left as
    /// it was. Nothing after `finish`.
    pub fn abort(self: *OutputFile) void {
        var of = self.of orelse return;
        self.of = null;
        of.abort();
    }
};

/// `data` written to `path` as an `OutputFile` writes.
pub fn writeFileAtomic(cli: *Cli, path: []const u8, data: []const u8) !void {
    zp.outfile.writeAll(cli.init.gpa, cli.init.io, path, data) catch |err| return cli.fail("cannot write '{s}': {t}", .{ path, err });
}

/// The column names of the predictions: the model's `output_columns`, or
/// `pred_0`, `pred_1`, ...
fn taskNames(arena: Allocator, m: *const Model) ![]const []const u8 {
    if (m.output_columns) |cols| if (cols.len == m.n_tasks) return cols;
    const out = try arena.alloc([]const u8, m.n_tasks);
    for (out, 0..) |*s, t| s.* = try std.fmt.allocPrint(arena, "pred_{d}", .{t});
    return out;
}

/// The extra values of a head, written with `--raw-outputs` after the
/// task's first value.
fn rawSuffixes(p: model_mod.Predictor) []const []const u8 {
    return switch (p) {
        .mve => &.{"_var"},
        .evidential => &.{ "_v", "_alpha", "_beta" },
        .quantile => &.{"_interval"},
        .classification_dirichlet => &.{"_u"},
        else => &.{},
    };
}

fn isMulticlass(m: *const Model) bool {
    return m.predictor == .multiclass or m.predictor == .multiclass_dirichlet;
}

fn headerCell(w: *Io.Writer, first: *bool, parts: []const []const u8) !void {
    if (!first.*) try w.writeByte(',');
    first.* = false;
    var buf: [1024]u8 = undefined;
    var fbs: Io.Writer = .fixed(&buf);
    for (parts) |p| fbs.writeAll(p) catch {};
    try csv.writeField(w, fbs.buffered());
}

fn writeHeaderCells(w: *Io.Writer, m: *const Model, names: []const []const u8, raw: bool, suffix: []const u8, first: *bool) !void {
    const k = m.predictor.valuesPerTask(m.n_classes);
    if (isMulticlass(m) and !raw) {
        for (names) |nm| try headerCell(w, first, &.{ nm, suffix });
        for (names) |nm| try headerCell(w, first, &.{ nm, "_prob", suffix });
        return;
    }
    for (names) |nm| {
        if (isMulticlass(m)) {
            for (0..k) |c| {
                var b: [24]u8 = undefined;
                try headerCell(w, first, &.{ nm, std.fmt.bufPrint(&b, "_class_{d}", .{c}) catch unreachable, suffix });
            }
            continue;
        }
        try headerCell(w, first, &.{ nm, suffix });
        if (raw) for (rawSuffixes(m.predictor)) |s| try headerCell(w, first, &.{ nm, s, suffix });
    }
}

fn cellSeparator(w: *Io.Writer, first: *bool) !void {
    if (!first.*) try w.writeByte(',');
    first.* = false;
}

fn writeValueCells(w: *Io.Writer, m: *const Model, row: []const f32, raw: bool, first: *bool) !void {
    const T = m.n_tasks;
    const k = m.predictor.valuesPerTask(m.n_classes);
    const invalid = row.len > 0 and std.math.isNan(row[0]);
    if (isMulticlass(m) and !raw) {
        // chemprop: the predicted class, then the probabilities as
        // "%.6e" joined by commas.
        for (0..T) |t| {
            try cellSeparator(w, first);
            if (!invalid) try w.print("{d}", .{std.mem.indexOfMax(f32, row[t * k ..][0..k])});
        }
        for (0..T) |t| {
            try cellSeparator(w, first);
            if (invalid) continue;
            try w.writeByte('"');
            for (row[t * k ..][0..k], 0..) |p, c| {
                if (c > 0) try w.writeByte(',');
                try writeSci6(w, p);
            }
            try w.writeByte('"');
        }
        return;
    }
    for (0..T) |t| {
        const n_vals = if (raw) k else 1;
        for (0..n_vals) |j| {
            try cellSeparator(w, first);
            if (!invalid) try writeFloat(w, row[t * k + j]);
        }
    }
}

/// Python's `f"{x:.6e}"`.
pub fn writeSci6(w: *Io.Writer, x: f32) !void {
    var buf: [64]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "{e:.6}", .{@as(f64, x)}) catch unreachable;
    const e = std.mem.indexOfScalar(u8, s, 'e') orelse return w.writeAll(s);
    try w.writeAll(s[0 .. e + 1]);
    var exp = s[e + 1 ..];
    var sign: u8 = '+';
    if (exp.len > 0 and (exp[0] == '-' or exp[0] == '+')) {
        sign = exp[0];
        exp = exp[1..];
    }
    try w.writeByte(sign);
    if (exp.len < 2) try w.writeByte('0');
    try w.writeAll(exp);
}

fn writePredictions(cli: *Cli, o: *const Options, input: *const Input, models: []Model, values: []const []f32) !void {
    const arena = cli.init.arena.allocator();
    const m0 = &models[0];
    const width = m0.outputSize();
    const n = input.rows.len;
    // Ensemble mean.
    const mean = try arena.alloc(f32, n * width);
    @memset(mean, 0);
    for (values) |v| for (mean, v) |*a, b| {
        a.* += b;
    };
    const count: f32 = @floatFromInt(values.len);
    for (mean) |*a| a.* /= count;

    const path = o.output orelse try defaultOutput(arena, o.input.?, "_preds");
    const names = try taskNames(arena, m0);
    try writePredictionFile(cli, o, input, m0, path, &.{mean}, names, &.{""});
    if (models.len > 1) {
        const suffixes = try arena.alloc([]const u8, models.len);
        for (suffixes, 0..) |*s, i| s.* = try std.fmt.allocPrint(arena, "_model_{d}", .{i});
        try writePredictionFile(cli, o, input, m0, try withStemSuffix(arena, path, "_individual"), values, names, suffixes);
    }
}

fn writePredictionFile(cli: *Cli, o: *const Options, input: *const Input, m: *const Model, path: []const u8, sets: []const []const f32, names: []const []const u8, suffixes: []const []const u8) !void {
    var out: OutputFile = .{};
    try out.create(cli, path);
    errdefer out.abort();
    const w = &out.writer.interface;
    const width = m.outputSize();
    var n_cols: usize = 0;
    for (input.rows) |r| n_cols = @max(n_cols, r.len);
    if (input.header) |h| n_cols = @max(n_cols, h.len);
    var first = true;
    for (0..n_cols) |c| {
        try cellSeparator(w, &first);
        if (input.header) |h| {
            if (c < h.len) try csv.writeField(w, h[c]);
        } else try w.print("{d}", .{c});
    }
    for (suffixes) |s| try writeHeaderCells(w, m, names, o.raw_outputs, s, &first);
    try w.writeByte('\n');
    for (input.rows, 0..) |r, i| {
        first = true;
        for (0..n_cols) |c| {
            try cellSeparator(w, &first);
            if (c < r.len) try csv.writeField(w, r[c]);
        }
        for (sets) |vals| try writeValueCells(w, m, vals[i * width ..][0..width], o.raw_outputs, &first);
        try w.writeByte('\n');
    }
    try out.finish(cli);
}

fn writeFingerprints(cli: *Cli, o: *const Options, values: []const []f32, widths: []const usize) !void {
    const arena = cli.init.arena.allocator();
    const use_npy = o.fp_format == .npy or (o.fp_format == .auto and o.output != null and std.mem.endsWith(u8, o.output.?, ".npy"));
    if (use_npy) {
        const base = o.output orelse try defaultOutputExt(arena, o.input.?, "_fps", ".npy");
        for (values, widths, 0..) |v, wd, mi| {
            const path = if (values.len == 1)
                base
            else
                try withStemSuffix(arena, base, try std.fmt.allocPrint(arena, "_{d}", .{mi}));
            var out: OutputFile = .{};
            try out.create(cli, path);
            errdefer out.abort();
            const rows = if (wd == 0) 0 else v.len / wd;
            try zp.npy.writeF32(&out.writer.interface, rows, wd, v);
            try out.finish(cli);
        }
        return;
    }
    const base = o.output orelse try defaultOutput(arena, o.input.?, "_fps");
    for (values, widths, 0..) |v, wd, mi| {
        const path = try withStemSuffix(arena, base, try std.fmt.allocPrint(arena, "_{d}", .{mi}));
        var out: OutputFile = .{};
        try out.create(cli, path);
        errdefer out.abort();
        const w = &out.writer.interface;
        for (0..wd) |c| {
            if (c > 0) try w.writeByte(',');
            try w.print("fp_{d}", .{c});
        }
        try w.writeByte('\n');
        const rows = if (wd == 0) 0 else v.len / wd;
        for (0..rows) |i| {
            for (v[i * wd ..][0..wd], 0..) |x, c| {
                if (c > 0) try w.writeByte(',');
                try writeFloat(w, x);
            }
            try w.writeByte('\n');
        }
        try out.finish(cli);
    }
}

// --- featurize ---------------------------------------------------------------------

/// One line per input line: the line number (from 0), `ok`, atom and edge
/// counts, V and E as sparse rows (`col:value` pairs joined by spaces,
/// rows by `;`), then `edge_index[0]`, `edge_index[1]` and
/// `rev_edge_index`; or the line number, `err` and the message.
fn runFeaturize(cli: *Cli, o: *Options) !u8 {
    const gpa = cli.init.gpa;
    const mode = o.atom_mode orelse .v2;
    const smiles = try readSmilesLines(cli, o.input.?);
    var pool = try zchem.parallel.Pool.init(gpa, cli.init.io, o.threads);
    defer pool.deinit();
    var out: OutputFile = .{};
    const to_file = o.output != null;
    if (to_file) try out.create(cli, o.output.?);
    errdefer out.abort();
    const w = if (to_file) &out.writer.interface else cli.stdout;
    const chunk = 8192;
    var start: usize = 0;
    while (start < smiles.len) : (start += chunk) {
        const end = @min(smiles.len, start + chunk);
        const f = try featurizeAll(gpa, &pool, smiles[start..end], mode, o.mol, gpa);
        defer freeChunk(gpa, f);
        for (f.graphs, f.errors, start..) |g, e, i| {
            if (g) |gg| {
                try w.print("{d}\tok\t{d}\t{d}\t", .{ i, gg.n_atoms, gg.n_edges });
                try writeSparse(w, gg.V, gg.d_v);
                try w.writeByte('\t');
                try writeSparse(w, gg.E, gg.d_e);
                for ([_][]const u32{ gg.src, gg.dst, gg.rev }) |list| {
                    try w.writeByte('\t');
                    for (list, 0..) |x, k| {
                        if (k > 0) try w.writeByte(',');
                        try w.print("{d}", .{x});
                    }
                }
                try w.writeByte('\n');
            } else try w.print("{d}\terr\t{s}\n", .{ i, e.? });
        }
        pool.reset();
    }
    if (to_file) try out.finish(cli);
    return 0;
}

fn writeSparse(w: *Io.Writer, data: []const f32, cols: usize) !void {
    var i: usize = 0;
    var r: usize = 0;
    while (i < data.len) : (i += cols) {
        if (r > 0) try w.writeByte(';');
        r += 1;
        var first = true;
        for (data[i..][0..cols], 0..) |x, c| {
            if (x == 0) continue;
            if (!first) try w.writeByte(' ');
            first = false;
            try w.print("{d}:", .{c});
            try writeFloat(w, x);
        }
    }
}

test "number formats" {
    var buf: [64]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    try writeSci6(&w, 0.5);
    try std.testing.expectEqualStrings("5.000000e-01", w.buffered());
    var w2: Io.Writer = .fixed(&buf);
    try writeFloat(&w2, 0.12011);
    try std.testing.expectEqualStrings("0.12011", w2.buffered());
}

test {
    _ = cli_train;
}
