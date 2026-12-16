//! C ABI shared library interface (`libzprop`) for Python / native callers.
//!
//! Keeps model weights, parallel featurization pool, CPU workspaces, and GPU
//! state (`gpu.Context`, `gpu_model.Model`, `gpu_model.Runner`) resident across
//! calls and writes predictions/embeddings directly into caller-provided `f32`
//! buffers with zero intermediate copy.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const zchem = @import("zchem");
const zp = @import("zprop");

const gpa = std.heap.c_allocator;

threadlocal var tl_err: [512]u8 = @splat(0);

fn setErr(comptime fmt: []const u8, args: anytype) void {
    const s = std.fmt.bufPrint(tl_err[0 .. tl_err.len - 1], fmt, args) catch tl_err[0 .. tl_err.len - 1];
    tl_err[s.len] = 0;
}

fn clearErr() void {
    tl_err[0] = 0;
}

const Featurized = struct {
    graphs: []?zp.featurize.MolGraph,
    errors: []?[]const u8,
};

fn featurizeAll(
    pool: *zchem.parallel.Pool,
    smiles: []const []const u8,
    mode: zp.featurize.AtomMode,
    mol_opts: zp.featurize.MolOptions,
    arena: Allocator,
) !Featurized {
    const graphs = try arena.alloc(?zp.featurize.MolGraph, smiles.len);
    errdefer arena.free(graphs);
    const errors = try arena.alloc(?[]const u8, smiles.len);
    errdefer arena.free(errors);
    const Ctx = struct {
        smiles: []const []const u8,
        graphs: []?zp.featurize.MolGraph,
        errors: []?[]const u8,
        mode: zp.featurize.AtomMode,
        mol_opts: zp.featurize.MolOptions,

        fn body(c: *const @This(), w: *zchem.parallel.Worker, i: usize) void {
            var diag: zchem.Diagnostic = .{};
            c.graphs[i] = null;
            c.errors[i] = null;
            if (zp.featurize.fromSmiles(gpa, c.smiles[i], c.mode, c.mol_opts, &diag)) |g| {
                c.graphs[i] = g;
            } else |err| {
                c.errors[i] = std.fmt.allocPrint(
                    w.allocator(),
                    "{t}{s}{s}",
                    .{ err, if (diag.message.len > 0) ": " else "", diag.message },
                ) catch "OutOfMemory";
            }
        }
    };
    const ctx: Ctx = .{
        .smiles = smiles,
        .graphs = graphs,
        .errors = errors,
        .mode = mode,
        .mol_opts = mol_opts,
    };
    pool.forEach(smiles.len, .{}, &ctx, Ctx.body);
    return .{ .graphs = graphs, .errors = errors };
}

fn freeChunk(f: Featurized) void {
    for (f.graphs) |*g| if (g.*) |*x| x.deinit(gpa);
    gpa.free(f.graphs);
    gpa.free(f.errors);
}

const FeatJob = struct {
    pool: *zchem.parallel.Pool,
    smiles: []const []const u8,
    mode: zp.featurize.AtomMode,
    mol: zp.featurize.MolOptions,
    result: anyerror!Featurized = error.NotRun,

    fn run(job: *FeatJob) void {
        job.result = featurizeAll(job.pool, job.smiles, job.mode, job.mol, gpa);
    }
};

pub const ZpropModel = struct {
    threaded: Io.Threaded,
    model: zp.model.Model,
    pool: zchem.parallel.Pool,
    mol_opts: zp.featurize.MolOptions,
    ws: []zp.model.Workspace,
    batches: []zp.featurize.BatchGraph,
    tmp_out: []std.ArrayList(f32),
    gctx: ?*zp.gpu.Context = null,
    gmodel: ?zp.gpu_model.Model = null,
    runner: ?zp.gpu_model.Runner = null,
    device_buf: [16]u8 = @splat(0),
    agg_buf: [32]u8 = @splat(0),
    busy: std.atomic.Value(bool) = .init(false),

    fn deinit(self: *ZpropModel) void {
        if (self.runner) |*r| r.deinit();
        if (self.gmodel) |*gm| gm.deinit();
        if (self.gctx) |c| c.deinit();
        for (self.ws, self.batches, self.tmp_out) |*w, *b, *o| {
            w.deinit(gpa);
            b.deinit(gpa);
            o.deinit(gpa);
        }
        gpa.free(self.ws);
        gpa.free(self.batches);
        gpa.free(self.tmp_out);
        self.model.deinit();
        self.pool.deinit();
        self.threaded.deinit();
        gpa.destroy(self);
    }
};

pub export fn zprop_last_error() callconv(.c) [*:0]const u8 {
    return @ptrCast(&tl_err);
}

fn copyTag(buf: []u8, text: []const u8) void {
    const n = @min(buf.len - 1, text.len);
    @memcpy(buf[0..n], text[0..n]);
    buf[n] = 0;
}

/// Loads a Chemprop v2 / baby-chemeleon `.pt` or `.ckpt` file into resident memory.
///
/// `device`: 0=cpu, 1=auto, 2=gpu, 3=cuda, 4=metal
/// `precision`: 0=fp32, 1=tf32, 2=bf16
/// `threads`: 0=auto, >0=N worker threads
pub export fn zprop_model_load(
    path_ptr: ?[*:0]const u8,
    device: c_int,
    precision: c_int,
    threads: c_int,
    keep_h: c_int,
    ignore_stereo: c_int,
) callconv(.c) ?*ZpropModel {
    clearErr();
    const p_raw = path_ptr orelse {
        setErr("model path is null", .{});
        return null;
    };
    const path = std.mem.span(p_raw);
    if (!(std.mem.endsWith(u8, path, ".pt") or std.mem.endsWith(u8, path, ".ckpt"))) {
        setErr("'{s}': expected a .pt or .ckpt file", .{path});
        return null;
    }
    const prec: zp.gpu.Precision = switch (precision) {
        0 => .fp32,
        1 => .tf32,
        2 => .bf16,
        else => {
            setErr("unknown precision code {d} (0=fp32, 1=tf32, 2=bf16)", .{precision});
            return null;
        },
    };
    if (device < 0 or device > 4) {
        setErr("unknown device code {d} (0=cpu, 1=auto, 2=gpu, 3=cuda, 4=metal)", .{device});
        return null;
    }
    if (device == 0 and prec != .fp32) {
        setErr("--precision {t} requires a CUDA GPU (not cpu)", .{prec});
        return null;
    }
    if (threads < 0) {
        setErr("threads must be >= 0 (got {d})", .{threads});
        return null;
    }

    const h = gpa.create(ZpropModel) catch {
        setErr("OutOfMemory", .{});
        return null;
    };
    h.* = .{
        .threaded = .init(gpa, .{}),
        .model = undefined,
        .pool = undefined,
        .mol_opts = .{
            .keep_h = keep_h != 0,
            .ignore_stereo = ignore_stereo != 0,
        },
        .ws = &.{},
        .batches = &.{},
        .tmp_out = &.{},
    };
    errdefer {
        h.threaded.deinit();
        gpa.destroy(h);
    }

    const io = h.threaded.io();
    const bytes = Io.Dir.cwd().readFileAlloc(io, path, gpa, .unlimited) catch |err| {
        setErr("cannot read '{s}': {t}", .{ path, err });
        return null;
    };
    defer gpa.free(bytes);

    var diag: zp.model.Diagnostic = .{};
    h.model = zp.model.load(gpa, bytes, .{}, &diag) catch |err| {
        setErr("'{s}': {s} ({t})", .{ path, diag.message(), err });
        return null;
    };
    errdefer h.model.deinit();

    h.pool = zchem.parallel.Pool.init(gpa, io, @intCast(threads)) catch |err| {
        setErr("failed to create thread pool: {t}", .{err});
        return null;
    };
    errdefer h.pool.deinit();

    const nw = h.pool.threadCount();
    h.ws = gpa.alloc(zp.model.Workspace, nw) catch {
        setErr("OutOfMemory", .{});
        return null;
    };
    errdefer gpa.free(h.ws);
    h.batches = gpa.alloc(zp.featurize.BatchGraph, nw) catch {
        setErr("OutOfMemory", .{});
        return null;
    };
    errdefer gpa.free(h.batches);
    h.tmp_out = gpa.alloc(std.ArrayList(f32), nw) catch {
        setErr("OutOfMemory", .{});
        return null;
    };
    errdefer gpa.free(h.tmp_out);
    for (h.ws, h.batches, h.tmp_out) |*w, *b, *o| {
        w.* = .{};
        b.* = .init(h.model.d_v, h.model.d_e);
        o.* = .empty;
    }
    errdefer for (h.ws, h.batches, h.tmp_out) |*w, *b, *o| {
        w.deinit(gpa);
        b.deinit(gpa);
        o.deinit(gpa);
    };

    if (device != 0) {
        const backend: zp.gpu.Backend = switch (device) {
            1, 2 => .auto,
            3 => .cuda,
            4 => .metal,
            else => unreachable,
        };
        var gdiag: zp.gpu.Diag = .{};
        if (zp.gpu.Context.initWith(gpa, backend, &gdiag)) |ctx| {
            h.gctx = ctx;
            errdefer if (h.gctx) |c| c.deinit();
            ctx.setPrecision(prec) catch |err| {
                setErr("precision {t}: {s} ({t})", .{ prec, ctx.diag.message(), err });
                return null;
            };
            h.gmodel = zp.gpu_model.Model.init(ctx, gpa, &h.model) catch |err| {
                setErr("gpu model init failed: {s} ({t})", .{ ctx.diag.message(), err });
                return null;
            };
            errdefer if (h.gmodel) |*gm| gm.deinit();
            h.runner = zp.gpu_model.Runner.init(ctx, gpa, h.model.d_v, h.model.d_e);
            errdefer if (h.runner) |*r| r.deinit();
            const bname = ctx.dev.backendName();
            if (std.ascii.eqlIgnoreCase(bname, "CUDA")) {
                copyTag(&h.device_buf, "cuda");
            } else if (std.ascii.eqlIgnoreCase(bname, "Metal")) {
                copyTag(&h.device_buf, "metal");
            } else {
                copyTag(&h.device_buf, bname);
            }
        } else |err| {
            if (device == 1 and zp.gpu.isUnavailable(err) and prec == .fp32) {
                copyTag(&h.device_buf, "cpu");
            } else {
                setErr("GPU init failed: {s} ({t})", .{ gdiag.message(), err });
                return null;
            }
        }
    } else {
        copyTag(&h.device_buf, "cpu");
    }

    copyTag(&h.agg_buf, @tagName(h.model.agg));
    return h;
}

pub export fn zprop_model_free(handle: ?*ZpropModel) callconv(.c) void {
    if (handle) |h| h.deinit();
}

pub export fn zprop_model_d_h(handle: ?*const ZpropModel) callconv(.c) usize {
    return if (handle) |h| h.model.d_h else 0;
}

pub export fn zprop_model_depth(handle: ?*const ZpropModel) callconv(.c) usize {
    return if (handle) |h| h.model.depth else 0;
}

pub export fn zprop_model_is_encoder_only(handle: ?*const ZpropModel) callconv(.c) c_int {
    return if (handle) |h| @intFromBool(h.model.is_encoder_only) else 0;
}

pub export fn zprop_model_n_tasks(handle: ?*const ZpropModel) callconv(.c) usize {
    return if (handle) |h| h.model.n_tasks else 0;
}

pub export fn zprop_model_output_size(handle: ?*const ZpropModel) callconv(.c) usize {
    return if (handle) |h| h.model.outputSize() else 0;
}

pub export fn zprop_model_encoding_size(handle: ?*const ZpropModel, ffn_block_index: i64) callconv(.c) usize {
    return if (handle) |h| h.model.encodingSize(ffn_block_index) else 0;
}

pub export fn zprop_model_mp_type(handle: ?*const ZpropModel) callconv(.c) [*:0]const u8 {
    return if (handle) |h| @tagName(h.model.mp_type).ptr else "";
}

pub export fn zprop_model_agg_type(handle: ?*const ZpropModel) callconv(.c) [*:0]const u8 {
    return if (handle) |h| @ptrCast(&h.agg_buf) else "";
}

pub export fn zprop_model_device_name(handle: ?*const ZpropModel) callconv(.c) [*:0]const u8 {
    return if (handle) |h| @ptrCast(&h.device_buf) else "";
}

fn splitSmiles(buf: [*]const u8, len: usize, n: usize) ![]const []const u8 {
    if (len == 0 or buf[len - 1] != 0) return error.InvalidPacking;
    const raw = buf[0..len];
    const out = try gpa.alloc([]const u8, n);
    errdefer gpa.free(out);
    var pos: usize = 0;
    var count: usize = 0;
    while (pos < len) {
        const rel = std.mem.indexOfScalarPos(u8, raw, pos, 0) orelse return error.InvalidPacking;
        if (count >= n) return error.InvalidCount;
        out[count] = raw[pos..rel];
        count += 1;
        pos = rel + 1;
    }
    if (count != n) return error.InvalidCount;
    return out;
}

fn runCpuBatch(
    h: *ZpropModel,
    f: Featurized,
    batch_size: usize,
    width: usize,
    encode_idx: ?i64,
    dest: []f32,
) !void {
    const n_batches = (f.graphs.len + batch_size - 1) / batch_size;
    const Ctx = struct {
        h: *ZpropModel,
        f: Featurized,
        batch_size: usize,
        width: usize,
        encode_idx: ?i64,
        dest: []f32,
        failed: std.atomic.Value(bool) = .init(false),

        fn body(c: *@This(), w: *zchem.parallel.Worker, b: usize) void {
            c.batch(w.id, b) catch c.failed.store(true, .monotonic);
        }

        fn batch(c: *@This(), id: usize, b: usize) !void {
            const g = &c.h.batches[id];
            g.clear();
            const lo = b * c.batch_size;
            const hi = @min(lo + c.batch_size, c.f.graphs.len);
            for (c.f.graphs[lo..hi]) |*mg| if (mg.*) |*x| try g.append(gpa, x);
            if (g.n_mols == 0) return;
            const out = &c.h.tmp_out[id];
            out.clearRetainingCapacity();
            try out.resize(gpa, g.n_mols * c.width);
            if (c.encode_idx) |idx| {
                try zp.model.encode(&c.h.model, gpa, &c.h.ws[id], g, idx, out.items);
            } else {
                try zp.model.predict(&c.h.model, gpa, &c.h.ws[id], g, out.items);
            }
            var k: usize = 0;
            for (c.f.graphs[lo..hi], lo..) |mg, i| {
                if (mg == null) continue;
                @memcpy(c.dest[i * c.width ..][0..c.width], out.items[k * c.width ..][0..c.width]);
                k += 1;
            }
        }
    };
    var ctx: Ctx = .{
        .h = h,
        .f = f,
        .batch_size = batch_size,
        .width = width,
        .encode_idx = encode_idx,
        .dest = dest,
    };
    h.pool.forEach(n_batches, .{}, &ctx, Ctx.body);
    if (ctx.failed.load(.monotonic)) return error.OutOfMemory;
}

fn runInference(
    handle: ?*ZpropModel,
    smiles_buf: ?[*]const u8,
    smiles_len: usize,
    n_smiles: usize,
    encode_idx: ?i64,
    batch_size: usize,
    skip_invalid: c_int,
    out_ptr: ?[*]f32,
    out_len: usize,
    valid_mask_ptr: ?[*]u8,
) c_int {
    clearErr();
    const h = handle orelse {
        setErr("model handle is null", .{});
        return -1;
    };
    if (h.busy.swap(true, .acq_rel)) {
        setErr("concurrent call on the same zprop.Model is not supported", .{});
        return -1;
    }
    defer h.busy.store(false, .release);

    if (encode_idx == null and h.model.is_encoder_only) {
        setErr("model is encoder-only; call fingerprint() instead of predict()", .{});
        return -1;
    }
    if (encode_idx) |idx| if (h.model.is_encoder_only and idx > 0) {
        setErr("encoder-only checkpoint has no FFN blocks (ffn_block_index must be <= 0)", .{});
        return -1;
    };
    if (batch_size == 0) {
        setErr("batch_size must be >= 1", .{});
        return -1;
    }
    const width = if (encode_idx) |idx| h.model.encodingSize(idx) else h.model.outputSize();
    const want_len = std.math.mul(usize, n_smiles, width) catch {
        setErr("output size overflow", .{});
        return -1;
    };
    if (out_len != want_len) {
        setErr("output length mismatch: got {d}, expected {d}", .{ out_len, want_len });
        return -1;
    }
    if (n_smiles == 0) return 0;

    const s_ptr = smiles_buf orelse {
        setErr("smiles_buf is null for n_smiles={d}", .{n_smiles});
        return -1;
    };
    const o_ptr = out_ptr orelse {
        setErr("out_ptr is null for out_len={d}", .{out_len});
        return -1;
    };

    const smiles = splitSmiles(s_ptr, smiles_len, n_smiles) catch |err| {
        setErr("invalid packed smiles buffer: {t}", .{err});
        return -1;
    };
    defer gpa.free(smiles);

    const out = o_ptr[0..out_len];
    @memset(out, std.math.nan(f32));
    const mask: ?[]u8 = if (valid_mask_ptr) |vp| blk: {
        const sl = vp[0..n_smiles];
        @memset(sl, 1);
        break :blk sl;
    } else null;

    if (h.runner) |*runner| {
        const gm = &h.gmodel.?;
        const chunk: usize = 16384;
        var job: FeatJob = .{
            .pool = &h.pool,
            .smiles = smiles[0..@min(n_smiles, chunk)],
            .mode = h.model.atom_mode,
            .mol = h.mol_opts,
        };
        job.run();
        var cur: Featurized = job.result catch |err| {
            setErr("featurization failed: {t}", .{err});
            return -1;
        };
        var start: usize = 0;
        while (start < n_smiles) : (start += chunk) {
            const end = @min(n_smiles, start + chunk);
            const f = cur;
            var bad_err: ?struct { row: usize, msg: []const u8 } = null;
            for (f.errors, start..) |e, i| {
                const msg = e orelse continue;
                if (skip_invalid == 0) {
                    bad_err = .{ .row = i + 1, .msg = msg };
                    break;
                }
                if (mask) |mk| mk[i] = 0;
            }
            if (bad_err) |b| {
                setErr("row {d}: cannot read SMILES '{s}': {s}", .{ b.row, smiles[b.row - 1], b.msg });
                h.pool.reset();
                freeChunk(f);
                return -1;
            }
            h.pool.reset();

            var helper: ?std.Thread = null;
            if (end < n_smiles) {
                job = .{
                    .pool = &h.pool,
                    .smiles = smiles[end..@min(n_smiles, end + chunk)],
                    .mode = h.model.atom_mode,
                    .mol = h.mol_opts,
                };
                helper = std.Thread.spawn(.{}, FeatJob.run, .{&job}) catch null;
                if (helper == null) job.run();
            }

            var net_err: ?anyerror = null;
            runner.run(gm, f.graphs, batch_size, encode_idx, width, out[start * width .. end * width]) catch |err| {
                net_err = err;
            };
            if (helper) |th| th.join();
            freeChunk(f);

            if (net_err) |err| {
                if (end < n_smiles) if (job.result) |nf| freeChunk(nf) else |_| {};
                h.pool.reset();
                setErr("GPU execution failed: {s} ({t})", .{ runner.ctx.diag.message(), err });
                return -1;
            }
            if (end < n_smiles) {
                cur = job.result catch |err| {
                    setErr("featurization failed: {t}", .{err});
                    return -1;
                };
            }
        }
    } else {
        const chunk: usize = 8192;
        var start: usize = 0;
        while (start < n_smiles) : (start += chunk) {
            const end = @min(n_smiles, start + chunk);
            const f = featurizeAll(&h.pool, smiles[start..end], h.model.atom_mode, h.mol_opts, gpa) catch |err| {
                h.pool.reset();
                setErr("featurization failed: {t}", .{err});
                return -1;
            };
            defer {
                freeChunk(f);
                h.pool.reset();
            }
            for (f.errors, start..) |e, i| {
                const msg = e orelse continue;
                if (skip_invalid == 0) {
                    setErr("row {d}: cannot read SMILES '{s}': {s}", .{ i + 1, smiles[i], msg });
                    return -1;
                }
                if (mask) |mk| mk[i] = 0;
            }
            runCpuBatch(h, f, batch_size, width, encode_idx, out[start * width .. end * width]) catch |err| {
                setErr("CPU execution failed: {t}", .{err});
                return -1;
            };
        }
    }
    return 0;
}

pub export fn zprop_fingerprint(
    handle: ?*ZpropModel,
    smiles_buf: ?[*]const u8,
    smiles_len: usize,
    n_smiles: usize,
    ffn_block_index: i64,
    batch_size: usize,
    skip_invalid: c_int,
    out_ptr: ?[*]f32,
    out_len: usize,
    valid_mask_ptr: ?[*]u8,
) callconv(.c) c_int {
    return runInference(handle, smiles_buf, smiles_len, n_smiles, ffn_block_index, batch_size, skip_invalid, out_ptr, out_len, valid_mask_ptr);
}

pub export fn zprop_predict(
    handle: ?*ZpropModel,
    smiles_buf: ?[*]const u8,
    smiles_len: usize,
    n_smiles: usize,
    batch_size: usize,
    skip_invalid: c_int,
    out_ptr: ?[*]f32,
    out_len: usize,
    valid_mask_ptr: ?[*]u8,
) callconv(.c) c_int {
    return runInference(handle, smiles_buf, smiles_len, n_smiles, null, batch_size, skip_invalid, out_ptr, out_len, valid_mask_ptr);
}
