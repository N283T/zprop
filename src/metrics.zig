//! chemprop's evaluation metrics (`chemprop/nn/metrics.py`, the
//! torchmetrics classes it wraps), for validation and test.
//!
//! chemprop evaluates them two ways (`chemprop/cli/train.py`,
//! `models/model.py`):
//! - validation (`val/<metric>`, every epoch): one state over all present
//!   (row, task) entries, all tasks pooled; the MCC metrics are per task
//!   then averaged;
//! - test (`test/<metric>`): every task on its own present rows, then the
//!   unweighted mean over tasks.
//! Row and task weights are ignored by both.

const std = @import("std");
const net = @import("net.zig");

pub const Metric = enum {
    mse,
    mae,
    rmse,
    r2,
    roc,
    prc,
    accuracy,
    f1,
    binary_mcc,
    multiclass_mcc,

    /// chemprop's name (`--metrics`, `val/<name>`).
    pub fn name(self: Metric) []const u8 {
        return switch (self) {
            .binary_mcc => "binary-mcc",
            .multiclass_mcc => "multiclass-mcc",
            else => @tagName(self),
        };
    }

    pub fn parse(text: []const u8) ?Metric {
        for (std.enums.values(Metric)) |m| if (std.mem.eql(u8, m.name(), text)) return m;
        return null;
    }

    /// Whether checkpointing and early stopping keep the largest value.
    /// chemprop's `prc` has `higher_is_better = None`, which it reads as
    /// "smaller is better" and so keeps the epoch with the worst PR AUC;
    /// zchemprop keeps the best one (a deliberate difference).
    pub fn higherIsBetter(self: Metric) bool {
        return switch (self) {
            .mse, .mae, .rmse => false,
            else => true,
        };
    }

    pub fn fitsTask(self: Metric, t: net.Task) bool {
        return switch (self) {
            .mse, .mae, .rmse, .r2 => t == .regression,
            .roc, .prc, .accuracy, .f1, .binary_mcc => t == .classification,
            .multiclass_mcc => t == .multiclass,
        };
    }

    /// chemprop's default metric of a task type.
    pub fn default(t: net.Task) Metric {
        return switch (t) {
            .regression => .mse,
            .classification => .roc,
            .multiclass => .multiclass_mcc,
        };
    }
};

/// Predictions and targets of a set: `preds` is `n x t` (`n x t x k`
/// probabilities for multiclass), `targets` `n x t` with NaN for missing.
pub const Data = struct {
    preds: []const f64,
    targets: []const f32,
    n: usize,
    t: usize,
    k: usize = 1,
};

/// `val/<metric>`: pooled over tasks (MCC: per task, then the mean).
pub fn pooled(gpa: std.mem.Allocator, m: Metric, d: Data) !f64 {
    switch (m) {
        .binary_mcc, .multiclass_mcc => return taskMean(gpa, m, d),
        else => {},
    }
    var p: std.ArrayList(f64) = .empty;
    defer p.deinit(gpa);
    var y: std.ArrayList(f64) = .empty;
    defer y.deinit(gpa);
    for (0..d.n * d.t) |i| {
        if (std.math.isNan(d.targets[i])) continue;
        try p.append(gpa, d.preds[i]);
        try y.append(gpa, d.targets[i]);
    }
    return single(gpa, m, p.items, y.items);
}

/// `test/<metric>`: each task alone, then the unweighted mean over tasks.
pub fn taskMean(gpa: std.mem.Allocator, m: Metric, d: Data) !f64 {
    var s: f64 = 0;
    for (0..d.t) |k| s += try task(gpa, m, d, k);
    return s / @as(f64, @floatFromInt(d.t));
}

/// The metric of task `k` alone.
pub fn task(gpa: std.mem.Allocator, m: Metric, d: Data, k: usize) !f64 {
    if (m == .multiclass_mcc) return multiclassMcc(d, k);
    if (m == .binary_mcc) return binaryMcc(d, k);
    var p: std.ArrayList(f64) = .empty;
    defer p.deinit(gpa);
    var y: std.ArrayList(f64) = .empty;
    defer y.deinit(gpa);
    for (0..d.n) |i| {
        const v = d.targets[i * d.t + k];
        if (std.math.isNan(v)) continue;
        try p.append(gpa, d.preds[i * d.t + k]);
        try y.append(gpa, v);
    }
    return single(gpa, m, p.items, y.items);
}

fn single(gpa: std.mem.Allocator, m: Metric, p: []const f64, y: []const f64) !f64 {
    const n: f64 = @floatFromInt(p.len);
    switch (m) {
        .mse, .rmse => {
            var s: f64 = 0;
            for (p, y) |a, b| s += (a - b) * (a - b);
            return if (m == .mse) s / n else @sqrt(s / n);
        },
        .mae => {
            var s: f64 = 0;
            for (p, y) |a, b| s += @abs(a - b);
            return s / n;
        },
        .r2 => {
            // torchmetrics: tss = sum y^2 - sum y * mean y.
            var sy: f64 = 0;
            var syy: f64 = 0;
            var rss: f64 = 0;
            for (p, y) |a, b| {
                sy += b;
                syy += b * b;
                rss += (b - a) * (b - a);
            }
            const tss = syy - sy * (sy / n);
            return 1 - rss / tss;
        },
        .roc => return try auroc(gpa, p, y),
        .prc => return try auprc(gpa, p, y),
        .accuracy, .f1 => {
            var tp: f64 = 0;
            var fp: f64 = 0;
            var tn: f64 = 0;
            var fn_: f64 = 0;
            for (p, y) |a, b| {
                const pos = a > 0.5;
                const truth = b > 0.5;
                if (pos and truth) tp += 1 else if (pos) fp += 1 else if (truth) fn_ += 1 else tn += 1;
            }
            if (m == .accuracy) return (tp + tn) / n;
            const den = 2 * tp + fp + fn_;
            return if (den == 0) 0 else 2 * tp / den;
        },
        .binary_mcc, .multiclass_mcc => unreachable,
    }
}

/// Indices of `p` by descending value (ties in any order: the curves only
/// use the points where the value changes).
fn sortedDesc(gpa: std.mem.Allocator, p: []const f64) ![]u32 {
    const idx = try gpa.alloc(u32, p.len);
    for (idx, 0..) |*x, i| x.* = @intCast(i);
    std.sort.pdq(u32, idx, p, struct {
        fn lt(v: []const f64, a: u32, b: u32) bool {
            return v[a] > v[b];
        }
    }.lt);
    return idx;
}

/// Cumulative true and false positives at each distinct threshold
/// (torchmetrics' `_binary_clf_curve`).
fn clfCurve(gpa: std.mem.Allocator, p: []const f64, y: []const f64) !struct { tps: []f64, fps: []f64 } {
    const idx = try sortedDesc(gpa, p);
    defer gpa.free(idx);
    var tps: std.ArrayList(f64) = .empty;
    errdefer tps.deinit(gpa);
    var fps: std.ArrayList(f64) = .empty;
    errdefer fps.deinit(gpa);
    var tp: f64 = 0;
    var fp: f64 = 0;
    for (idx, 0..) |i, j| {
        if (y[i] > 0.5) tp += 1 else fp += 1;
        if (j + 1 == idx.len or p[idx[j + 1]] != p[i]) {
            try tps.append(gpa, tp);
            try fps.append(gpa, fp);
        }
    }
    return .{ .tps = try tps.toOwnedSlice(gpa), .fps = try fps.toOwnedSlice(gpa) };
}

/// torchmetrics' exact `BinaryAUROC`: 0 when only one class is present.
pub fn auroc(gpa: std.mem.Allocator, p: []const f64, y: []const f64) !f64 {
    if (p.len == 0) return std.math.nan(f64);
    const c = try clfCurve(gpa, p, y);
    defer gpa.free(c.tps);
    defer gpa.free(c.fps);
    const tp_total = c.tps[c.tps.len - 1];
    const fp_total = c.fps[c.fps.len - 1];
    if (tp_total == 0 or fp_total == 0) return 0;
    var area: f64 = 0;
    var x0: f64 = 0;
    var y0: f64 = 0;
    for (c.tps, c.fps) |tp, fp| {
        const x1 = fp / fp_total;
        const y1 = tp / tp_total;
        area += (x1 - x0) * (y0 + y1) / 2;
        x0 = x1;
        y0 = y1;
    }
    return area;
}

/// torchmetrics' `BinaryPrecisionRecallCurve` and `auc`: the trapezoid
/// under the precision-recall points, from recall 0 (precision 1) up.
pub fn auprc(gpa: std.mem.Allocator, p: []const f64, y: []const f64) !f64 {
    if (p.len == 0) return std.math.nan(f64);
    const c = try clfCurve(gpa, p, y);
    defer gpa.free(c.tps);
    defer gpa.free(c.fps);
    const tp_total = c.tps[c.tps.len - 1];
    if (tp_total == 0) return std.math.nan(f64);
    // Points in decreasing threshold order are increasing recall; torch
    // reverses them and appends (recall 0, precision 1), then integrates
    // with direction -1, which equals this forward sum.
    var area: f64 = 0;
    var r0: f64 = 0;
    var p0: f64 = 1;
    for (c.tps, c.fps) |tp, fp| {
        const r1 = tp / tp_total;
        const p1 = tp / (tp + fp);
        area += (r1 - r0) * (p0 + p1) / 2;
        r0 = r1;
        p0 = p1;
    }
    return area;
}

/// chemprop's soft binary MCC of task `k`: counts from probabilities.
fn binaryMcc(d: Data, k: usize) f64 {
    var tp: f64 = 0;
    var fp: f64 = 0;
    var tn: f64 = 0;
    var fn_: f64 = 0;
    for (0..d.n) |i| {
        const y = d.targets[i * d.t + k];
        if (std.math.isNan(y)) continue;
        const p = d.preds[i * d.t + k];
        const yy: f64 = y;
        tp += yy * p;
        fp += (1 - yy) * p;
        tn += (1 - yy) * (1 - p);
        fn_ += yy * (1 - p);
    }
    return (tp * tn - fp * fn_) / @sqrt((tp + fp) * (tp + fn_) * (tn + fp) * (tn + fn_) + 1e-8);
}

/// chemprop's multiclass MCC of task `k` (scikit-learn's formula). chemprop
/// takes the sample count as the sum of the predicted probabilities, so a
/// task whose predictions all fall in one class gives 0 / 0 or a quotient of
/// rounding errors depending on how they round (seen: 0 and NaN for the
/// same predictions); zchemprop uses the exact count, which gives 0 there
/// and differs elsewhere by the rounding of the probabilities only.
fn multiclassMcc(d: Data, k: usize) f64 {
    const K = d.k;
    var pred_counts: [64]f64 = @splat(0);
    var true_counts: [64]f64 = @splat(0);
    std.debug.assert(K <= 64);
    var correct: f64 = 0;
    var s: f64 = 0;
    for (0..d.n) |i| {
        const y = d.targets[i * d.t + k];
        if (std.math.isNan(y)) continue;
        const row = d.preds[(i * d.t + k) * K ..][0..K];
        const pc = std.mem.indexOfMax(f64, row);
        const tc: usize = @intFromFloat(y);
        pred_counts[pc] += 1;
        true_counts[tc] += 1;
        if (pc == tc) correct += 1;
        s += 1;
    }
    var pt: f64 = 0;
    var pp: f64 = 0;
    var tt: f64 = 0;
    for (0..K) |c| {
        pt += pred_counts[c] * true_counts[c];
        pp += pred_counts[c] * pred_counts[c];
        tt += true_counts[c] * true_counts[c];
    }
    const cov_ytyp = correct * s - pt;
    const cov_ypyp = s * s - pp;
    const cov_ytyt = s * s - tt;
    const x = cov_ypyp * cov_ytyt;
    return if (x == 0) 0 else cov_ytyp / @sqrt(x);
}

const testing = std.testing;

test "auroc and auprc against scikit-learn" {
    const gpa = testing.allocator;
    // sklearn.metrics.roc_auc_score([0,0,1,1,0,1], [.1,.4,.35,.8,.4,.9]) = 0.7777...
    const p = [_]f64{ 0.1, 0.4, 0.35, 0.8, 0.4, 0.9 };
    const y = [_]f64{ 0, 0, 1, 1, 0, 1 };
    try testing.expectApproxEqAbs(@as(f64, 7.0 / 9.0), try auroc(gpa, &p, &y), 1e-12);
    // precision_recall_curve + auc (and torchmetrics): 0.85
    try testing.expectApproxEqAbs(@as(f64, 0.85), try auprc(gpa, &p, &y), 1e-12);
    try testing.expectEqual(@as(f64, 0), try auroc(gpa, &p, &.{ 1, 1, 1, 1, 1, 1 }));
}

test "validation metrics against chemprop's metric classes" {
    // 5 rows, 2 tasks, one missing target; values from chemprop's MSE, MAE,
    // RMSE, R2Score, BinaryAccuracy, BinaryF1Score, BinaryMCCMetric,
    // BinaryAUROC and BinaryAUPRC on the same tensors (float32).
    const gpa = testing.allocator;
    const preds = [_]f64{ 0.1, 0.8, 0.4, 0.3, 0.35, 0.9, 0.8, 0.2, 0.6, 0.55 };
    const nan = std.math.nan(f32);
    const targets = [_]f32{ 0, 1, 0, 0, 1, 1, 1, nan, 0, 1 };
    const d: Data = .{ .preds = &preds, .targets = &targets, .n = 5, .t = 2 };
    const cases = [_]struct { Metric, f64 }{
        .{ .mse, 0.148333340883255 },
        .{ .mae, 0.3333333134651184 },
        .{ .rmse, 0.38514068722724915 },
        .{ .r2, 0.39924997091293335 },
        .{ .accuracy, 0.7777777910232544 },
        .{ .f1, 0.800000011920929 },
        .{ .binary_mcc, 0.3052460551261902 },
        .{ .roc, 0.8500000238418579 },
        .{ .prc, 0.8930952548980713 },
    };
    for (cases) |c| try testing.expectApproxEqAbs(c[1], try pooled(gpa, c[0], d), 2e-7);
    // Multiclass MCC: 6 rows, one task, 3 classes.
    const pm = [_]f64{ 0.7, 0.2, 0.1, 0.1, 0.8, 0.1, 0.2, 0.2, 0.6, 0.5, 0.4, 0.1, 0.3, 0.3, 0.4, 0.1, 0.1, 0.8 };
    const ym = [_]f32{ 0, 1, 2, 1, 2, 0 };
    try testing.expectApproxEqAbs(@as(f64, 0.5222329497337341), try pooled(gpa, .multiclass_mcc, .{ .preds = &pm, .targets = &ym, .n = 6, .t = 1, .k = 3 }), 2e-7);
}
