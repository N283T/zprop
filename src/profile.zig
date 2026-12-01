//! Wall-clock time per phase of a command (`--profile`): where a training
//! step or a prediction run spends its time. Measured on the thread that
//! drives the work (the main thread), so a phase that runs on the team or on
//! the GPU counts the time the main thread waits for it. Off unless asked
//! for: a null `*Profile` costs one branch per phase.

const std = @import("std");
const Io = std.Io;

pub const Phase = enum {
    read_input,
    featurize,
    /// Building a batch: stacking the graphs, the index lists, targets.
    batch,
    /// Matrix products of the forward pass, and everything else in it.
    forward_gemm,
    forward_other,
    loss,
    backward_gemm,
    backward_other,
    /// Gradient clipping and the Adam step.
    optimizer,
    /// Validation after each epoch (forward passes and metrics).
    validation,
    /// The best model written, read back, and its test predictions.
    test_predictions,
    write_output,
    /// GPU: encoding commands, and waiting for the GPU to finish them.
    gpu_encode,
    gpu_wait,
    /// GPU: copies between the host's arrays and the GPU's buffers.
    gpu_copy,
};

pub const Profile = struct {
    io: Io,
    ns: [n_phases]u64 = @splat(0),
    calls: [n_phases]u64 = @splat(0),

    const n_phases = std.enums.values(Phase).len;

    pub fn init(io: Io) Profile {
        return .{ .io = io };
    }

    pub fn now(self: *const Profile) i96 {
        return Io.Clock.Timestamp.now(self.io, .awake).raw.nanoseconds;
    }

    pub fn add(self: *Profile, phase: Phase, since: i96) void {
        const dt = self.now() - since;
        self.ns[@backingInt(phase)] += @intCast(@max(dt, 0));
        self.calls[@backingInt(phase)] += 1;
    }

    pub fn report(self: *const Profile, w: *Io.Writer) !void {
        var total: u64 = 0;
        for (self.ns) |x| total += x;
        try w.print("zchemprop: profile (main thread wall clock; {d:.3} s in the phases below)\n", .{@as(f64, @floatFromInt(total)) / 1e9});
        for (std.enums.values(Phase), self.ns, self.calls) |ph, ns, calls| {
            if (calls == 0) continue;
            const s = @as(f64, @floatFromInt(ns)) / 1e9;
            const pct = if (total > 0) 100 * @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(total)) else 0;
            try w.print("  {s:<17} {d:>9.3} s {d:>5.1}%  {d:>8} calls  {d:>9.1} us/call\n", .{ @tagName(ph), s, pct, calls, s * 1e6 / @as(f64, @floatFromInt(calls)) });
        }
        try w.flush();
    }
};

/// `p.now()` when profiling, else 0.
pub inline fn start(p: ?*Profile) i96 {
    return if (p) |x| x.now() else 0;
}

pub inline fn stop(p: ?*Profile, phase: Phase, since: i96) void {
    if (p) |x| x.add(phase, since);
}
