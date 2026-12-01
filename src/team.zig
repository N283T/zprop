//! A persistent team of worker threads for the many short parallel steps
//! of a training step (each matrix product, each row-wise pass).
//!
//! `run(n, context, body)` calls `body(context, worker, i)` for every task
//! `i` in `0..n` and returns when all have returned; the calling thread
//! works too. Which worker runs which task varies from run to run. Callers
//! keep results independent of that: every task writes its own part of the
//! output and computes it the same way whoever runs it (the matrix
//! products, row passes and reductions of `gemm.zig`, `net.zig` and
//! `train.zig` are written so), which is what makes a training run give the
//! same bits for any thread count. `worker` only selects scratch space:
//! two tasks with the same `worker` never run at the same time.
//!
//! A run waits for its tasks, not for the workers. Each run publishes its
//! task count and a claim counter in one 64-bit word, `state` (`n` in the
//! high half, the next unclaimed task in the low half). A worker claims a
//! task with a compare-and-swap of `state` from `(n, i)` to `(n, i + 1)`,
//! only while `i < n`, and reads the job (body and context) only after a
//! successful claim. The caller returns once `finished`, the count of
//! completed tasks, reaches `n`. So a worker that is asleep, descheduled or
//! late takes no part in the run and holds nobody up; only a worker
//! descheduled in the middle of a task does, and the caller yields its CPU
//! while it waits. (An earlier version ended a run when every worker had
//! checked in: on a busy machine one descheduled worker then stalled every
//! run for a scheduler quantum.)
//!
//! Why this is free of races:
//! - The caller writes `job` and resets `finished` before storing the new
//!   `state` (a sequentially consistent store, so a release). A successful
//!   claim is a read-modify-write of `state` with acquire ordering; it
//!   reads either that store or a value written by another claim, which
//!   continues the release sequence. So the claimer sees the job and the
//!   reset counter.
//! - A claim succeeds only if `state` still holds exactly the value the
//!   worker read, so it names the current run and a task of it not yet
//!   handed out, however old the worker's reading was (should an old value
//!   come back, the claim is a valid one in the current run). Each task is
//!   claimed once.
//! - A worker's `finished.fetchAdd` (release) after its task, and the
//!   caller's acquire load that sees `finished == n`, order every task's
//!   writes before `run` returns. The caller overwrites `job` only after
//!   that, when every task of the run is claimed and done, and a worker
//!   reads `job` only between a successful claim and its
//!   `finished.fetchAdd`. Workers that find no task touch only `state`.
//! - Sleeping: a worker reads `generation`, increments `sleepers`, reads
//!   `state`, and waits on the futex only if `state` still has no task and
//!   `generation` is unchanged (the futex checks that). The caller stores
//!   `state`, increments `generation`, reads `sleepers`, and wakes the
//!   futex if it is not zero. All of these are sequentially consistent, so
//!   either the caller sees the sleeper and wakes it, or the sleeper sees
//!   the new `state` (or `generation`) and does not sleep.
//!
//! Waiting workers spin for a while (the next run usually follows within
//! microseconds), yielding the CPU now and then so that a descheduled
//! worker can finish its task, and then sleep. `init` starts no more
//! threads than there are logical CPUs: more could only take CPU time
//! from each other.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const Team = struct {
    io: Io,
    gpa: Allocator,
    threads: []std.Thread,
    /// `n << 32 | next`: the current run's task count and next task.
    state: std.atomic.Value(u64) align(64) = .init(0),
    /// Tasks of the current run that have returned.
    finished: std.atomic.Value(u32) align(64) = .init(0),
    /// Incremented for every run (and for shutdown); sleeping workers wait
    /// on it.
    generation: std.atomic.Value(u32) align(64) = .init(0),
    sleepers: std.atomic.Value(u32) align(64) = .init(0),
    quit: std.atomic.Value(bool) = .init(false),
    job: Job = undefined,

    const Job = struct {
        context: *const anyopaque,
        call: *const fn (context: *const anyopaque, worker: usize, i: usize) void,
    };

    /// Wait-loop iterations of an idle worker before it sleeps, and the
    /// iterations between two yields of a waiting thread.
    const spin_limit = 1 << 15;
    const yield_every = 1 << 12;

    /// Largest number of tasks in one run.
    pub const max_tasks = std.math.maxInt(u32);

    /// `threads` workers in all (0: one per logical CPU), the calling
    /// thread included; at most one per logical CPU.
    pub fn init(gpa: Allocator, io: Io, threads: usize) !*Team {
        const cpus = std.Thread.getCpuCount() catch 1;
        return initExact(gpa, io, if (threads == 0) cpus else @min(threads, cpus));
    }

    /// `init` without the limit of one thread per logical CPU (for tests).
    pub fn initExact(gpa: Allocator, io: Io, threads: usize) !*Team {
        const total = std.math.clamp(threads, 1, 1024);
        const self = try gpa.create(Team);
        errdefer gpa.destroy(self);
        self.* = .{ .io = io, .gpa = gpa, .threads = &.{} };
        const list = try gpa.alloc(std.Thread, total - 1);
        errdefer gpa.free(list);
        var started: usize = 0;
        errdefer {
            self.shutdown();
            for (list[0..started]) |t| t.join();
        }
        for (list, 1..) |*t, id| {
            t.* = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, workerMain, .{ self, id });
            started += 1;
        }
        self.threads = list;
        return self;
    }

    pub fn deinit(self: *Team) void {
        self.shutdown();
        for (self.threads) |t| t.join();
        self.gpa.free(self.threads);
        self.gpa.destroy(self);
    }

    fn shutdown(self: *Team) void {
        self.quit.store(true, .seq_cst);
        _ = self.generation.fetchAdd(1, .seq_cst);
        self.io.futexWake(u32, &self.generation.raw, std.math.maxInt(u32));
    }

    pub fn count(self: *const Team) usize {
        return self.threads.len + 1;
    }

    fn open(s: u64) bool {
        return @as(u32, @truncate(s)) < @as(u32, @intCast(s >> 32));
    }

    /// Claims the next task of the current run and runs it; false if every
    /// task is handed out.
    fn tryTask(self: *Team, worker: usize) bool {
        var s = self.state.load(.monotonic);
        while (true) {
            if (!open(s)) return false;
            s = self.state.cmpxchgWeak(s, s + 1, .acquire, .monotonic) orelse break;
        }
        const job = self.job;
        job.call(job.context, worker, @as(u32, @truncate(s)));
        _ = self.finished.fetchAdd(1, .release);
        return true;
    }

    fn workerMain(self: *Team, id: usize) void {
        var idle: usize = 0;
        while (!self.quit.load(.monotonic)) {
            if (self.tryTask(id)) {
                idle = 0;
                continue;
            }
            idle += 1;
            if (idle < spin_limit) {
                if (idle % yield_every == 0) std.Thread.yield() catch {} else std.atomic.spinLoopHint();
                continue;
            }
            const gen = self.generation.load(.seq_cst);
            _ = self.sleepers.fetchAdd(1, .seq_cst);
            if (!open(self.state.load(.seq_cst)) and !self.quit.load(.seq_cst))
                self.io.futexWaitUncancelable(u32, &self.generation.raw, gen);
            _ = self.sleepers.fetchSub(1, .seq_cst);
            idle = 0;
        }
    }

    /// Calls `body(context, worker, i)` for every `i` in `0..n`; `worker`
    /// is in `0..count()` (0 is the calling thread). One run at a time.
    pub fn run(self: *Team, n: usize, context: anytype, comptime body: anytype) void {
        const C = @TypeOf(context);
        const Wrap = struct {
            fn call(ctx: *const anyopaque, worker: usize, i: usize) void {
                const c: *const C = @ptrCast(@alignCast(ctx));
                body(c.*, worker, i);
            }
        };
        if (n == 0) return;
        if (self.threads.len == 0 or n == 1) {
            for (0..n) |i| body(context, 0, i);
            return;
        }
        std.debug.assert(n <= max_tasks);
        self.job = .{ .context = @ptrCast(&context), .call = Wrap.call };
        self.finished.store(0, .monotonic);
        self.state.store(@as(u64, n) << 32, .seq_cst);
        _ = self.generation.fetchAdd(1, .seq_cst);
        if (self.sleepers.load(.seq_cst) != 0)
            self.io.futexWake(u32, &self.generation.raw, std.math.maxInt(u32));
        while (self.tryTask(0)) {}
        var spins: usize = 0;
        while (self.finished.load(.acquire) != n) {
            spins += 1;
            if (spins % yield_every == 0) std.Thread.yield() catch {} else std.atomic.spinLoopHint();
        }
    }

    /// Splits `0..n` into consecutive ranges of `grain` and calls
    /// `body(context, lo, hi)` for each, in parallel.
    pub fn ranges(self: *Team, n: usize, grain: usize, context: anytype, comptime body: anytype) void {
        const g = @max(grain, 1);
        const C = @TypeOf(context);
        const R = struct {
            ctx: C,
            n: usize,
            g: usize,
            fn task(r: @This(), _: usize, i: usize) void {
                const lo = i * r.g;
                body(r.ctx, lo, @min(r.n, lo + r.g));
            }
        };
        const tasks = (n + g - 1) / g;
        self.run(tasks, R{ .ctx = context, .n = n, .g = g }, R.task);
    }
};

test "team runs every task once" {
    var threaded: std.Io.Threaded = .init(std.testing.allocator, .{});
    defer threaded.deinit();
    const team = try Team.init(std.testing.allocator, threaded.io(), 4);
    defer team.deinit();
    var hits: [1000]std.atomic.Value(u32) = undefined;
    for (&hits) |*h| h.* = .init(0);
    const Ctx = struct {
        hits: *[1000]std.atomic.Value(u32),
        fn body(c: @This(), _: usize, i: usize) void {
            _ = c.hits[i].fetchAdd(1, .monotonic);
        }
    };
    for (0..50) |_| team.run(1000, Ctx{ .hits = &hits }, Ctx.body);
    for (&hits) |*h| try std.testing.expectEqual(@as(u32, 50), h.load(.monotonic));
}

test "team: many short runs, more threads than CPUs" {
    const gpa = std.testing.allocator;
    var threaded: std.Io.Threaded = .init(gpa, .{});
    defer threaded.deinit();
    const cpus = std.Thread.getCpuCount() catch 1;
    for ([_]usize{ 2, cpus + 3, 3 * cpus + 1 }) |threads| {
        const team = try Team.initExact(gpa, threaded.io(), threads);
        defer team.deinit();
        // Plain writes: each task writes its own slot of `out` and the
        // caller reads them all after `run`; each run passes a new context
        // (`round`), which a late worker must not mix up with an old one.
        // A lost or doubled task, or a stale context, gives a wrong sum.
        var out: [37]u64 = undefined;
        const busy = try gpa.alloc(std.atomic.Value(u32), team.count());
        defer gpa.free(busy);
        for (busy) |*b| b.* = .init(0);
        var clash = std.atomic.Value(bool).init(false);
        const Ctx = struct {
            out: []u64,
            busy: []std.atomic.Value(u32),
            clash: *std.atomic.Value(bool),
            round: u64,
            fn body(c: @This(), worker: usize, i: usize) void {
                // No two tasks may run on one worker id at once.
                if (c.busy[worker].fetchAdd(1, .monotonic) != 0) c.clash.store(true, .monotonic);
                c.out[i] = c.round * 1000 + i;
                _ = c.busy[worker].fetchSub(1, .monotonic);
            }
        };
        var round: u64 = 0;
        while (round < 20000) : (round += 1) {
            const n = 1 + round % out.len;
            team.run(n, Ctx{ .out = &out, .busy = busy, .clash = &clash, .round = round }, Ctx.body);
            var sum: u64 = 0;
            for (out[0..n]) |x| sum += x;
            try std.testing.expectEqual(n * round * 1000 + n * (n - 1) / 2, sum);
        }
        try std.testing.expect(!clash.load(.monotonic));
    }
}
