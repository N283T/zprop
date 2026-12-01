//! Output files that never leave a truncated file under their final name,
//! while behaving as a plain create-and-write wherever replacing a file is
//! not what the user means.
//!
//! - A path that does not exist, or names a regular file: the output goes to
//!   a temporary file in the same directory (`.NAME.RANDOM.partial`, created
//!   exclusively, so concurrent runs never share one), with the existing
//!   file's permissions (a new file gets the permissions a plain create
//!   gives it). `commit` syncs it to disk and renames it over the path; every
//!   failure before that deletes it. Two runs writing the same path each
//!   leave a complete file (the last rename wins).
//! - A symbolic link to a regular file (or to nothing yet): resolved, and its
//!   target replaced as above, so the link stays a link.
//! - Anything else that exists (a terminal, `/dev/null`, a FIFO, a socket),
//!   any path under `/dev/` or `/proc/` (`/dev/stdout`, `/dev/fd/N`), a
//!   dangling link, and any path whose temporary file cannot be created (a
//!   writable file in a read-only directory): written directly, as a plain
//!   create (truncate) and write.
//!
//! A run killed between `create` and `commit` (a signal) can leave its
//! hidden temporary file behind; the final name is never truncated.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;

pub const OutFile = struct {
    io: Io,
    gpa: Allocator,
    file: Io.File,
    /// The path the output ends up at (the link's target for a link).
    path: []const u8,
    /// The temporary file, when replacing (null: written directly).
    tmp: ?[]const u8,

    pub const Error = Io.File.OpenError || Allocator.Error;

    /// Opens `path` for writing. The errors are those of a plain create of
    /// `path` (the temporary file's own failures fall back to that).
    pub fn create(gpa: Allocator, io: Io, path: []const u8) Error!OutFile {
        const cwd = Io.Dir.cwd();
        if (direct_prefix(path)) return direct(gpa, io, path);
        const lst = cwd.statFile(io, path, .{ .follow_symlinks = false }) catch |err| switch (err) {
            error.FileNotFound => return replace(gpa, io, path, null),
            else => return direct(gpa, io, path),
        };
        switch (lst.kind) {
            .file => return replace(gpa, io, path, lst.permissions),
            .sym_link => {
                const real = cwd.realPathFileAlloc(io, path, gpa) catch return direct(gpa, io, path);
                defer gpa.free(real);
                if (direct_prefix(real)) return direct(gpa, io, path);
                const st = cwd.statFile(io, real, .{}) catch return direct(gpa, io, path);
                if (st.kind != .file) return direct(gpa, io, path);
                return replace(gpa, io, real, st.permissions);
            },
            else => return direct(gpa, io, path),
        }
    }

    fn direct_prefix(path: []const u8) bool {
        return std.mem.startsWith(u8, path, "/dev/") or std.mem.startsWith(u8, path, "/proc/");
    }

    fn direct(gpa: Allocator, io: Io, path: []const u8) Error!OutFile {
        const owned = try gpa.dupe(u8, path);
        errdefer gpa.free(owned);
        const file = try Io.Dir.cwd().createFile(io, path, .{});
        return .{ .io = io, .gpa = gpa, .file = file, .path = owned, .tmp = null };
    }

    fn replace(gpa: Allocator, io: Io, path: []const u8, perms: ?Io.File.Permissions) Error!OutFile {
        const dir = std.fs.path.dirname(path);
        const base = std.fs.path.basename(path);
        var attempt: usize = 0;
        while (attempt < 8) : (attempt += 1) {
            var rnd: [6]u8 = undefined;
            io.random(&rnd);
            const tmp = if (dir) |d|
                try std.fmt.allocPrint(gpa, "{s}/.{s}.{x}.partial", .{ d, base, rnd[0..] })
            else
                try std.fmt.allocPrint(gpa, ".{s}.{x}.partial", .{ base, rnd[0..] });
            const file = Io.Dir.cwd().createFile(io, tmp, .{ .exclusive = true, .permissions = perms orelse .default_file }) catch |err| {
                gpa.free(tmp);
                if (err == error.PathAlreadyExists) continue;
                // No temporary file here (a read-only directory, ...): a
                // plain create, as before.
                return direct(gpa, io, path);
            };
            if (perms) |p| file.setPermissions(io, p) catch {};
            const owned = gpa.dupe(u8, path) catch |err| {
                file.close(io);
                Io.Dir.cwd().deleteFile(io, tmp) catch {};
                gpa.free(tmp);
                return err;
            };
            return .{ .io = io, .gpa = gpa, .file = file, .path = owned, .tmp = tmp };
        }
        return direct(gpa, io, path);
    }

    /// Syncs and closes the file and puts it in place. On failure the
    /// temporary file is deleted.
    pub fn commit(self: *OutFile) !void {
        defer self.release();
        const io = self.io;
        const tmp = self.tmp orelse {
            self.file.close(io);
            return;
        };
        const cwd = Io.Dir.cwd();
        self.file.sync(io) catch |err| {
            self.file.close(io);
            cwd.deleteFile(io, tmp) catch {};
            return err;
        };
        self.file.close(io);
        cwd.rename(tmp, cwd, self.path, io) catch |err| {
            cwd.deleteFile(io, tmp) catch {};
            return err;
        };
    }

    /// Closes the file and deletes the temporary file (the final path is
    /// left as it was).
    pub fn abort(self: *OutFile) void {
        self.file.close(self.io);
        if (self.tmp) |tmp| Io.Dir.cwd().deleteFile(self.io, tmp) catch {};
        self.release();
    }

    fn release(self: *OutFile) void {
        if (self.tmp) |t| self.gpa.free(t);
        self.gpa.free(self.path);
        self.tmp = null;
        self.path = &.{};
    }
};

/// `data` written to `path` through an `OutFile`.
pub fn writeAll(gpa: Allocator, io: Io, path: []const u8, data: []const u8) !void {
    var f = try OutFile.create(gpa, io, path);
    f.file.writeStreamingAll(io, data) catch |err| {
        f.abort();
        return err;
    };
    try f.commit();
}

const testing = std.testing;

fn tmpPath(gpa: Allocator, tmp: *testing.TmpDir, name: []const u8) ![]u8 {
    const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", gpa);
    defer gpa.free(dir);
    return std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir, name });
}

fn readFile(gpa: Allocator, path: []const u8) ![]u8 {
    return Io.Dir.cwd().readFileAlloc(testing.io, path, gpa, .unlimited);
}

fn countPartial(tmp: *testing.TmpDir) !usize {
    var it = tmp.dir.iterate();
    var n: usize = 0;
    while (try it.next(testing.io)) |e| {
        if (std.mem.endsWith(u8, e.name, ".partial")) n += 1;
    }
    return n;
}

test "output files: new, existing, mode kept, link kept, stale partial, abort" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const p = try tmpPath(gpa, &tmp, "out.csv");
    defer gpa.free(p);
    // New file, then replaced.
    try writeAll(gpa, io, p, "one\n");
    try writeAll(gpa, io, p, "two\n");
    const got = try readFile(gpa, p);
    defer gpa.free(got);
    try testing.expectEqualStrings("two\n", got);
    // An existing file's mode is kept.
    try Io.Dir.cwd().setFilePermissions(io, p, .fromMode(0o600), .{});
    try writeAll(gpa, io, p, "three\n");
    const st = try Io.Dir.cwd().statFile(io, p, .{});
    try testing.expectEqual(@as(std.posix.mode_t, 0o600), st.permissions.toMode() & 0o777);
    // A link stays a link; its target is updated.
    const link = try tmpPath(gpa, &tmp, "link.csv");
    defer gpa.free(link);
    try Io.Dir.cwd().symLink(io, p, link, .{});
    try writeAll(gpa, io, link, "four\n");
    const lst = try Io.Dir.cwd().statFile(io, link, .{ .follow_symlinks = false });
    try testing.expectEqual(Io.File.Kind.sym_link, lst.kind);
    const got2 = try readFile(gpa, p);
    defer gpa.free(got2);
    try testing.expectEqualStrings("four\n", got2);
    // A stale ".partial" of the old naming does not matter.
    const stale = try tmpPath(gpa, &tmp, "out.csv.partial");
    defer gpa.free(stale);
    try writeAll(gpa, io, stale, "stale");
    try Io.Dir.cwd().setFilePermissions(io, stale, .fromMode(0o400), .{});
    try writeAll(gpa, io, p, "five\n");
    try Io.Dir.cwd().setFilePermissions(io, stale, .fromMode(0o600), .{});
    try Io.Dir.cwd().deleteFile(io, stale);
    // An aborted output leaves the old file and no temporary file.
    var f = try OutFile.create(gpa, io, p);
    try f.file.writeStreamingAll(io, "half");
    f.abort();
    const got3 = try readFile(gpa, p);
    defer gpa.free(got3);
    try testing.expectEqualStrings("five\n", got3);
    try testing.expectEqual(@as(usize, 0), try countPartial(&tmp));
}

test "output files: /dev/null and a read-only directory are written directly" {
    if (@import("builtin").os.tag == .windows) return error.SkipZigTest;
    const gpa = testing.allocator;
    const io = testing.io;
    try writeAll(gpa, io, "/dev/null", "x");
    var tmp = testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const p = try tmpPath(gpa, &tmp, "ro.csv");
    defer gpa.free(p);
    try writeAll(gpa, io, p, "old");
    const dir = try tmpPath(gpa, &tmp, "");
    defer gpa.free(dir);
    try Io.Dir.cwd().setFilePermissions(io, dir, .fromMode(0o500), .{});
    defer Io.Dir.cwd().setFilePermissions(io, dir, .fromMode(0o700), .{}) catch {};
    try writeAll(gpa, io, p, "new");
    const got = try readFile(gpa, p);
    defer gpa.free(got);
    try testing.expectEqualStrings("new", got);
}
