const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const zchem = b.dependency("zchem", .{ .target = target, .optimize = optimize }).module("zchem");

    const lib = b.addModule("zchemprop", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "zchem", .module = zchem }},
    });

    const exe = b.addExecutable(.{
        .name = "zchemprop",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "zchem", .module = zchem },
                .{ .name = "zchemprop", .module = lib },
            },
        }),
    });
    b.installArtifact(exe);

    const run = b.addRunArtifact(exe);
    run.step.dependOn(b.getInstallStep());
    run.addPassthruArgs();
    b.step("run", "Run zchemprop").dependOn(&run.step);

    const test_filters = b.option([]const []const u8, "test-filter", "Run only the tests whose names contain this text") orelse &.{};
    const test_step = b.step("test", "Run the unit tests and the fixture tests");
    const lib_tests = b.addTest(.{ .root_module = lib, .filters = test_filters });
    test_step.dependOn(&b.addRunArtifact(lib_tests).step);
    // Fixture tests: tiny models and expected outputs in tests/fixtures.
    const fixture_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/fixtures.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "zchem", .module = zchem },
                .{ .name = "zchemprop", .module = lib },
            },
        }),
        .filters = test_filters,
    });
    test_step.dependOn(&b.addRunArtifact(fixture_tests).step);
    const cli_tests = b.addTest(.{ .root_module = exe.root_module, .filters = test_filters });
    test_step.dependOn(&b.addRunArtifact(cli_tests).step);
}
