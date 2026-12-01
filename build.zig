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

    const bench = b.addExecutable(.{
        .name = "bench-gemm",
        .root_module = b.createModule(.{ .root_source_file = b.path("src/bench_gemm.zig"), .target = target, .optimize = optimize }),
    });
    const run_bench = b.addRunArtifact(bench);
    run_bench.addPassthruArgs();
    b.step("bench-gemm", "Time the matrix products of a training step").dependOn(&run_bench.step);

    const bench_gpu = b.addExecutable(.{
        .name = "bench-gpu",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/bench_gpu.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "zchemprop", .module = lib }},
        }),
    });
    const run_bench_gpu = b.addRunArtifact(bench_gpu);
    run_bench_gpu.addPassthruArgs();
    b.step("bench-gpu", "Time the GPU matrix products").dependOn(&run_bench_gpu.step);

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
    // Training against chemprop's traces in tests/fixtures/training.
    const training_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/training.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "zchem", .module = zchem },
                .{ .name = "zchemprop", .module = lib },
            },
        }),
        .filters = test_filters,
    });
    test_step.dependOn(&b.addRunArtifact(training_tests).step);
    // The GPU passes against the CPU's (skipped without a Metal device).
    const gpu_tests = b.addTest(.{
        .root_module = b.createModule(.{
            .root_source_file = b.path("tests/gpu.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "zchem", .module = zchem },
                .{ .name = "zchemprop", .module = lib },
            },
        }),
        .filters = test_filters,
    });
    test_step.dependOn(&b.addRunArtifact(gpu_tests).step);
    const cli_tests = b.addTest(.{ .root_module = exe.root_module, .filters = test_filters });
    test_step.dependOn(&b.addRunArtifact(cli_tests).step);
}
