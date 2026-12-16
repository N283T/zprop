//! zprop: chemprop v2 inference in Zig.
//!
//! - `featurize`: chemprop's atom and bond featurizers and molecule graphs,
//!   on molecules read by zchem
//! - `torchfile`, `zip`, `pickle`: reading `torch.save` files without
//!   executing anything
//! - `model`: loading a chemprop model and its forward pass
//! - `tensor`: the matrices and layer primitives
//! - `net`, `train`: training on the CPU; `metal`, `cuda`, `gpu`, `gpu_train`,
//!   `gpu_model`: training and inference on the GPU (Metal or CUDA)

pub const featurize = @import("featurize.zig");
pub const model = @import("model.zig");
pub const tensor = @import("tensor.zig");
pub const torchfile = @import("torchfile.zig");
pub const pickle = @import("pickle.zig");
pub const zip = @import("zip.zig");
pub const csv = @import("csv.zig");
pub const arch_ops = @import("arch_ops.zig");
pub const gemm = @import("gemm.zig");
pub const team = @import("team.zig");
pub const rng = @import("rng.zig");
pub const split = @import("split.zig");
pub const net = @import("net.zig");
pub const loss = @import("loss.zig");
pub const metrics = @import("metrics.zig");
pub const train = @import("train.zig");
pub const writer = @import("writer.zig");
pub const profile = @import("profile.zig");
pub const outfile = @import("outfile.zig");
pub const npy = @import("npy.zig");
pub const metal = @import("metal.zig");
pub const cuda = @import("cuda.zig");
pub const gpu = @import("gpu.zig");
pub const gpu_train = @import("gpu_train.zig");
pub const gpu_model = @import("gpu_model.zig");

test {
    _ = featurize;
    _ = model;
    _ = tensor;
    _ = torchfile;
    _ = pickle;
    _ = zip;
    _ = csv;
    _ = arch_ops;
    _ = gemm;
    _ = team;
    _ = rng;
    _ = split;
    _ = net;
    _ = loss;
    _ = metrics;
    _ = train;
    _ = writer;
    _ = profile;
    _ = outfile;
    _ = npy;
    _ = metal;
    _ = cuda;
    _ = gpu;
    _ = gpu_train;
    _ = gpu_model;
}
