//! zchemprop: chemprop v2 inference in Zig.
//!
//! - `featurize`: chemprop's atom and bond featurizers and molecule graphs,
//!   on molecules read by zchem
//! - `torchfile`, `zip`, `pickle`: reading `torch.save` files without
//!   executing anything
//! - `model`: loading a chemprop model and its forward pass
//! - `tensor`: the matrices and layer primitives

pub const featurize = @import("featurize.zig");
pub const model = @import("model.zig");
pub const tensor = @import("tensor.zig");
pub const torchfile = @import("torchfile.zig");
pub const pickle = @import("pickle.zig");
pub const zip = @import("zip.zig");
pub const csv = @import("csv.zig");

test {
    _ = featurize;
    _ = model;
    _ = tensor;
    _ = torchfile;
    _ = pickle;
    _ = zip;
    _ = csv;
}
