//! chemprop's molecule featurization (`chemprop/featurizers`): the
//! multi-hot atom featurizers (`MultiHotAtomFeaturizer.v1`, `.v2`,
//! `.organic`, `RIGRAtomFeaturizer`), the bond featurizers
//! (`MultiHotBondFeaturizer`, `RIGRBondFeaturizer`) and
//! `SimpleMoleculeMolGraphFeaturizer`, which turns a molecule into the
//! vertex and directed-edge matrices of a `MolGraph`.
//!
//! The molecule comes from zchem, with RDKit's values from
//! `zchem.rdkit_props`. chemprop emits the bonds in the order of RDKit's
//! `mol.GetBonds()`, each as the pair begin -> end, end -> begin; both
//! the order and the direction of each bond are RDKit's (see
//! `bondOrientation`).

const std = @import("std");
const zchem = @import("zchem");
const Allocator = std.mem.Allocator;
const props = zchem.rdkit_props;
const Mol = zchem.Mol;

/// chemprop's `AtomFeatureMode`.
pub const AtomMode = enum {
    v1,
    v2,
    organic,
    rigr,

    pub fn atomDim(self: AtomMode) usize {
        return switch (self) {
            .v1 => 133,
            .v2 => 72,
            .organic => 44,
            .rigr => 52,
        };
    }

    pub fn bondDim(self: AtomMode) usize {
        return if (self == .rigr) 2 else 14;
    }

    /// The mode whose atom features have `d_v` columns (they all differ).
    pub fn fromAtomDim(d_v: usize) ?AtomMode {
        for (std.enums.values(AtomMode)) |m| {
            if (m.atomDim() == d_v) return m;
        }
        return null;
    }

    pub fn parse(text: []const u8) ?AtomMode {
        for (std.enums.values(AtomMode)) |m| {
            if (std.ascii.eqlIgnoreCase(text, @tagName(m))) return m;
        }
        return null;
    }
};

const H = props.Hybridization;

/// The choices of one multi-hot block: `index(value)` is the position of
/// the value among the choices, or `len` (the unknown pad) when absent.
const Choices = struct {
    values: []const i32,

    fn len(self: Choices) usize {
        return self.values.len;
    }

    fn index(self: Choices, value: i32) usize {
        for (self.values, 0..) |v, i| if (v == value) return i;
        return self.values.len;
    }
};

fn rangeArray(comptime lo: i32, comptime hi: i32) [hi - lo]i32 {
    var out: [hi - lo]i32 = undefined;
    for (&out, 0..) |*o, i| o.* = lo + @as(i32, @intCast(i));
    return out;
}

const atomic_v1 = rangeArray(1, 101);
const atomic_v2 = rangeArray(1, 37) ++ [_]i32{53};
const atomic_organic = [_]i32{ 1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53 };
const degrees = rangeArray(0, 6);
const formal_charges = [_]i32{ -1, -2, 1, 2, 0 };
const chiral_tags = rangeArray(0, 4);
const num_hs = rangeArray(0, 5);
const hyb_v1 = [_]i32{ @backingInt(H.sp), @backingInt(H.sp2), @backingInt(H.sp3), @backingInt(H.sp3d), @backingInt(H.sp3d2) };
const hyb_v2 = [_]i32{ @backingInt(H.s), @backingInt(H.sp), @backingInt(H.sp2), @backingInt(H.sp2d), @backingInt(H.sp3), @backingInt(H.sp3d), @backingInt(H.sp3d2) };
const hyb_organic = [_]i32{ @backingInt(H.s), @backingInt(H.sp), @backingInt(H.sp2), @backingInt(H.sp3) };

const MultiHot = struct {
    atomic: Choices,
    hybridization: Choices,
};

fn multiHot(mode: AtomMode) MultiHot {
    return switch (mode) {
        .v1 => .{ .atomic = .{ .values = &atomic_v1 }, .hybridization = .{ .values = &hyb_v1 } },
        .v2, .rigr => .{ .atomic = .{ .values = &atomic_v2 }, .hybridization = .{ .values = &hyb_v2 } },
        .organic => .{ .atomic = .{ .values = &atomic_organic }, .hybridization = .{ .values = &hyb_organic } },
    };
}

/// RDKit's values of one atom, as the featurizers read them.
pub const AtomValues = struct {
    atomic_num: i32,
    total_degree: i32,
    formal_charge: i32,
    chiral_tag: i32,
    total_hs: i32,
    hybridization: i32,
    aromatic: bool,
    mass: f64,
};

/// Writes the features of one atom into `out` (`mode.atomDim()` values,
/// zeroed here). Follows `MultiHotAtomFeaturizer.__call__` and
/// `RIGRAtomFeaturizer.__call__`: each block has an unknown pad, the mass
/// is `0.01 * GetMass()` computed in double precision and then rounded to
/// f32 as `np.array(..., dtype=np.single)` does.
pub fn atomFeatures(mode: AtomMode, a: AtomValues, out: []f32) void {
    std.debug.assert(out.len == mode.atomDim());
    @memset(out, 0);
    const mh = multiHot(mode);
    const deg: Choices = .{ .values = &degrees };
    const hs: Choices = .{ .values = &num_hs };
    var i: usize = 0;
    if (mode == .rigr) {
        const blocks = [_]struct { Choices, i32 }{ .{ mh.atomic, a.atomic_num }, .{ deg, a.total_degree }, .{ hs, a.total_hs } };
        for (blocks) |blk| {
            out[i + blk[0].index(blk[1])] = 1;
            i += blk[0].len() + 1;
        }
        out[i] = @floatCast(0.01 * a.mass);
        return;
    }
    const blocks = [_]struct { Choices, i32 }{
        .{ mh.atomic, a.atomic_num },
        .{ deg, a.total_degree },
        .{ .{ .values = &formal_charges }, a.formal_charge },
        .{ .{ .values = &chiral_tags }, a.chiral_tag },
        .{ hs, a.total_hs },
        .{ mh.hybridization, a.hybridization },
    };
    for (blocks) |blk| {
        out[i + blk[0].index(blk[1])] = 1;
        i += blk[0].len() + 1;
    }
    out[i] = if (a.aromatic) 1 else 0;
    out[i + 1] = @floatCast(0.01 * a.mass);
}

/// RDKit's values of one bond, as the featurizers read them.
pub const BondValues = struct {
    bond_type: props.BondType,
    conjugated: bool,
    in_ring: bool,
    stereo: props.BondStereo,
};

/// Writes the features of one bond (`mode.bondDim()` values). Follows
/// `MultiHotBondFeaturizer.__call__` including its quirk: a bond type
/// outside single, double, triple and aromatic sets the slot after the
/// four type bits, which the conjugation flag then overwrites, so such a
/// bond has no type bit.
pub fn bondFeatures(mode: AtomMode, b: BondValues, out: []f32) void {
    std.debug.assert(out.len == mode.bondDim());
    @memset(out, 0);
    if (mode == .rigr) {
        out[1] = if (b.in_ring) 1 else 0;
        return;
    }
    const bt: usize = switch (b.bond_type) {
        .single => 0,
        .double => 1,
        .triple => 2,
        .aromatic => 3,
        else => 4,
    };
    out[1 + bt] = 1;
    out[5] = if (b.conjugated) 1 else 0;
    out[6] = if (b.in_ring) 1 else 0;
    // `range(6)`: atropisomer marks (6, 7) take the unknown pad.
    const st: usize = @min(@as(usize, @backingInt(b.stereo)), 6);
    out[7 + st] = 1;
}

/// One molecule as chemprop's `MolGraph`: `V` is `n_atoms x d_v`, `E` is
/// `n_edges x d_e` (two directed edges per bond, begin -> end first),
/// `src`/`dst` are `edge_index[0]`/`edge_index[1]` and `rev` is
/// `rev_edge_index`. A molecule without atoms has one zero row in `V`.
pub const MolGraph = struct {
    n_atoms: usize,
    n_edges: usize,
    d_v: usize,
    d_e: usize,
    V: []f32,
    E: []f32,
    src: []u32,
    dst: []u32,
    rev: []u32,

    pub fn deinit(self: *MolGraph, gpa: Allocator) void {
        gpa.free(self.V);
        gpa.free(self.E);
        gpa.free(self.src);
        gpa.free(self.dst);
        gpa.free(self.rev);
        self.* = undefined;
    }
};

/// What `chemprop.utils.make_mol` is given besides the SMILES.
pub const MolOptions = struct {
    /// `keep_h`: keep explicit hydrogen atoms (`removeHs = False`).
    keep_h: bool = false,
    /// `ignore_stereo`: clear chiral tags and bond stereo after parsing.
    ignore_stereo: bool = false,
};

pub const FeaturizeError = zchem.ParseError || Allocator.Error || error{TooManyAtoms};

/// Parses a SMILES as `make_mol` does (RDKit's `MolFromSmiles`) and
/// featurizes it. Errors are parse and sanitization failures. As with
/// RDKit's default `parseName`, text after the SMILES (and after a
/// CXSMILES block) is a name and ignored.
pub fn fromSmiles(gpa: Allocator, text: []const u8, mode: AtomMode, options: MolOptions, diagnostic: ?*zchem.Diagnostic) FeaturizeError!MolGraph {
    const parts = zchem.cxsmiles.split(text);
    const smiles = if (parts.block) |b| text[0 .. parts.block_pos + b.len] else parts.smiles;
    var order: std.ArrayList(u32) = .empty;
    defer order.deinit(gpa);
    var tags: std.ArrayList(props.ChiralType) = .empty;
    defer tags.deinit(gpa);
    var hybs: std.ArrayList(props.Hybridization) = .empty;
    defer hybs.deinit(gpa);
    // RDKit's chirality marks and hybridization (`rdkit_chiral_tags`,
    // `rdkit_hybridizations`): zchem drops some marks RDKit keeps (cage
    // bridgeheads, redundant ring marks) and keeps some RDKit drops; the
    // model was trained on RDKit's.
    var mol = try zchem.parseSmiles(gpa, smiles, .{
        .smiles_dialect = .rdkit,
        .rdkit_bond_order = &order,
        .rdkit_chiral_tags = &tags,
        .rdkit_hybridizations = &hybs,
        .remove_hs = !options.keep_h,
        .diagnostic = diagnostic,
    });
    defer mol.deinit();
    const orient = try bondOrientation(gpa, smiles, &mol, options.keep_h);
    defer gpa.free(orient);
    return fromMol(gpa, &mol, order.items, orient, .{ .chiral_tags = tags.items, .hybridizations = hybs.items }, mode, options);
}

/// RDKit's values of a molecule's atoms where zchem's own can differ, as
/// `parseSmiles` gives them (`ParseOptions.rdkit_chiral_tags`,
/// `rdkit_hybridizations`); null takes `zchem.rdkit_props` on the molecule
/// as it is.
pub const RdkitAtoms = struct {
    chiral_tags: ?[]const props.ChiralType = null,
    hybridizations: ?[]const props.Hybridization = null,
};

/// For every bond of `mol`, whether RDKit's begin atom is zchem's `end`.
///
/// RDKit begins a bond between atoms written next to each other at the
/// first one, as zchem does, but a ring-closure bond at the atom that
/// closes the ring unless the opening digit carries the bond symbol
/// (`C1CCCCC1`: 5 -> 0; `C=1CCCCC=1`: 0 -> 5); zchem's raw SMILES graph
/// lists those as `closing_begins`. The raw graph is parsed again for
/// that and matched to the final molecule by atom pairs, through the
/// removal of hydrogen atoms. When it cannot tell which hydrogen atoms
/// went (some, not all, were removed), zchem's direction is kept: that
/// changes only the order of two rows of `E`, not any value chemprop
/// computes from them beyond floating-point summation order.
pub fn bondOrientation(gpa: Allocator, smiles: []const u8, mol: *const Mol, keep_h: bool) FeaturizeError![]bool {
    const flip = try gpa.alloc(bool, mol.numBonds());
    errdefer gpa.free(flip);
    @memset(flip, false);
    const text = zchem.cxsmiles.split(smiles).smiles;
    var closing: std.ArrayList(zchem.BondIdx) = .empty;
    defer closing.deinit(gpa);
    var raw = try zchem.smiles_parser.parseRawOptions(gpa, text, .{ .dialect = .rdkit, .closing_begins = &closing });
    defer raw.deinit();
    // RDKit's begin atom of every raw bond, by raw atom pair.
    const n_raw = raw.numAtoms();
    const n = mol.numAtoms();
    // Raw atom -> final atom, or null for a removed one.
    const map = try gpa.alloc(?u32, n_raw);
    defer gpa.free(map);
    if (n_raw == n) {
        for (map, 0..) |*m, i| m.* = @intCast(i);
    } else {
        var raw_h: usize = 0;
        for (raw.atoms.items) |a| raw_h += @intFromBool(a.atomic_num == 1);
        if (keep_h or raw_h != n_raw - n) return flip; // cannot tell which went
        var next: u32 = 0;
        for (raw.atoms.items, map) |a, *m| {
            if (a.atomic_num == 1) {
                m.* = null;
            } else {
                m.* = next;
                next += 1;
            }
        }
        if (next != n) return flip;
    }
    for (closing.items) |rb| {
        const b = raw.bonds.items[rb];
        const x = map[b.begin] orelse continue;
        const y = map[b.end] orelse continue;
        const fb = mol.bondBetween(x, y) orelse continue;
        // RDKit begins this bond at the raw end (the closing atom).
        flip[fb] = mol.bonds.items[fb].begin != y;
    }
    // Bonds that are not ring closures begin where the raw graph does;
    // check zchem kept that direction.
    for (raw.bonds.items, 0..) |b, rb| {
        if (std.mem.indexOfScalar(zchem.BondIdx, closing.items, @intCast(rb)) != null) continue;
        const x = map[b.begin] orelse continue;
        const y = map[b.end] orelse continue;
        const fb = mol.bondBetween(x, y) orelse continue;
        flip[fb] = mol.bonds.items[fb].begin != x;
    }
    // A dative bond begins at the donor in both toolkits, whichever way it
    // was written (zchem and RDKit turn some bonds to metals into dative
    // ones).
    for (mol.bonds.items, flip) |b, *f| {
        if (b.order == .dative) f.* = false;
    }
    return flip;
}

/// Featurizes a sanitized molecule. `rdkit_order[b]` is RDKit's index of
/// bond `b` (`ParseOptions.rdkit_bond_order`); `flip[b]` says RDKit's begin
/// atom is zchem's end; `rdkit` has RDKit's chirality tags and
/// hybridization when the molecule came from SMILES.
pub fn fromMol(gpa: Allocator, mol: *Mol, rdkit_order: []const u32, flip: []const bool, rdkit: RdkitAtoms, mode: AtomMode, options: MolOptions) FeaturizeError!MolGraph {
    const n_atoms: usize = mol.numAtoms();
    const n_bonds: usize = mol.numBonds();
    if (n_atoms > std.math.maxInt(u32) / 4) return error.TooManyAtoms;
    const d_v = mode.atomDim();
    const d_e = mode.bondDim();
    const rows = @max(n_atoms, 1);
    const V = try gpa.alloc(f32, rows * d_v);
    errdefer gpa.free(V);
    const E = try gpa.alloc(f32, 2 * n_bonds * d_e);
    errdefer gpa.free(E);
    const src = try gpa.alloc(u32, 2 * n_bonds);
    errdefer gpa.free(src);
    const dst = try gpa.alloc(u32, 2 * n_bonds);
    errdefer gpa.free(dst);
    const rev = try gpa.alloc(u32, 2 * n_bonds);
    errdefer gpa.free(rev);
    @memset(V, 0);

    const conjugated = try props.conjugatedBonds(gpa, mol);
    defer gpa.free(conjugated);
    const stereo = try props.bondStereo(gpa, mol);
    defer gpa.free(stereo);
    const ring_info = try mol.ringInfo();

    for (0..n_atoms) |i| {
        const idx: zchem.AtomIdx = @intCast(i);
        const a = mol.atoms.items[i];
        const values: AtomValues = .{
            .atomic_num = a.atomic_num,
            .total_degree = @intCast(props.totalDegree(mol, idx)),
            .formal_charge = a.formal_charge,
            .chiral_tag = if (options.ignore_stereo)
                0
            else if (rdkit.chiral_tags) |t| @backingInt(t[i]) else @backingInt(props.chiralTag(mol, idx, rdkit_order)),
            .total_hs = a.totalHs(),
            .hybridization = if (rdkit.hybridizations) |h| @backingInt(h[i]) else @backingInt(props.hybridization(mol, conjugated, idx)),
            .aromatic = mol.isAromaticAtom(idx),
            .mass = props.mass(a),
        };
        atomFeatures(mode, values, V[i * d_v ..][0..d_v]);
    }

    // RDKit's bond order: position -> zchem bond.
    const by_rdkit = try gpa.alloc(u32, n_bonds);
    defer gpa.free(by_rdkit);
    @memset(by_rdkit, std.math.maxInt(u32));
    for (rdkit_order, 0..) |r, b| {
        if (r < n_bonds) by_rdkit[r] = @intCast(b);
    }
    for (by_rdkit, 0..) |*b, r| {
        // Not a permutation (cannot happen for zchem's parser): fall back.
        if (b.* == std.math.maxInt(u32)) b.* = @intCast(r);
    }

    for (by_rdkit, 0..) |bi, k| {
        const b = mol.bonds.items[bi];
        const values: BondValues = .{
            .bond_type = props.bondType(mol, bi),
            .conjugated = conjugated[bi],
            .in_ring = ring_info.isBondInRing(bi),
            .stereo = if (options.ignore_stereo) .none else stereo[bi],
        };
        const e0 = 2 * k;
        bondFeatures(mode, values, E[e0 * d_e ..][0..d_e]);
        @memcpy(E[(e0 + 1) * d_e ..][0..d_e], E[e0 * d_e ..][0..d_e]);
        const u: u32 = if (flip[bi]) b.end else b.begin;
        const v: u32 = if (flip[bi]) b.begin else b.end;
        src[e0] = u;
        dst[e0] = v;
        src[e0 + 1] = v;
        dst[e0 + 1] = u;
        rev[e0] = @intCast(e0 + 1);
        rev[e0 + 1] = @intCast(e0);
    }
    return .{ .n_atoms = rows, .n_edges = 2 * n_bonds, .d_v = d_v, .d_e = d_e, .V = V, .E = E, .src = src, .dst = dst, .rev = rev };
}

/// chemprop's `BatchMolGraph`: the graphs of several molecules stacked,
/// with atom and edge indices offset and `batch[i]` the molecule of atom
/// `i`. Owns its memory; `clear` keeps the capacity for the next batch.
pub const BatchGraph = struct {
    d_v: usize,
    d_e: usize,
    n_mols: usize = 0,
    V: std.ArrayList(f32) = .empty,
    E: std.ArrayList(f32) = .empty,
    src: std.ArrayList(u32) = .empty,
    dst: std.ArrayList(u32) = .empty,
    rev: std.ArrayList(u32) = .empty,
    batch: std.ArrayList(u32) = .empty,

    pub fn init(d_v: usize, d_e: usize) BatchGraph {
        return .{ .d_v = d_v, .d_e = d_e };
    }

    pub fn deinit(self: *BatchGraph, gpa: Allocator) void {
        self.V.deinit(gpa);
        self.E.deinit(gpa);
        self.src.deinit(gpa);
        self.dst.deinit(gpa);
        self.rev.deinit(gpa);
        self.batch.deinit(gpa);
    }

    pub fn clear(self: *BatchGraph) void {
        self.n_mols = 0;
        self.V.clearRetainingCapacity();
        self.E.clearRetainingCapacity();
        self.src.clearRetainingCapacity();
        self.dst.clearRetainingCapacity();
        self.rev.clearRetainingCapacity();
        self.batch.clearRetainingCapacity();
    }

    pub fn numAtoms(self: *const BatchGraph) usize {
        return self.batch.items.len;
    }

    pub fn numEdges(self: *const BatchGraph) usize {
        return self.src.items.len;
    }

    pub fn append(self: *BatchGraph, gpa: Allocator, g: *const MolGraph) Allocator.Error!void {
        std.debug.assert(g.d_v == self.d_v and g.d_e == self.d_e);
        const atom_off: u32 = @intCast(self.numAtoms());
        const edge_off: u32 = @intCast(self.numEdges());
        try self.V.appendSlice(gpa, g.V);
        try self.E.appendSlice(gpa, g.E);
        try self.src.ensureUnusedCapacity(gpa, g.n_edges);
        try self.dst.ensureUnusedCapacity(gpa, g.n_edges);
        try self.rev.ensureUnusedCapacity(gpa, g.n_edges);
        for (g.src, g.dst, g.rev) |s, d, r| {
            self.src.appendAssumeCapacity(s + atom_off);
            self.dst.appendAssumeCapacity(d + atom_off);
            self.rev.appendAssumeCapacity(r + edge_off);
        }
        try self.batch.appendNTimes(gpa, @intCast(self.n_mols), g.n_atoms);
        self.n_mols += 1;
    }
};

const testing = std.testing;

test "dimensions" {
    try testing.expectEqual(@as(usize, 72), AtomMode.v2.atomDim());
    try testing.expectEqual(AtomMode.v1, AtomMode.fromAtomDim(133).?);
    try testing.expectEqual(AtomMode.organic, AtomMode.parse("ORGANIC").?);
}

test "ethanol, v2" {
    var g = try fromSmiles(testing.allocator, "CCO", .v2, .{}, null);
    defer g.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 3), g.n_atoms);
    try testing.expectEqual(@as(usize, 4), g.n_edges);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 1, 2 }, g.src);
    try testing.expectEqualSlices(u32, &.{ 1, 0, 2, 1 }, g.dst);
    try testing.expectEqualSlices(u32, &.{ 1, 0, 3, 2 }, g.rev);
    // Carbon: atomic number 6 at index 5, degree 4, charge 0, no tag,
    // 3 hydrogens, sp3.
    const c = g.V[0..72];
    try testing.expectEqual(@as(f32, 1), c[5]);
    try testing.expectEqual(@as(f32, 1), c[38 + 4]);
    try testing.expectEqual(@as(f32, 1), c[45 + 4]);
    try testing.expectEqual(@as(f32, 1), c[51 + 0]);
    try testing.expectEqual(@as(f32, 1), c[56 + 3]);
    try testing.expectEqual(@as(f32, 1), c[62 + 4]);
    try testing.expectEqual(@as(f32, 0), c[70]);
    try testing.expectApproxEqAbs(@as(f32, 0.12011), c[71], 1e-6);
    // Single, not conjugated, not in a ring, no stereo.
    try testing.expectEqualSlices(f32, &.{ 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0 }, g.E[0..14]);
}

test "a name after the SMILES is ignored" {
    var g = try fromSmiles(testing.allocator, "CCO ethanol", .v2, .{}, null);
    defer g.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 3), g.n_atoms);
    var g2 = try fromSmiles(testing.allocator, "C[C@H](O)F |&1:1| name", .v2, .{}, null);
    defer g2.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 4), g2.n_atoms);
}

test "bond stereo" {
    var g = try fromSmiles(testing.allocator, "C/C=C/C", .v2, .{}, null);
    defer g.deinit(testing.allocator);
    // The double bond: E (3) is index 7 + 3 of the stereo block.
    try testing.expectEqualSlices(f32, &.{ 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0 }, g.E[28..42]);
}

test "ring closure begins at the closing atom" {
    var g = try fromSmiles(testing.allocator, "C1CC1", .v2, .{}, null);
    defer g.deinit(testing.allocator);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 1, 2, 2, 0 }, g.src);
    var g2 = try fromSmiles(testing.allocator, "C=1CC=1", .v2, .{}, null);
    defer g2.deinit(testing.allocator);
    try testing.expectEqualSlices(u32, &.{ 0, 1, 1, 2, 0, 2 }, g2.src);
}

fn chiralSlot(g: MolGraph, atom: usize) usize {
    const block = g.V[atom * 72 + 51 ..][0..5];
    return std.mem.indexOfScalar(f32, block, 1).?;
}

test "chirality tags are RDKit's, not zchem's" {
    // A bridgehead of an achiral cage: zchem drops the mark, RDKit keeps
    // CHI_TETRAHEDRAL_CCW (2) on atoms 1 and 4.
    var g = try fromSmiles(testing.allocator, "C[C@]12CC[C@](C)(CC1)C2", .v2, .{}, null);
    defer g.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 2), chiralSlot(g, 1));
    try testing.expectEqual(@as(usize, 2), chiralSlot(g, 4));
    // Olean's spiro atom: zchem keeps the mark, RDKit drops it.
    var g2 = try fromSmiles(testing.allocator, "C1CC[C@]2(CCCCO2)OC1", .v2, .{}, null);
    defer g2.deinit(testing.allocator);
    try testing.expectEqual(@as(usize, 0), chiralSlot(g2, 3));
}
