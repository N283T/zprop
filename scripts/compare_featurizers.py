"""Differential test of zchemprop's molecule graphs against chemprop's featurizer.

For every SMILES of the input files (one per line, first field) and every atom
featurizer mode, chemprop (with RDKit) and ``zchemprop featurize`` build the
``MolGraph`` (V, E, edge_index, rev_edge_index); the script compares them
exactly and sorts every mismatch into a class:

- ``rd_fail`` / ``z_fail`` / ``both_fail``: one side cannot read the SMILES
- ``atoms`` / ``bonds``: different atom or bond counts
- ``bond_order``: the same bonds emitted in another order
- ``bond_direction``: a bond emitted end -> begin instead of begin -> end
- ``atom:<block>`` / ``bond:<block>``: values of one feature block differ
  (atomic number, degree, formal charge, chiral tag, hydrogens,
  hybridization, aromaticity, mass; bond type, conjugation, ring, stereo)

A molecule can be in several classes. ``chiral_tag`` mismatches where zchem
says 0 and RDKit not are listed apart as ``chiral_tag_dropped``. Neither is
expected: zchemprop takes RDKit's marks from zchem
(``ParseOptions.rdkit_chiral_tags``), not the ones zchem keeps itself
(zchem drops the redundant marks of achiral cages and spiro centres, see
zchem's ``docs/rdkit-differences.md``). Molecules with an element outside the organic
set are counted separately (``--organic`` keeps only organic ones).

Usage::

    zig build -Doptimize=ReleaseFast
    uv run scripts/compare_featurizers.py ../zchem/work/chembl_20k.smi
    uv run scripts/compare_featurizers.py --organic ../zchem/work/ccd_openeye.smi
"""

from __future__ import annotations

import argparse
import collections
import multiprocessing
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from chemprop.featurizers.atom import get_multi_hot_atom_featurizer
from chemprop.featurizers.bond import MultiHotBondFeaturizer, RIGRBondFeaturizer
from chemprop.featurizers.molgraph import SimpleMoleculeMolGraphFeaturizer
from chemprop.utils import make_mol
from rdkit import Chem, rdBase

rdBase.DisableLog("rdApp.*")

ORGANIC = {1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53}
MODES = ["v2", "v1", "organic", "rigr"]

ATOM_BLOCKS = {
    "v2": [
        ("atomic_num", 38),
        ("degree", 7),
        ("formal_charge", 6),
        ("chiral_tag", 5),
        ("num_hs", 6),
        ("hybridization", 8),
        ("aromatic", 1),
        ("mass", 1),
    ],
    "v1": [
        ("atomic_num", 101),
        ("degree", 7),
        ("formal_charge", 6),
        ("chiral_tag", 5),
        ("num_hs", 6),
        ("hybridization", 6),
        ("aromatic", 1),
        ("mass", 1),
    ],
    "organic": [
        ("atomic_num", 13),
        ("degree", 7),
        ("formal_charge", 6),
        ("chiral_tag", 5),
        ("num_hs", 6),
        ("hybridization", 5),
        ("aromatic", 1),
        ("mass", 1),
    ],
    "rigr": [("atomic_num", 38), ("degree", 7), ("num_hs", 6), ("mass", 1)],
}
BOND_BLOCKS = {
    "multi": [("null", 1), ("bond_type", 4), ("conjugated", 1), ("ring", 1), ("stereo", 7)],
    "rigr": [("null", 1), ("ring", 1)],
}


def read_smiles(path: Path, limit: int | None) -> list[str]:
    out = []
    with open(path) as f:
        for line in f:
            fields = line.split()
            out.append(fields[0] if fields else "")
            if limit is not None and len(out) >= limit:
                break
    return out


_FEATURIZER: SimpleMoleculeMolGraphFeaturizer | None = None
_MOL_OPTIONS: dict[str, bool] = {}


def _init(mode: str, mol_options: dict[str, bool]) -> None:
    global _FEATURIZER
    _MOL_OPTIONS.update(mol_options)
    bond = RIGRBondFeaturizer() if mode == "rigr" else MultiHotBondFeaturizer()
    _FEATURIZER = SimpleMoleculeMolGraphFeaturizer(
        atom_featurizer=get_multi_hot_atom_featurizer(mode), bond_featurizer=bond
    )


def _featurize(smi: str):
    """chemprop's graph, or None when RDKit cannot read the SMILES."""
    assert _FEATURIZER is not None
    try:
        mol = make_mol(smi, **_MOL_OPTIONS)
    except Exception:
        return None
    g = _FEATURIZER(mol)
    elements = {a.GetAtomicNum() for a in mol.GetAtoms()}
    return (
        np.asarray(g.V, dtype=np.float32),
        np.asarray(g.E, dtype=np.float32),
        np.asarray(g.edge_index, dtype=np.int64),
        np.asarray(g.rev_edge_index, dtype=np.int64),
        elements <= ORGANIC,
    )


def chemprop_graphs(smiles: list[str], mode: str, jobs: int, mol_options: dict[str, bool]) -> list:
    with multiprocessing.Pool(jobs, initializer=_init, initargs=(mode, mol_options)) as pool:
        return pool.map(_featurize, smiles, chunksize=256)


def parse_sparse(text: str, cols: int, rows: int) -> np.ndarray:
    out = np.zeros((rows, cols), dtype=np.float32)
    if rows == 0:
        return out
    for i, row in enumerate(text.split(";")):
        if not row:
            continue
        for item in row.split(" "):
            c, v = item.split(":")
            out[i, int(c)] = np.float32(float(v))
    return out


def ints(text: str) -> np.ndarray:
    return np.array([int(x) for x in text.split(",")] if text else [], dtype=np.int64)


def zchemprop_graphs(
    binary: str, path: Path, mode: str, d_v: int, d_e: int, n: int, flags: list[str]
) -> list:
    res = subprocess.run(
        [binary, "featurize", "-i", str(path), "--multi-hot-atom-featurizer-mode", mode, *flags],
        check=True,
        capture_output=True,
        text=True,
    )
    out: list = [None] * n
    for line in res.stdout.splitlines():
        f = line.split("\t")
        i = int(f[0])
        if i >= n:
            continue
        if f[1] == "err":
            out[i] = ("err", f[2])
            continue
        na, ne = int(f[2]), int(f[3])
        V = parse_sparse(f[4], d_v, na)
        E = parse_sparse(f[5], d_e, ne)
        out[i] = (V, E, np.stack([ints(f[6]), ints(f[7])]), ints(f[8]))
    return out


def z_organic(z, mode: str) -> bool:
    """Whether zchemprop's graph has only organic elements (from its atomic
    number block; V1's covers every element up to 100)."""
    if z is None or isinstance(z[0], str):
        return True
    nums = {
        "v1": list(range(1, 101)),
        "organic": [1, 5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53],
    }.get(mode, list(range(1, 37)) + [53])
    idx = z[0][:, : len(nums) + 1].argmax(1)
    return all(i < len(nums) and nums[i] in ORGANIC for i in idx)


def blocks_differ(a: np.ndarray, b: np.ndarray, blocks: list[tuple[str, int]]) -> list[str]:
    out = []
    i = 0
    for name, w in blocks:
        if not np.array_equal(a[:, i : i + w], b[:, i : i + w]):
            out.append(name)
        i += w
    return out


def compare(rd, z, mode: str) -> list[str]:
    z_failed = z is None or isinstance(z[0], str)
    if rd is None and z_failed:
        return ["both_fail"]
    if rd is None:
        return ["rd_fail"]
    if z_failed:
        return ["z_fail"]
    V, E, ei, rev, _ = rd
    zV, zE, zei, zrev = z
    if V.shape != zV.shape:
        return ["atoms"]
    if E.shape != zE.shape:
        return ["bonds"]
    classes = []
    atom_blocks = ATOM_BLOCKS[mode]
    diff = blocks_differ(V, zV, atom_blocks)
    for name in diff:
        if name == "chiral_tag":
            off = sum(w for n, w in atom_blocks[: [b[0] for b in atom_blocks].index(name)])
            rd_tag = V[:, off : off + 5].argmax(1)
            z_tag = zV[:, off : off + 5].argmax(1)
            rows = np.nonzero(rd_tag != z_tag)[0]
            dropped = all(z_tag[r] == 0 and rd_tag[r] != 0 for r in rows)
            classes.append("atom:chiral_tag_dropped" if dropped else "atom:chiral_tag")
        else:
            classes.append("atom:" + name)
    # Bonds: compare as written, then by atom pair to tell order and
    # direction apart from values.
    if not np.array_equal(ei, zei):
        rd_pairs = [tuple(ei[:, k]) for k in range(0, ei.shape[1], 2)]
        z_pairs = [tuple(zei[:, k]) for k in range(0, zei.shape[1], 2)]
        if sorted(map(sorted, rd_pairs)) != sorted(map(sorted, z_pairs)):
            classes.append("bond_graph")
            return classes
        if [tuple(sorted(p)) for p in rd_pairs] != [tuple(sorted(p)) for p in z_pairs]:
            classes.append("bond_order")
        elif rd_pairs != z_pairs:
            classes.append("bond_direction")
    if not np.array_equal(rev, zrev):
        classes.append("rev_edge_index")
    # Bond values by undirected atom pair.
    bond_blocks = BOND_BLOCKS["rigr" if mode == "rigr" else "multi"]
    rd_by = {tuple(sorted(ei[:, k])): E[k] for k in range(0, ei.shape[1], 2)}
    z_by = {tuple(sorted(zei[:, k])): zE[k] for k in range(0, zei.shape[1], 2)}
    keys = sorted(rd_by)
    if keys:
        a = np.stack([rd_by[k] for k in keys])
        b = np.stack([z_by[k] for k in keys])
        classes += ["bond:" + n for n in blocks_differ(a, b, bond_blocks)]
    return classes


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--modes", default=",".join(MODES))
    ap.add_argument("--organic", action="store_true", help="only molecules of organic elements")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--zchemprop", default="zig-out/bin/zchemprop")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--details", type=Path, default=Path("work/compare"))
    ap.add_argument("--keep-h", action="store_true", help="make_mol(keep_h=True)")
    ap.add_argument("--ignore-stereo", action="store_true", help="make_mol(ignore_stereo=True)")
    args = ap.parse_args()
    mol_options = {"keep_h": args.keep_h, "ignore_stereo": args.ignore_stereo}
    flags = [
        f for f, on in (("--keep-h", args.keep_h), ("--ignore-stereo", args.ignore_stereo)) if on
    ]
    tag = "".join(f"_{f[2:]}" for f in flags)
    args.details.mkdir(parents=True, exist_ok=True)
    failed = False
    for path in args.files:
        smiles = read_smiles(path, args.limit)
        if args.organic or args.limit is not None:
            # zchemprop reads the same subset from a file of its own.
            sub = args.details / f"{path.stem}.input.smi"
            if args.organic:
                keep = []
                for s in smiles:
                    m = Chem.MolFromSmiles(s)
                    if m is not None and {a.GetAtomicNum() for a in m.GetAtoms()} <= ORGANIC:
                        keep.append(s)
                smiles = keep
            sub.write_text("".join(s + "\n" for s in smiles))
            zpath = sub
        else:
            zpath = path
        for mode in args.modes.split(","):
            fz = get_multi_hot_atom_featurizer(mode)
            d_v = len(fz)
            d_e = 2 if mode == "rigr" else len(MultiHotBondFeaturizer())
            rd = chemprop_graphs(smiles, mode, args.jobs, mol_options)
            z = zchemprop_graphs(args.zchemprop, zpath, mode, d_v, d_e, len(smiles), flags)
            counts: collections.Counter[str] = collections.Counter()
            metal_counts: collections.Counter[str] = collections.Counter()
            detail_path = args.details / f"featurize_{path.stem}_{mode}{tag}.tsv"
            with open(detail_path, "w") as out:
                for i, (s, a, b) in enumerate(zip(smiles, rd, z, strict=True)):
                    classes = compare(a, b, mode)
                    if not classes:
                        continue
                    organic = a[4] if a is not None else z_organic(b, mode)
                    (counts if organic else metal_counts).update(classes)
                    label = "organic" if organic else "other_elements"
                    out.write(f"{i}\t{s}\t{label}\t{','.join(classes)}\n")
            n = len(smiles)
            print(f"{path.name} {mode}{' ' + ' '.join(flags) if flags else ''}: {n} molecules")
            if not counts and not metal_counts:
                print("  no mismatch")
            for name, c in sorted(counts.items()):
                print(f"  {name:28s} {c:6d}")
            for name, c in sorted(metal_counts.items()):
                print(f"  {name:28s} {c:6d}  (other elements)")
            print(f"  details: {detail_path}")
            unexplained = {k for k in counts if k not in ("rd_fail", "z_fail", "both_fail")}
            failed |= bool(unexplained)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
