"""Writes tests/fixtures/training/: what tests/training.zig checks without
Python.

- RNG and split vectors: numpy's MT19937 permutations and PCG64 shuffles
  (cumulative, as chemprop's sampler), chemprop's random splits (sizes that
  trigger astartes' normalization and two-way splits included) and its
  scaffold-balanced allocation for given group keys (chemprop's own
  ``make_split_indices`` with a stand-in key function: the allocation, not
  the Murcko keys, which compare_training.py checks against RDKit);
- two tiny chemprop training runs (``train_harness.py``, hidden size 16):
  regression with row weights, a task weight and gradient clipping, and
  four-task classification with missing labels and batch norm. For each:
  the data, chemprop's initial and best state dicts, the batch order of
  every epoch, the learning rate and loss of every step, the per-epoch
  validation loss, and the same run with float64 matrix products (the
  tolerance yardstick, see compare_training.py).

Usage::

    uv run scripts/make_training_fixtures.py
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rng_reference import MT19937, PCG64, shuffle  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tests/fixtures/training"
CHEMPROP_DATA = Path.home() / "ghq/github.com/chemprop/chemprop/tests/data"
HARNESS = ROOT / "scripts/train_harness.py"

SMALL = ["--message-hidden-dim", "16", "--ffn-hidden-dim", "16", "--warmup-epochs", "1"]
CASES = {
    "reg": (
        "reg.csv",
        [
            *SMALL,
            "--epochs",
            "4",
            "-b",
            "8",
            "-w",
            "wt",
            "--task-weights",
            "2.5",
            "--grad-clip",
            "0.5",
        ],
    ),
    "cls": (
        "cls.csv",
        [
            *SMALL,
            "--epochs",
            "4",
            "-b",
            "6",
            "--task-type",
            "classification",
            "--batch-norm",
            "--metrics",
            "roc",
            "binary-mcc",
        ],
    ),
}


def zig_list(xs, fmt="{}", t="u32") -> str:
    items = [fmt.format(x) for x in xs]
    # zig fmt's spacing: `{ a, b }`, but `{a}` and `{}`.
    body = f" {', '.join(items)} " if len(items) > 1 else "".join(items)
    return f"&[_]{t}{{{body}}}"


EMPTY3 = "&[_]u32{}, &[_]u32{}, &[_]u32{}"


def sets3(sets) -> str:
    return ", ".join(zig_list(x) for x in sets)


def zig_float(x: float) -> str:
    if x != x:
        return "std.math.nan(f64)"
    return repr(float(x))


def rng_vectors() -> list[str]:
    lines = []
    # MT19937 permutations (numpy RandomState(seed).permutation).
    perms = []
    for seed in (0, 1, 42, 4294967295):
        for n in (1, 2, 10, 37):
            a = list(range(n))
            shuffle(MT19937(seed), a)
            assert a == list(np.random.RandomState(seed).permutation(n))
            perms.append((seed, n, a))
    lines.append("pub const mt_permutations = .{")
    for seed, n, a in perms:
        lines.append(f"    .{{ {seed}, {n}, {zig_list(a)} }},")
    lines.append("};")
    # PCG64 cumulative shuffles (default_rng(seed).shuffle, five times).
    pc = []
    for seed in (0, 3, 2**40 + 5):
        for n in (2, 9, 33):
            rg = np.random.default_rng(seed)
            g = PCG64(seed)
            a, b = np.arange(n), list(range(n))
            rounds = []
            for _ in range(5):
                rg.shuffle(a)
                shuffle(g, b)
                assert list(a) == b
                rounds.append(list(b))
            pc.append((seed, n, rounds))
    lines.append("pub const pcg_shuffles = .{")
    for seed, n, rounds in pc:
        lines.append(f"    .{{ {seed}, {n}, .{{ {', '.join(zig_list(r) for r in rounds)} }} }},")
    lines.append("};")
    # chemprop's random split.
    from chemprop.data import make_split_indices

    warnings.simplefilter("ignore")
    rs = []
    for n in (10, 19, 101, 500):
        for sizes in (
            (0.8, 0.1, 0.1),
            (0.7, 0.1, 0.2),
            (0.9, 0.1, 0.0),
            (0.8, 0.0, 0.2),
            (0.5, 0.3, 0.3),
        ):
            for seed in (0, 1, 42):
                try:
                    tr, va, te = make_split_indices(range(n), "random", sizes, seed)
                except Exception:
                    rs.append((n, sizes, seed, None))
                    continue
                rs.append((n, sizes, seed, [list(map(int, x[0])) for x in (tr, va, te)]))
    lines.append("pub const random_splits = .{")
    for n, sizes, seed, sets in rs:
        sz = ", ".join(repr(float(x)) for x in sizes)
        if sets is None:
            lines.append(f"    .{{ {n}, [3]f64{{ {sz} }}, {seed}, false, {EMPTY3} }},")
        else:
            lines.append(f"    .{{ {n}, [3]f64{{ {sz} }}, {seed}, true, {sets3(sets)} }},")
    lines.append("};")
    # chemprop's scaffold-balanced allocation for stand-in keys.
    from astartes.samplers.extrapolation.scaffold import Scaffold
    from rdkit import Chem, rdBase
    from rdkit.Chem import rdMolDescriptors

    rdBase.DisableLog("rdApp.*")
    df = pd.read_csv(CHEMPROP_DATA / "regression.csv")
    mols = [Chem.MolFromSmiles(s) for s in df.smiles[:200]]

    def formula(m, *_):
        return rdMolDescriptors.CalcMolFormula(m)

    def rings(m, *_):
        return f"r{m.GetRingInfo().NumRings()}"

    sc = []
    for fn in (formula, rings):
        Scaffold.generate_bemis_murcko_scaffold = staticmethod(fn)  # ty: ignore[invalid-assignment]
        keys = [fn(m) for m in mols]
        groups, ids = [], {}
        for k in keys:
            groups.append(ids.setdefault(k, len(ids)))
        for sizes in ((0.8, 0.1, 0.1), (0.7, 0.1, 0.2), (0.9, 0.1, 0.0)):
            for seed in (0, 1, 42):
                try:
                    tr, va, te = make_split_indices(mols, "scaffold_balanced", sizes, seed)
                except Exception:
                    sc.append((groups, sizes, seed, None))
                    continue
                sc.append((groups, sizes, seed, [list(map(int, x[0])) for x in (tr, va, te)]))
    lines.append("pub const scaffold_splits = .{")
    for groups, sizes, seed, sets in sc:
        sz = ", ".join(repr(float(x)) for x in sizes)
        if sets is None:
            lines.append(
                f"    .{{ {zig_list(groups)}, [3]f64{{ {sz} }}, {seed}, false, {EMPTY3} }},"
            )
        else:
            lines.append(
                f"    .{{ {zig_list(groups)}, [3]f64{{ {sz} }}, {seed}, true, {sets3(sets)} }},"
            )
    lines.append("};")
    return lines


def make_data() -> None:
    df = pd.read_csv(CHEMPROP_DATA / "regression.csv").iloc[:60].copy()
    df["wt"] = np.random.default_rng(5).uniform(0.2, 2.0, len(df)).round(3)
    df.to_csv(OUT / "reg.csv", index=False)
    cl = pd.read_csv(CHEMPROP_DATA / "classification/mol.csv").iloc[:60]
    cl.to_csv(OUT / "cls.csv", index=False)


def run_case(name: str, data: str, args: list[str], tmp: Path) -> list[str]:
    runs = {}
    for label, extra in (("ref", []), ("f64", ["--f64-linear"])):
        out = tmp / f"{name}_{label}"
        if out.exists():
            shutil.rmtree(out)
        trace = tmp / f"{name}_{label}.json"
        cmd = [sys.executable, str(HARNESS), str(trace), *extra, "--"]
        cmd += [
            "-i",
            str(OUT / data),
            "-o",
            str(out),
            "--accelerator",
            "cpu",
            "--pytorch-seed",
            "7",
            *args,
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        runs[label] = (out, json.load(open(trace)))
    out, t = runs["ref"]
    _, t64 = runs["f64"]
    shutil.copy(out / "model_0/init_state.pt", OUT / f"{name}_init.pt")
    shutil.copy(out / "model_0/best.pt", OUT / f"{name}_best.pt")
    sp = json.load(open(out / "splits.json"))[0]
    m, m64 = t["models"][0], t64["models"][0]
    loss, loss64 = np.array(m["loss"]), np.array(m64["loss"])
    val = np.array([e["val_loss"] for e in m["epochs"]])
    val64 = np.array([e["val_loss"] for e in m64["epochs"]])

    def dev(a, b):
        return float(np.max(np.abs(a - b) / np.abs(b)))

    import torch

    def weights(d):
        sd = d["state_dict"]
        return {k: v.numpy().astype(np.float64) for k, v in sd.items()}

    init = {
        k: v.numpy().astype(np.float64)
        for k, v in torch.load(out / "model_0/init_state.pt").items()
    }
    w = weights(torch.load(out / "model_0/best.pt", weights_only=False))
    w64 = weights(torch.load(runs["f64"][0] / "model_0/best.pt", weights_only=False))
    wdev = 0.0
    for k, v in w.items():
        if (
            k in init
            and "criterion" not in k
            and "output_transform" not in k
            and "running" not in k
            and "num_batches" not in k
        ):
            moved = np.abs(v - init[k]).max()
            if moved > 0:
                wdev = max(wdev, float(np.abs(w64[k] - v).max() / moved))
    import re

    ckpt = next((out / "model_0/checkpoints").glob("best-*"))
    found = re.search(r"best-epoch=(\d+)", ckpt.name)
    assert found is not None
    best = int(found.group(1))
    cli = " ".join(args)
    return [
        f"pub const {name} = .{{",
        f'    .data = @embedFile("training/{data}"),',
        f'    .init = @embedFile("training/{name}_init.pt"),',
        f'    .best = @embedFile("training/{name}_best.pt"),',
        f'    .args = "{cli}",',
        f"    .train = {zig_list(sp['train'])},",
        f"    .val = {zig_list(sp['val'])},",
        f"    .test_rows = {zig_list(sp['test'])},",
        f"    .orders = .{{ {', '.join(zig_list(o) for o in t['orders'])} }},",
        f"    .lr = {zig_list(m['lr'], '{!r}', 'f64')},",
        f"    .loss = {zig_list(m['loss'], '{!r}', 'f64')},",
        f"    .val_loss = {zig_list(val.tolist(), '{!r}', 'f64')},",
        f"    .best_epoch = {best},",
        "    // chemprop's own deviation with float64 matrix products (the tolerance).",
        f"    .dev_loss = {dev(loss64, loss)!r},",
        f"    .dev_val = {dev(val64, val)!r},",
        f"    .dev_weights = {wdev!r},",
        "};",
    ]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_data()
    tmp = ROOT / "work/training_fixtures"
    tmp.mkdir(parents=True, exist_ok=True)
    lines = [
        "//! Generated by scripts/make_training_fixtures.py; do not edit.",
        "",
        'const std = @import("std");',
        "",
    ]
    lines += rng_vectors()
    for name, (data, args) in CASES.items():
        lines.append("")
        lines += run_case(name, data, args, tmp)
    (ROOT / "tests/fixtures/training_data.zig").write_text("\n".join(lines) + "\n")
    print("wrote tests/fixtures/training_data.zig and", OUT)


if __name__ == "__main__":
    main()
