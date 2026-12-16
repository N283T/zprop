"""zprop on the GPU (``--accelerator mps``) against zprop on the CPU.

The GPU is the fast track: it is not expected to give the CPU's bytes, only
predictions that do not move meaningfully. Subcommands:

``inference``
    Every in-scope bundled chemprop model and the random variants of
    ``compare_models.py`` (activations, aggregations, heads, featurizers,
    batch norm, atom message passing, ...): ``predict --raw-outputs`` and
    ``fingerprint`` at FFN blocks 0, 1 and -1 on the CPU and on the GPU, the
    same molecules. Prints the largest absolute and relative difference,
    percentiles of the relative difference, and how many values are equal
    bit for bit. Fails when a value is outside ``1e-5 + 1e-4 |x|`` (the
    tolerance of the comparison with chemprop). Also checks that GPU
    predictions do not depend on the batch size (``-b 64`` against
    ``-b 1000``, byte for byte) and that two GPU runs give the same bytes.

``determinism``
    The same ``train --accelerator mps`` command twice (default model, and
    one with dropout, batch norm and gradient clipping): every output file
    must be the same bytes.

``chemprop``
    ``best.pt`` files written by GPU runs (regression with batch norm and
    dropout, classification, multiclass) loaded by Python chemprop with
    ``strict=True``; chemprop's predictions against ``zprop predict`` on
    the CPU and on the GPU.

``learning``
    Held-out quality, GPU against CPU, over several seeds: regression
    (RDKit's Crippen logP), classification (logP > 3) and multiclass (logP
    in three bins) on ChEMBL molecules, each with the default model, with
    dropout 0.2 and with batch norm. Prints mean and standard deviation of
    the test metrics per device and the difference of the means next to the
    seed-to-seed spread.

Usage::

    zig build -Doptimize=ReleaseFast
    uv run scripts/compare_gpu.py inference ../zchem/work/chembl_20k.smi --limit 5000
    uv run scripts/compare_gpu.py determinism
    uv run scripts/compare_gpu.py chemprop
    uv run scripts/compare_gpu.py learning --seeds 5 --epochs 20
"""

from __future__ import annotations

import argparse
import csv
import filecmp
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_models as cm  # noqa: E402

rdBase.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parent.parent
CHEMBL = ROOT.parent / "zchem/work/chembl_20k.smi"
ZPROP = Path(os.environ.get("ZPROP_BIN", ROOT / "zig-out/bin/zprop"))


def run(*args: str) -> subprocess.CompletedProcess[str]:
    r = subprocess.run([str(ZPROP), *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"zprop {' '.join(args)} failed:\n{r.stderr[-3000:]}")
    return r


class Diff:
    """Differences of GPU values from CPU values."""

    def __init__(self) -> None:
        self.rel: list[np.ndarray] = []
        self.max_abs = 0.0
        self.n = 0
        self.equal = 0
        self.over = 0

    def add(self, cpu: np.ndarray, gpu: np.ndarray) -> None:
        if cpu.shape != gpu.shape:
            raise SystemExit(f"shape mismatch: cpu {cpu.shape}, gpu {gpu.shape}")
        d = np.abs(cpu - gpu)
        self.max_abs = max(self.max_abs, float(d.max(initial=0)))
        self.rel.append((d / np.maximum(np.abs(cpu), 1e-6)).ravel())
        self.n += cpu.size
        self.equal += int((cpu == gpu).sum())
        self.over += int((d > 1e-5 + 1e-4 * np.abs(cpu)).sum())

    def __str__(self) -> str:
        r = np.concatenate(self.rel) if self.rel else np.zeros(1)
        p50, p99, p999 = np.percentile(r, [50, 99, 99.9])
        return (
            f"max_abs {self.max_abs:.2e}  rel: median {p50:.1e} p99 {p99:.1e} "
            f"p99.9 {p999:.1e} max {r.max():.2e}  equal {self.equal}/{self.n}  "
            f"over_tol {self.over}"
        )


def numbers(path: Path, skip: int) -> np.ndarray:
    return cm.read_numbers(path, skip)


def numbers_nan(path: Path, skip: int) -> np.ndarray:
    """Like `numbers`, an empty cell (an unreadable molecule) as NaN."""
    with open(path) as f:
        rows = list(csv.reader(f))[1:]
    return np.array([[float(x) if x else np.nan for x in r[skip:]] for r in rows])


def default_smiles() -> Path:
    if CHEMBL.exists():
        return CHEMBL
    pubchem = ROOT / "work/pubchem_20k.smi"
    if pubchem.exists():
        return pubchem
    return CHEMBL


def compare_one(
    model: Path, inp: Path, work: Path, fp_indices: list[int], accel: str
) -> tuple[Diff, Diff]:
    pred, fps = Diff(), Diff()
    for dev in ("cpu", accel):
        run(
            "predict",
            "-i",
            str(inp),
            "-o",
            str(work / f"p_{dev}.csv"),
            "--model-paths",
            str(model),
            "--raw-outputs",
            "--accelerator",
            dev,
        )
    pred.add(numbers(work / "p_cpu.csv", 1), numbers(work / f"p_{accel}.csv", 1))
    for i in fp_indices:
        for dev in ("cpu", accel):
            run(
                "fingerprint",
                "-i",
                str(inp),
                "-o",
                str(work / f"f_{dev}.csv"),
                "--model-paths",
                str(model),
                "--ffn-block-index",
                str(i),
                "--accelerator",
                dev,
            )
        fps.add(numbers(work / "f_cpu_0.csv", 0), numbers(work / f"f_{accel}_0.csv", 0))
    return pred, fps


def cmd_inference(args: argparse.Namespace) -> int:
    accel: str = args.accelerator
    smiles = cm.read_smiles(args.smiles, args.limit, set())
    work = ROOT / "work/compare_gpu/inference"
    work.mkdir(parents=True, exist_ok=True)
    inp = work / "input.csv"
    cm.write_input(inp, smiles)
    models: list[tuple[str, Path]] = [(n, cm.CHEMPROP_DATA / n) for n in cm.IN_SCOPE]
    vdir = work / "variants"
    vdir.mkdir(exist_ok=True)
    for k, v in enumerate(cm.variants()):
        path = vdir / f"{v.name}.pt"
        if not path.exists():
            rng = torch.Generator().manual_seed(args.seed + k)
            cm.save_model(path, v.build(args.d_h, rng))
        models.append((f"variant {v.name}", path))
    print(f"{len(smiles)} molecules from {args.smiles}; variants d_h {args.d_h}")
    bad = 0
    total_pred, total_fp = Diff(), Diff()
    for name, path in models:
        pred, fps = compare_one(path, inp, work, [0, 1, -1], accel)
        for d, t in ((pred, total_pred), (fps, total_fp)):
            t.rel += d.rel
            t.max_abs = max(t.max_abs, d.max_abs)
            t.n += d.n
            t.equal += d.equal
            t.over += d.over
        ok = pred.over == 0 and fps.over == 0
        bad += not ok
        print(
            f"{'ok ' if ok else 'BAD'} {name}\n      predict      {pred}\n      fingerprint  {fps}"
        )
    print(f"all predictions   {total_pred}\nall fingerprints  {total_fp}")
    # Batch size and repetition: the same bytes.
    model = cm.CHEMPROP_DATA / cm.IN_SCOPE[0]
    outs = []
    for tag, b in (("b64", "64"), ("b1000", "1000"), ("again", "64")):
        out = work / f"same_{tag}.csv"
        run("predict", "-i", str(inp), "-o", str(out), "--model-paths", str(model))
        run(
            "predict",
            "-i",
            str(inp),
            "-o",
            str(out),
            "--model-paths",
            str(model),
            "-b",
            b,
            "--accelerator",
            accel,
        )
        outs.append(out)
    same_b = filecmp.cmp(outs[0], outs[1], shallow=False)
    same_r = filecmp.cmp(outs[0], outs[2], shallow=False)
    print(f"{'ok ' if same_b else 'BAD'} GPU predictions with -b 64 and -b 1000: same bytes")
    print(f"{'ok ' if same_r else 'BAD'} two GPU runs: same bytes")
    bad += (not same_b) + (not same_r)
    # An ensemble (mean and individual files) and unreadable SMILES.
    ens = []
    for k, (agg, act) in enumerate((("mean", "relu"), ("sum", "elu"), ("norm", "tanh"))):
        path = vdir / f"ensemble_{k}.pt"
        if not path.exists():
            g = torch.Generator().manual_seed(args.seed + 100 + k)
            cm.save_model(
                path,
                cm.make(args.d_h, g, n_tasks=2, agg=agg, activation=act, ffn_activation=act),
            )
        ens.append(path)
    bad_inp = work / "with_invalid.csv"
    rows = smiles[:300]
    rows[7], rows[150] = "not_a_smiles", "C1CC"
    cm.write_input(bad_inp, rows)
    for dev in ("cpu", accel):
        run(
            "predict",
            "-i",
            str(bad_inp),
            "-o",
            str(work / f"ens_{dev}.csv"),
            "--model-paths",
            *map(str, ens),
            "--skip-invalid",
            "--accelerator",
            dev,
        )
    for suffix in ("", "_individual"):
        a = numbers_nan(work / f"ens_cpu{suffix}.csv", 1)
        b = numbers_nan(work / f"ens_{accel}{suffix}.csv", 1)
        same_empty = bool((np.isnan(a) == np.isnan(b)).all())
        keep = ~np.isnan(a).any(axis=1)
        d = Diff()
        d.add(a[keep], b[keep])
        ok = same_empty and d.over == 0 and int(keep.sum()) == 298
        print(f"{'ok ' if ok else 'BAD'} ensemble of 3 with 2 unreadable SMILES{suffix}: {d}")
    print("all checks passed" if bad == 0 else f"{bad} failures")
    return 1 if bad else 0


def make_data(path: Path, n: int, smiles_file: Path) -> None:
    rows = []
    for line in open(smiles_file):
        s = line.split()[0]
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        logp = round(rdMolDescriptors.CalcCrippenDescriptors(m)[0], 6)
        rows.append((s, logp, int(logp > 3), int(logp > 2) + int(logp > 4)))
        if len(rows) == n:
            break
    pd.DataFrame(rows, columns=["smiles", "logp", "lipophilic", "logp_bin"]).to_csv(
        path, index=False
    )


TASKS = {
    "regression": (["--target-columns", "logp", "--metrics", "mae", "rmse", "r2"], "logp"),
    "classification": (
        [
            "--target-columns",
            "lipophilic",
            "--task-type",
            "classification",
            "--metrics",
            "roc",
            "prc",
            "accuracy",
        ],
        "lipophilic",
    ),
    "multiclass": (
        [
            "--target-columns",
            "logp_bin",
            "--task-type",
            "multiclass",
            "--multiclass-num-classes",
            "3",
            "--metrics",
            "multiclass-mcc",
        ],
        "logp_bin",
    ),
}
SETTINGS = {
    "default": [],
    "dropout 0.2": ["--dropout", "0.2"],
    "batch norm": ["--batch-norm"],
}


def train(data: Path, out: Path, extra: list[str]) -> str:
    if out.exists():
        shutil.rmtree(out)
    return run("train", "-i", str(data), "-o", str(out), "-q", *extra).stderr


def test_scores(log: str) -> dict[str, float]:
    return {m: float(v) for m, v in re.findall(r"model 0: test/([\w-]+): (\S+)", log)}


def cmd_learning(args: argparse.Namespace) -> int:
    accel: str = args.accelerator
    work = ROOT / "work/compare_gpu/learning"
    work.mkdir(parents=True, exist_ok=True)
    data = work / f"chembl_{args.n}.csv"
    if not data.exists():
        make_data(data, args.n, args.smiles)
    print(
        f"{args.n} ChEMBL molecules, {args.epochs} epochs, seeds 0..{args.seeds - 1}; "
        "mean (sd) over seeds; diff = GPU mean - CPU mean, in units of the pooled sd"
    )
    for task, (targs, _) in TASKS.items():
        for sname, sargs in SETTINGS.items():
            res: dict[str, dict[str, list[float]]] = {"cpu": {}, accel: {}}
            for seed in range(args.seeds):
                for dev in ("cpu", accel):
                    log = train(
                        data,
                        work / f"out_{dev}",
                        [
                            *targs,
                            *sargs,
                            "--epochs",
                            str(args.epochs),
                            "--pytorch-seed",
                            str(seed),
                            "--accelerator",
                            dev,
                        ],
                    )
                    for m, v in test_scores(log).items():
                        res[dev].setdefault(m, []).append(v)
            for m in res["cpu"]:
                c, g = np.array(res["cpu"][m]), np.array(res[accel][m])
                sd = float(np.sqrt((c.var(ddof=1) + g.var(ddof=1)) / 2)) if len(c) > 1 else 0.0
                diff = g.mean() - c.mean()
                print(
                    f"{task:<15} {sname:<12} {m:<15} cpu {c.mean():.4f} ({c.std(ddof=1):.4f})  "
                    f"gpu {g.mean():.4f} ({g.std(ddof=1):.4f})  diff {diff:+.4f} "
                    f"({diff / sd if sd > 0 else 0:+.2f} sd)",
                    flush=True,
                )
    return 0


def cmd_determinism(args: argparse.Namespace) -> int:
    accel: str = args.accelerator
    work = ROOT / "work/compare_gpu/determinism"
    work.mkdir(parents=True, exist_ok=True)
    data = work / "data.csv"
    if not data.exists():
        make_data(data, 3000, args.smiles)
    bad = 0
    for name, extra in (
        ("default", []),
        ("dropout, batch norm, clipping, undirected, bias", ["--dropout", "0.2", "--batch-norm"]),
    ):
        if extra:
            extra = [*extra, "--grad-clip", "1", "--undirected", "--message-bias"]
        dirs = []
        for k in range(2):
            out = work / f"run{k}"
            # The second run with one thread: the thread count changes nothing.
            threads = ["-t", "1"] if k == 1 else []
            train(
                data,
                out,
                [
                    "--target-columns",
                    "logp",
                    "--epochs",
                    "8",
                    "--pytorch-seed",
                    "3",
                    "--accelerator",
                    accel,
                    "--save-smiles-splits",
                    *threads,
                    *extra,
                ],
            )
            dirs.append(out)
        files = sorted(p.relative_to(dirs[0]) for p in dirs[0].rglob("*") if p.is_file())
        diff = [str(f) for f in files if not filecmp.cmp(dirs[0] / f, dirs[1] / f, shallow=False)]
        ok = not diff
        bad += not ok
        print(
            f"{'ok ' if ok else 'BAD'} {name} (default threads, then -t 1): "
            f"{len(files)} files, differing: {diff or 'none'}"
        )
    print("all checks passed" if bad == 0 else f"{bad} failures")
    return 1 if bad else 0


def cmd_chemprop(args: argparse.Namespace) -> int:
    from chemprop.models import MPNN

    accel: str = args.accelerator
    work = ROOT / "work/compare_gpu/chemprop"
    work.mkdir(parents=True, exist_ok=True)
    data = work / "data.csv"
    if not data.exists():
        make_data(data, 2000, args.smiles)
    smiles = pd.read_csv(data)["smiles"].tolist()[:1000]
    inp = work / "input.csv"
    cm.write_input(inp, smiles)
    bad = 0
    for task, extra in (
        ("regression", ["--batch-norm", "--dropout", "0.1"]),
        ("classification", []),
        ("multiclass", ["--activation", "PRELU", "--aggregation", "mean"]),
    ):
        targs, _ = TASKS[task]
        out = work / f"out_{task}"
        train(
            data,
            out,
            [*targs, *extra, "--epochs", "5", "--pytorch-seed", "1", "--accelerator", accel],
        )
        best = out / "model_0/best.pt"
        model = MPNN.load_from_file(best, map_location="cpu", strict=True)
        ref, _ = cm.chemprop_outputs(model, smiles, [])
        ref = ref.astype(np.float64)
        for dev in ("cpu", accel):
            p = work / f"pred_{task}_{dev}.csv"
            run(
                "predict",
                "-i",
                str(inp),
                "-o",
                str(p),
                "--model-paths",
                str(best),
                "--raw-outputs",
                "--accelerator",
                dev,
            )
            got = numbers(p, 1)
            d = np.abs(got - ref)
            rel = float((d / np.maximum(np.abs(ref), 1e-6)).max())
            over = int((d > 1e-5 + 1e-4 * np.abs(ref)).sum())
            bad += over > 0
            print(
                f"{'ok ' if over == 0 else 'BAD'} {task}: chemprop (strict load) vs zprop "
                f"--accelerator {dev}: max_abs {d.max():.2e} max_rel {rel:.2e} over_tol {over}"
            )
    print("all checks passed" if bad == 0 else f"{bad} failures")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--accelerator", default="gpu")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("inference")
    p.add_argument("smiles", type=Path)
    p.add_argument("--limit", type=int, default=5000)
    p.add_argument("--d-h", type=int, default=300)
    p.add_argument("--seed", type=int, default=0)
    for name in ("determinism", "chemprop"):
        sp = sub.add_parser(name)
        sp.add_argument("--smiles", type=Path, default=default_smiles())
    p = sub.add_parser("learning")
    p.add_argument("--smiles", type=Path, default=default_smiles())
    p.add_argument("--n", type=int, default=5000)
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=20)
    args = ap.parse_args()
    return {
        "inference": cmd_inference,
        "determinism": cmd_determinism,
        "chemprop": cmd_chemprop,
        "learning": cmd_learning,
    }[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
