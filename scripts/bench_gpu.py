"""Wall-clock time of whole ``zprop`` commands on the CPU (the default,
all threads) and on the GPU (``--accelerator mps``), the same command
otherwise.

Training: the cases of ``bench_train.py`` (2,000 and 20,000 ChEMBL
molecules, 5 epochs, the default, small and large models) and large models
of the size of foundation models (message hidden size 2048, depth 6, random
initial weights) with batch sizes 256 and 1024. Prediction: 20,000 and
100,000 molecules with chemprop's bundled 300-wide model and with a random
2048-wide model of depth 6.

Every cell is timed ``--repeat`` times; the table shows the median and the
range. Keep the machine otherwise idle while it runs.

Usage::

    zig build -Doptimize=ReleaseFast
    uv run scripts/bench_gpu.py [--parts train,big,predict] [--repeat 3]
"""

from __future__ import annotations

import argparse
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_models as cm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
ZPROP = Path(os.environ.get("ZPROP_BIN", ROOT / "zig-out/bin/zprop"))
CHEMBL = ROOT.parent / "zchem/work/chembl.smi"
WORK = ROOT / "work/bench_gpu"
MODELS = {
    "default (d_h 300)": [],
    "small (d_h 100, FFN 100)": ["--message-hidden-dim", "100", "--ffn-hidden-dim", "100"],
    "large (d_h 600, depth 4, FFN 2x600)": [
        "--message-hidden-dim",
        "600",
        "--depth",
        "4",
        "--ffn-hidden-dim",
        "600",
        "--ffn-num-layers",
        "2",
    ],
}
BIG = ["--message-hidden-dim", "2048", "--depth", "6"]


def timed(cmd: list[str], repeat: int, out: Path | None = None) -> list[float]:
    times = []
    for _ in range(repeat):
        if out is not None and out.exists():
            shutil.rmtree(out)
        t0 = time.perf_counter()
        r = subprocess.run(cmd, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if r.returncode != 0:
            raise SystemExit(f"{' '.join(cmd)} failed:\n{r.stderr[-3000:]}")
        times.append(dt)
    return times


def cell(ts: list[float]) -> str:
    m = statistics.median(ts)
    return f"{m:.2f} s ({min(ts):.2f}-{max(ts):.2f})" if len(ts) > 1 else f"{m:.2f} s"


def row(name: str, cpu: list[float], gpu: list[float]) -> None:
    ratio = statistics.median(cpu) / statistics.median(gpu)
    print(f"| {name} | {cell(cpu)} | {cell(gpu)} | {ratio:.2f}x |", flush=True)


def default_smiles() -> Path:
    if CHEMBL.exists():
        return CHEMBL
    pubchem = ROOT / "work/pubchem_20k.smi"
    if pubchem.exists():
        return pubchem
    return CHEMBL


def train_data(n: int, smiles_file: Path) -> Path:
    path = ROOT / f"work/bench_train/chembl_logp_{n}.csv"
    if path.exists():
        return path
    path = WORK / f"chembl_logp_{n}.csv"
    if not path.exists():
        from rdkit import Chem, rdBase
        from rdkit.Chem import rdMolDescriptors

        rdBase.DisableLog("rdApp.*")
        rows = []
        for line in open(smiles_file):
            s = line.split()[0]
            m = Chem.MolFromSmiles(s)
            if m is not None:
                rows.append(f"{s},{rdMolDescriptors.CalcCrippenDescriptors(m)[0]:.6f}")
            if len(rows) == n:
                break
        path.write_text("smiles,logp\n" + "\n".join(rows) + "\n")
    return path


def train_case(name: str, data: Path, extra: list[str], repeat: int, accel: str) -> None:
    out = WORK / "out"
    base = [str(ZPROP), "train", "-i", str(data), "-o", str(out), "-q", "--pytorch-seed", "0"]
    cpu = timed([*base, *extra], repeat, out)
    gpu = timed([*base, *extra, "--accelerator", accel], repeat, out)
    row(name, cpu, gpu)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--parts", default="train,big,predict")
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--accelerator", default="gpu")
    ap.add_argument("--smiles", type=Path, default=default_smiles())
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    parts = args.parts.split(",")
    print(f"{ZPROP}; {os.cpu_count()} logical CPUs; median of {args.repeat} (range)")
    print("| case | CPU (all threads) | GPU | CPU / GPU |\n|---|---|---|---|")
    if "train" in parts:
        for n in (2000, 20000):
            for name, margs in MODELS.items():
                train_case(
                    f"train {n:,}, 5 epochs, {name}",
                    train_data(n, args.smiles),
                    ["--epochs", "5", *margs],
                    args.repeat,
                    args.accelerator,
                )
    if "big" in parts:
        for n, b in ((2000, 256), (5000, 1024)):
            train_case(
                f"train {n:,}, 3 epochs, d_h 2048 depth 6, batch {b}",
                train_data(n, args.smiles),
                ["--epochs", "3", "--warmup-epochs", "1", "-b", str(b), *BIG],
                max(1, args.repeat - 1),
                args.accelerator,
            )
    if "predict" in parts:
        big_model = WORK / "random_2048_depth6.pt"
        if not big_model.exists():
            g = torch.Generator().manual_seed(0)
            cm.save_model(big_model, cm.make(2048, g, depth=6))
        bundled = cm.CHEMPROP_DATA / "example_model_v2_regression_mol.pt"
        for n in (20000, 100000):
            inp = WORK / f"predict_{n}.csv"
            if not inp.exists():
                cm.write_input(inp, cm.read_smiles(args.smiles, n, set()))
            for mname, model in (
                ("bundled d_h 300", bundled),
                ("random d_h 2048 depth 6", big_model),
            ):
                if n == 100000 and model == big_model and "predict-big" not in parts:
                    continue
                base = [str(ZPROP), "predict", "-i", str(inp), "-o", str(WORK / "p.csv")]
                base += ["--model-paths", str(model), "--skip-invalid"]
                cpu = timed(base, args.repeat)
                gpu = timed([*base, "--accelerator", args.accelerator], args.repeat)
                row(f"predict {n:,}, {mname}", cpu, gpu)
    return 0


if __name__ == "__main__":
    sys.exit(main())
