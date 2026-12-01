"""Wall-clock time of training: `zchemprop train` against `chemprop train
--accelerator cpu`, the same command (data, model, epochs, seeds) for both.

Each run is the whole command (start-up, reading, featurization, training,
validation, test predictions, writing), best of ``--repeat``. chemprop runs
single-threaded (``OMP_NUM_THREADS=1`` and ``VECLIB_MAXIMUM_THREADS=1``) and
with torch's default thread count; zchemprop with the given ``-t`` values.
The data are ChEMBL molecules with RDKit's Crippen logP as the target.

Usage::

    zig build -Doptimize=ReleaseFast
    uv run scripts/bench_train.py [--sizes 2000,20000] [--epochs 5] [--threads 1,4,10]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

ROOT = Path(__file__).resolve().parent.parent
CHEMBL = ROOT.parent / "zchem/work/chembl_20k.smi"
ZCHEMPROP = ROOT / "zig-out/bin/zchemprop"
CHEMPROP = ROOT / ".venv/bin/chemprop"
MODELS = {
    "default (d_h 300, FFN 300)": [],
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


def make_data(path: Path, n: int) -> None:
    rdBase.DisableLog("rdApp.*")
    rows = []
    for line in open(CHEMBL):
        s = line.split()[0]
        m = Chem.MolFromSmiles(s)
        if m is not None:
            rows.append((s, round(rdMolDescriptors.CalcCrippenDescriptors(m)[0], 6)))
        if len(rows) == n:
            break
    pd.DataFrame(rows, columns=["smiles", "logp"]).to_csv(path, index=False)


def timed(cmd: list[str], env: dict[str, str], out: Path, repeat: int) -> float:
    best = float("inf")
    for _ in range(repeat):
        if out.exists():
            shutil.rmtree(out)
        t0 = time.perf_counter()
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        dt = time.perf_counter() - t0
        if r.returncode != 0:
            raise RuntimeError(f"{cmd[0]} failed:\n{(r.stdout + r.stderr)[-2000:]}")
        best = min(best, dt)
    return best


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--sizes", default="2000,20000")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--threads", default=f"1,4,{os.cpu_count()}")
    ap.add_argument("--models", default=",".join(str(i) for i in range(len(MODELS))))
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--work", type=Path, default=ROOT / "work/bench_train")
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    threads = [int(t) for t in args.threads.split(",")]
    models = [list(MODELS.items())[int(i)] for i in args.models.split(",")]
    print(f"{os.cpu_count()} logical CPUs; {args.epochs} epochs (warm-up 2), batch 64, seed 0")
    header = "| molecules | model | chemprop 1 thread | chemprop default threads | " + " | ".join(
        f"zchemprop -t {t}" for t in threads
    )
    print(header + " |")
    print("|" + "---|" * (4 + len(threads)))
    for n in (int(x) for x in args.sizes.split(",")):
        data = args.work / f"chembl_logp_{n}.csv"
        if not data.exists():
            make_data(data, n)
        for name, margs in models:
            common = ["--epochs", str(args.epochs), "--pytorch-seed", "0", *margs]
            out = args.work / "out"
            cells = []
            single = os.environ | {"OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1"}
            cp = [str(CHEMPROP), "train", "-i", str(data), "-o", str(out), "--accelerator", "cpu"]
            cp += ["--remove-checkpoints", *common]
            c1 = timed(cp, single, out, args.repeat)
            cd = timed(cp, dict(os.environ), out, args.repeat)
            cells += [f"{c1:.1f} s", f"{cd:.1f} s"]
            for t in threads:
                zp = [str(ZCHEMPROP), "train", "-i", str(data), "-o", str(out), "-q", "-t", str(t)]
                z = timed([*zp, *common], dict(os.environ), out, args.repeat)
                cells.append(f"{z:.1f} s ({c1 / z:.1f}x)")
            print(f"| {n} | {name} | " + " | ".join(cells) + " |", flush=True)
    print("(x: speed-up over single-threaded chemprop)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
