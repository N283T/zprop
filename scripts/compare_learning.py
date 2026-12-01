"""Learning quality of `zchemprop train` against `chemprop train`, beyond
step-by-step parity: the same task trained by both from several seeds, test
RMSE and validation curves compared as distributions.

The task is RDKit's Crippen logP (MolLogP) of ChEMBL molecules (a target
every model can learn, computed here, so the data are reproducible). Each
configuration is trained with pytorch seeds 0..S-1 (and the same data seed)
by both tools. Without dropout the two runs of a seed are the same
computation up to float32 rounding; with dropout they are not (zchemprop's
dropout masks come from its own generator), so only the distributions can be
compared. The check passes when, for every configuration, the mean test
RMSE and the mean test MAE of zchemprop are within 3 standard errors of
chemprop's (pooled over both, at least 1% of the mean). The RMSE is
dominated by the odd test molecule far outside the training range (an error
of 13 to 15 log units in every run of the default sample), the MAE is not.

After the warm-up this training is chaotic: chemprop against itself with
float64 matrix products, zchemprop from a start one ulp away, and zchemprop
against chemprop all depart by 1e-4 around step 45 and by 4e-2 by step 70
(seed 0, default settings), so runs of the same seed end as independent
draws.

Usage::

    zig build -Doptimize=ReleaseFast
    uv run scripts/compare_learning.py [--n 5000] [--seeds 3] [--epochs 30]
"""

from __future__ import annotations

import argparse
import math
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase
from rdkit.Chem import rdMolDescriptors

ROOT = Path(__file__).resolve().parent.parent
CHEMBL = ROOT.parent / "zchem/work/chembl_20k.smi"
ZCHEMPROP = ROOT / "zig-out/bin/zchemprop"
CHEMPROP = ROOT / ".venv/bin/chemprop"


def make_data(path: Path, n: int) -> None:
    rdBase.DisableLog("rdApp.*")
    rows = []
    for line in open(CHEMBL):
        s = line.split()[0]
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        rows.append((s, round(rdMolDescriptors.CalcCrippenDescriptors(m)[0], 6)))
        if len(rows) == n:
            break
    pd.DataFrame(rows, columns=["smiles", "logp"]).to_csv(path, index=False)


def chemprop_val_curve(out: Path) -> np.ndarray:
    m = pd.read_csv(next(out.glob("model_0/trainer_logs/version_0/metrics.csv")))
    v = m.dropna(subset=["val_loss"]).groupby("epoch")["val_loss"].last()
    return v.to_numpy()


def test_mae(data: Path, out: Path) -> float:
    """MAE of test_predictions.csv against the data (robust to the odd
    molecule far outside the training range, which dominates the RMSE)."""
    import json

    df = pd.read_csv(data)
    test = json.load(open(out / "splits.json"))[0]["test"]
    y = df["logp"].to_numpy()[test]
    p = pd.read_csv(out / "model_0/test_predictions.csv")["logp"].to_numpy()
    return float(np.mean(np.abs(p - y)))


def run(
    tool: str, data: Path, out: Path, seed: int, args: list[str]
) -> tuple[float, np.ndarray, float, float]:
    if out.exists():
        shutil.rmtree(out)
    t0 = time.perf_counter()
    if tool == "chemprop":
        cmd = [str(CHEMPROP), "train", "-i", str(data), "-o", str(out), "--accelerator", "cpu"]
        cmd += ["--pytorch-seed", str(seed), "--remove-checkpoints", *args]
    else:
        cmd = [str(ZCHEMPROP), "train", "-i", str(data), "-o", str(out), "-q"]
        cmd += ["--pytorch-seed", str(seed), *args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    log = r.stdout + r.stderr
    if r.returncode != 0:
        raise RuntimeError(f"{tool} failed:\n{log[-2000:]}")
    m = re.search(r"test/mse: ([-+0-9.eE]+)", log)
    if m is None:
        raise RuntimeError(f"{tool}: no test/mse in the log")
    mse = float(m.group(1))
    if tool == "chemprop":
        curve = chemprop_val_curve(out)
    else:
        curve = pd.read_csv(out / "model_0/metrics.csv")["val_loss"].to_numpy()
    return math.sqrt(mse), curve, dt, test_mae(data, out)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--work", type=Path, default=ROOT / "work/compare_learning")
    args = ap.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    data = args.work / f"chembl_logp_{args.n}.csv"
    if not data.exists():
        make_data(data, args.n)
    configs = {
        "default": ["--epochs", str(args.epochs)],
        "dropout 0.2": ["--epochs", str(args.epochs), "--dropout", "0.2"],
        "batch norm": ["--epochs", str(args.epochs), "--batch-norm"],
    }
    ok = True
    print(
        f"{args.n} ChEMBL molecules, target Crippen logP, {args.epochs} epochs, "
        f"seeds 0..{args.seeds - 1}"
    )
    for name, cargs in configs.items():
        res: dict[str, list] = {"chemprop": [], "zchemprop": []}
        for seed in range(args.seeds):
            for tool in res:
                out = args.work / f"{name.replace(' ', '_')}_{tool}_{seed}"
                res[tool].append(run(tool, data, out, seed, cargs))
        print(f"== {name}")
        for label, idx in (("RMSE", 0), ("MAE", 3)):
            rm = {t: np.array([r[idx] for r in v]) for t, v in res.items()}
            for t in res:
                times = [r[2] for r in res[t]]
                sd_t = rm[t].std(ddof=1) if len(rm[t]) > 1 else 0
                print(
                    f"   {t:9s} test {label:4s} {' '.join(f'{x:.4f}' for x in rm[t])}  "
                    f"mean {rm[t].mean():.4f} sd {sd_t:.4f}  wall {np.mean(times):.1f} s"
                )
            n = len(rm["chemprop"])
            pooled = np.concatenate(
                [rm["chemprop"] - rm["chemprop"].mean(), rm["zchemprop"] - rm["zchemprop"].mean()]
            )
            sd = math.sqrt((pooled**2).sum() / max(1, 2 * n - 2))
            se = sd * math.sqrt(2 / n)
            diff = rm["zchemprop"].mean() - rm["chemprop"].mean()
            bound = max(3 * se, 0.01 * rm["chemprop"].mean())
            passed = abs(diff) <= bound
            ok &= passed
            print(
                f"   {label}: difference of means {diff:+.4f} (bound {bound:.4f}): "
                f"{'ok' if passed else 'FAIL'}"
            )
        cc = np.mean([r[1] for r in res["chemprop"]], axis=0)
        zc = np.mean([r[1] for r in res["zchemprop"]], axis=0)
        k = min(len(cc), len(zc))
        marks = sorted({0, 1, 2, 4, 9, k // 2, k - 1} & set(range(k)))
        print(
            "   mean val_loss by epoch: "
            + "  ".join(f"{e}: {cc[e]:.4f}/{zc[e]:.4f}" for e in marks)
            + "  (chemprop/zchemprop)"
        )
    print("all checks passed" if ok else "some checks FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
