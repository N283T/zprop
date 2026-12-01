"""The exact track: zchemprop on the CPU against another zchemprop binary,
every output file byte for byte.

Runs the same commands (``train`` with many option combinations and thread
counts, ``predict`` and ``fingerprint`` on chemprop's bundled models and the
random variants of ``compare_models.py``, ``featurize``) with both binaries
and compares every file they write. Use it after any change that must not
change a CPU result (for instance against a build of the last release).

Usage::

    zig build -Doptimize=ReleaseFast
    uv run scripts/compare_exact.py BASELINE_BINARY [--new zig-out/bin/zchemprop]
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHEMPROP_DATA = Path.home() / "ghq/github.com/chemprop/chemprop/tests/data"
WORK = ROOT / "work/compare_exact"

TRAIN = [
    [],
    ["-t", "1"],
    ["-t", "3"],
    ["--batch-norm", "--dropout", "0.2", "--grad-clip", "0.5"],
    ["--undirected", "--message-bias", "--depth", "4", "--activation", "PRELU"],
    ["--aggregation", "mean", "--ffn-num-layers", "2", "--ffn-hidden-dim", "40", "30"],
    ["--activation", "ELU", "--aggregation", "sum", "--depth", "1", "--ffn-num-layers", "0"],
    ["--activation", "TANH", "--dropout", "0.1", "--message-hidden-dim", "37"],
    ["--activation", "LEAKYRELU", "--batch-size", "7", "--patience", "2"],
    ["--task-type", "classification", "--target-columns", "cls", "--metrics", "roc", "prc"],
    [
        "--task-type",
        "multiclass",
        "--target-columns",
        "mc",
        "--multiclass-num-classes",
        "3",
        "--metrics",
        "multiclass-mcc",
    ],
    ["--target-columns", "logp", "cls", "--task-weights", "1", "0.5", "--weight-column", "w"],
    ["--ensemble-size", "2", "--num-replicates", "2", "--trace"],
    [
        "--split",
        "scaffold_balanced",
        "--save-smiles-splits",
        "--multi-hot-atom-featurizer-mode",
        "V1",
    ],
]


def write_data(path: Path, n: int) -> None:
    src = ROOT.parent / "zchem/work/chembl_20k.smi"
    lines = []
    with open(src) as f:
        for i, line in enumerate(f):
            s = line.split()[0]
            # Deterministic pseudo-targets: no RDKit needed.
            h = sum(map(ord, s))
            lines.append(f"{s},{(h % 1000) / 100:.2f},{h % 2},{h % 3},{1 + (h % 4) / 4}")
            if i + 1 == n:
                break
    path.write_text("smiles,logp,cls,mc,w\n" + "\n".join(lines) + "\n")


def run(binary: str, args: list[str], out: Path) -> str:
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    r = subprocess.run([binary, *args], capture_output=True, text=True, cwd=out)
    # The log names the output directory; everything else must agree.
    return f"exit {r.returncode}\n" + (r.stdout + r.stderr).replace(str(out), "OUT")


def compare(a: Path, b: Path) -> list[str]:
    fa = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file())
    fb = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file())
    if fa != fb:
        return [f"file lists differ: {set(fa) ^ set(fb)}"]
    return [str(f) for f in fa if not filecmp.cmp(a / f, b / f, shallow=False)]


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("baseline")
    ap.add_argument("--new", default=str(ROOT / "zig-out/bin/zchemprop"))
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    data = WORK / "data.csv"
    write_data(data, args.n)
    smi = WORK / "mols.smi"
    smi.write_text("\n".join(r.split(",")[0] for r in data.read_text().splitlines()[1:]) + "\n")
    cmds: list[tuple[str, list[str]]] = []
    for k, extra in enumerate(TRAIN):
        base = ["train", "-i", str(data), "-o", "run", "--epochs", "4", "--pytorch-seed", "7"]
        if "--target-columns" not in extra:
            base += ["--target-columns", "logp"]
        cmds.append((f"train {k}: {' '.join(extra) or 'default'}", [*base, *extra]))
    models = sorted(CHEMPROP_DATA.glob("example_model_v2_*mol*.pt"))
    models = [m for m in models if "rxn" not in m.name and "+mol" not in m.name]
    models += sorted((ROOT / "work/compare_gpu/inference/variants").glob("*.pt"))
    for m in models:
        cmds.append(
            (
                f"predict {m.name}",
                [
                    "predict",
                    "-i",
                    str(data),
                    "-o",
                    "p.csv",
                    "--model-paths",
                    str(m),
                    "--raw-outputs",
                ],
            )
        )
        cmds.append(
            (
                f"fingerprint {m.name}",
                ["fingerprint", "-i", str(data), "-o", "f.csv", "--model-paths", str(m)],
            )
        )
    cmds.append(("featurize", ["featurize", "-i", str(smi), "-o", "feat.txt"]))
    bad = 0
    for name, cargs in cmds:
        la = run(args.baseline, cargs, WORK / "a")
        lb = run(args.new, cargs, WORK / "b")
        diff = compare(WORK / "a", WORK / "b")
        if la != lb:
            diff.append("log")
        ok = not diff
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name}" + ("" if ok else f": {diff}"), flush=True)
        if not ok and la != lb:
            print("--- baseline\n" + la[-1500:] + "\n--- new\n" + lb[-1500:])
    print(f"{len(cmds)} commands; " + ("all identical" if bad == 0 else f"{bad} differ"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
