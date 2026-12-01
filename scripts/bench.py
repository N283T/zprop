"""Wall-clock time of predicting a SMILES file: zchemprop against chemprop on CPU.

chemprop is timed three ways: its ``predict`` command (everything: start-up,
model loading, reading, featurization, Lightning's prediction loop, writing),
and its Python API split into featurization (``make_mol`` and
``SimpleMoleculeMolGraphFeaturizer``, single process, as the CLI does with
``--num-workers 0``) and the network (``BatchMolGraph`` and the forward pass in
batches of 64, at the given torch thread counts). zchemprop is timed as a
command at the given thread counts, with its own split (``--timing``). Each
measurement is the best of ``--repeat`` runs.

Usage::

    zig build -Doptimize=ReleaseFast
    uv run scripts/bench.py ../zchem/work/chembl_20k.smi
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from chemprop.data import BatchMolGraph
from chemprop.featurizers.molgraph import SimpleMoleculeMolGraphFeaturizer
from chemprop.models import MPNN
from chemprop.models.utils import load_model
from chemprop.utils import make_mol
from rdkit import rdBase

rdBase.DisableLog("rdApp.*")

MODEL = (
    Path.home() / "ghq/github.com/chemprop/chemprop/tests/data/example_model_v2_regression_mol.pt"
)


def best(f, repeat: int) -> float:
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return min(times)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("smiles", type=Path)
    ap.add_argument("--limit", type=int, default=20000)
    ap.add_argument("--model", type=Path, default=MODEL)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--zchemprop", default="zig-out/bin/zchemprop")
    ap.add_argument("--threads", default=f"1,4,{os.cpu_count()}")
    ap.add_argument("--skip-cli", action="store_true", help="do not time `chemprop predict`")
    args = ap.parse_args()
    threads = [int(t) for t in args.threads.split(",")]

    work = Path("work/bench")
    work.mkdir(parents=True, exist_ok=True)
    smiles = [line.split()[0] for line in open(args.smiles) if line.strip()][: args.limit]
    inp = work / "input.csv"
    inp.write_text("smiles\n" + "".join(s + "\n" for s in smiles))
    n = len(smiles)
    print(f"{n} molecules, model {args.model.name}, {os.cpu_count()} logical CPUs")
    print(f"torch {torch.__version__}, default torch threads {torch.get_num_threads()}")

    # zchemprop
    for t in threads:
        runs = []
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            r = subprocess.run(
                [
                    args.zchemprop,
                    "predict",
                    "-i",
                    str(inp),
                    "-o",
                    str(work / "z.csv"),
                    "--model-paths",
                    str(args.model),
                    "--timing",
                    "-t",
                    str(t),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            wall = time.perf_counter() - t0
            m = re.search(r"featurization ([\d.]+) s, network ([\d.]+) s", r.stderr)
            assert m is not None, r.stderr
            runs.append((wall, float(m.group(1)), float(m.group(2))))
        wall, z_feat, z_net = min(runs)
        print(
            f"zchemprop  threads {t:2d}: total {wall:7.2f} s   "
            f"featurization {z_feat:6.2f} s   network {z_net:6.2f} s"
        )

    # chemprop, Python API
    model = load_model(args.model)
    assert isinstance(model, MPNN)
    model.eval()
    feat = SimpleMoleculeMolGraphFeaturizer()
    graphs: list = []

    def featurize() -> None:
        graphs.clear()
        graphs.extend(feat(make_mol(s)) for s in smiles)

    t_feat = best(featurize, args.repeat)
    batches = [graphs[k : k + 64] for k in range(0, n, 64)]
    for t in threads:
        torch.set_num_threads(t)

        def network() -> None:
            with torch.no_grad():
                for b in batches:
                    model(BatchMolGraph(b))

        t_net = best(network, args.repeat)
        print(
            f"chemprop   threads {t:2d}: featurization {t_feat:6.2f} s (1 process)   "
            f"network {t_net:6.2f} s"
        )

    if not args.skip_cli:

        def cli() -> None:
            subprocess.run(
                [
                    "chemprop",
                    "predict",
                    "-i",
                    str(inp),
                    "-o",
                    str(work / "c.csv"),
                    "--model-paths",
                    str(args.model),
                    "--accelerator",
                    "cpu",
                ],
                capture_output=True,
                check=True,
            )

        print(f"chemprop predict (CLI, default threads): total {best(cli, args.repeat):7.2f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
