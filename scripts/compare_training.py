"""`zchemprop train` against `chemprop train` (CPU, --pytorch-seed given).

For every case the script runs chemprop through ``train_harness.py`` twice,
once as is and once with every initial weight moved by one ulp up or down
(random signs), and zchemprop twice (all threads and one thread), then checks:

- splits.json, the initial weights (bit for bit), the batch order of every
  epoch and the learning rate of every step (exact up to libm's pow);
- per-step loss, per-epoch train_loss, val_loss and val metrics, the final
  weights, the test predictions and the test metrics: within a tolerance
  derived from chemprop itself (below);
- the best epoch;
- that chemprop loads zchemprop's best.pt (strict) and predicts what zchemprop
  wrote, and that ``zchemprop predict`` on chemprop's best.pt gives chemprop's
  test predictions;
- that zchemprop's outputs are byte-identical for both thread counts.

Tolerance. A float32 training run is sensitive to rounding: any change in
the rounding of its arithmetic (a summation order, one ulp of one weight)
is amplified, slowly at first, and at times abruptly when a discrete event
(a unit crossing an activation's kink, a selection between near-equal
values) goes the other way. zchemprop's products and chemprop's (from
Accelerate) round differently, so the two runs drift apart in the same way.
The tolerance is measured, per case and per quantity, from two runs that
differ only in rounding: chemprop with its matrix products computed in
float64 (``train_harness.py --f64-linear``; the difference is exactly
chemprop's own product rounding) and zchemprop started with every initial
weight one ulp away (``--perturb-init``). With ``cal`` the larger of the two
deviations, a quantity passes when zchemprop's deviation from chemprop is
``dev_z <= K * cal + floor`` with ``K = 3`` (two samples of a random
process, so a small factor rather than 1); the floors (1e-6 relative for
losses and metrics, 1e-5 for predictions) cover quantities neither
calibration run happens to move. All deviations and the ratio
``dev_z / cal`` are printed.

Usage::

    zig build -Doptimize=ReleaseFast
    uv run scripts/compare_training.py [--cases a,b] [--work DIR] [--keep]
    uv run scripts/compare_training.py --list

The scaffold-balanced split is checked separately (``--cases scaffold``):
RDKit 2026.09.2's MurckoDecompose raises in chemprop's environment, so
astartes' scaffold split runs on RDKit 2025.9.1 in a child process (uv) and
its partition is compared with zchemprop's splits.json.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
CHEMPROP_DATA = Path.home() / "ghq/github.com/chemprop/chemprop/tests/data"
CHEMBL = ROOT.parent / "zchem/work/chembl_20k.smi"
ZCHEMPROP = ROOT / "zig-out/bin/zchemprop"
HARNESS = ROOT / "scripts/train_harness.py"
K = 3.0


@dataclass
class Case:
    name: str
    data: str
    args: list[str]
    note: str = ""
    # Quantities the comparison skips, with the reason.
    skip: dict[str, str] = field(default_factory=dict)


def cases() -> list[Case]:
    reg = "regression.csv"
    return [
        Case("reg", reg, ["--epochs", "8"], "default regression"),
        Case("reg_multitask", "multitask.csv", ["--epochs", "6"], "12 QM9 tasks"),
        Case(
            "reg_weights_clip",
            "weighted.csv",
            ["--epochs", "6", "-w", "wt", "--task-weights", "2.5", "--grad-clip", "0.3"],
            "row weights, task weight, clipping",
        ),
        Case(
            "cls",
            "classification.csv",
            [
                "--epochs",
                "6",
                "--task-type",
                "classification",
                "--metrics",
                "roc",
                "prc",
                "accuracy",
                "f1",
                "binary-mcc",
            ],
            "12 tasks, 16% missing",
        ),
        Case(
            "cls_track_roc",
            "classification.csv",
            [
                "--epochs",
                "6",
                "--task-type",
                "classification",
                "--tracking-metric",
                "roc",
                "--patience",
                "2",
            ],
            "tracking roc (mode max), early stopping",
        ),
        Case(
            "multiclass",
            "multiclass.csv",
            [
                "--epochs",
                "6",
                "--task-type",
                "multiclass",
                "--multiclass-num-classes",
                "3",
                "--task-weights",
                "1",
                "0.5",
            ],
            "2 tasks, 3 classes, missing labels",
        ),
        Case("bn", reg, ["--epochs", "6", "--batch-norm", "-b", "25"], "batch norm"),
        Case(
            "arch",
            reg,
            [
                "--epochs",
                "5",
                "--activation",
                "LEAKYRELU",
                "--aggregation",
                "mean",
                "--depth",
                "4",
                "--ffn-num-layers",
                "2",
                "--ffn-hidden-dim",
                "200",
                "--message-hidden-dim",
                "128",
                "--message-bias",
                "--undirected",
                "--metrics",
                "rmse",
                "mae",
                "r2",
            ],
            "LeakyReLU, mean, depth 4, 2 FFN layers, bias, undirected",
        ),
        Case(
            "prelu",
            reg,
            ["--epochs", "5", "--activation", "PRELU", "--aggregation", "sum", "--depth", "2"],
            "PReLU (one weight shared), sum",
        ),
        Case("elu", reg, ["--epochs", "5", "--activation", "ELU", "--ffn-num-layers", "0"], "ELU"),
        Case("tanh", reg, ["--epochs", "5", "--activation", "TANH", "--depth", "1"], "tanh"),
        Case(
            "ensemble",
            reg,
            [
                "--epochs",
                "4",
                "--ensemble-size",
                "2",
                "--num-replicates",
                "2",
                "--split-sizes",
                "0.7",
                "0.1",
                "0.2",
                "--data-seed",
                "3",
            ],
            "shared sampler, replicates, size normalization",
        ),
        Case(
            "splits_column",
            "with_splits.csv",
            ["--epochs", "5", "--splits-column", "split"],
            "--splits-column",
        ),
        Case(
            "two_way",
            reg,
            ["--epochs", "4", "--split-sizes", "0.9", "0.1", "0", "--warmup-epochs", "0"],
            "no test set, no warmup",
        ),
        Case(
            "no_val",
            reg,
            ["--epochs", "4", "--split-sizes", "0.9", "0", "0.1"],
            "no validation set (train_loss tracked)",
        ),
    ]


# --- data ------------------------------------------------------------------------


def prepare_data(work: Path) -> dict[str, Path]:
    d = work / "data"
    d.mkdir(parents=True, exist_ok=True)
    out = {
        "regression.csv": CHEMPROP_DATA / "regression.csv",
        "classification.csv": CHEMPROP_DATA / "classification.csv",
        "multitask.csv": CHEMPROP_DATA / "regression/mol_multitask.csv",
        "with_splits.csv": CHEMPROP_DATA / "regression/mol/mol_with_splits.csv",
    }
    w = d / "weighted.csv"
    if not w.exists():
        df = pd.read_csv(out["regression.csv"])
        df["wt"] = np.random.default_rng(0).uniform(0.2, 2.0, len(df)).round(4)
        df.to_csv(w, index=False)
    out["weighted.csv"] = w
    m = d / "multiclass.csv"
    if not m.exists():
        from rdkit import Chem, rdBase
        from rdkit.Chem import rdMolDescriptors

        rdBase.DisableLog("rdApp.*")
        smiles = [line.split()[0] for line in open(CHEMBL)][:600]
        mols = [Chem.MolFromSmiles(s) for s in smiles]
        logp = np.array([rdMolDescriptors.CalcCrippenDescriptors(x)[0] for x in mols])
        tpsa = np.array([rdMolDescriptors.CalcTPSA(x) for x in mols])
        rg = np.random.default_rng(1)

        def classes(v: np.ndarray) -> list[str]:
            cuts = np.quantile(v, [1 / 3, 2 / 3])
            c = np.digitize(v, cuts)
            return ["" if rg.random() < 0.1 else str(int(x)) for x in c]

        pd.DataFrame(
            {"smiles": smiles, "logp_class": classes(logp), "tpsa_class": classes(tpsa)}
        ).to_csv(m, index=False)
    out["multiclass.csv"] = m
    return out


# --- runs ------------------------------------------------------------------------


def chemprop_args(case: Case) -> list[str]:
    """zchemprop's --task-type is chemprop's -t."""
    args = []
    for a in case.args:
        args.append(a)
    return args


def run_chemprop(case: Case, data: Path, out: Path, calibrate: bool) -> dict:
    if out.exists():
        shutil.rmtree(out)
    trace = out.with_suffix(".json")
    cmd = [sys.executable, str(HARNESS), str(trace)]
    if calibrate:
        cmd += ["--f64-linear"]
    cmd += ["--", "-i", str(data), "-o", str(out), "--accelerator", "cpu", "--pytorch-seed", "42"]
    cmd += chemprop_args(case)
    r = subprocess.run(cmd, capture_output=True, text=True)
    log = r.stdout + r.stderr
    if r.returncode != 0:
        raise RuntimeError(f"chemprop failed ({case.name}):\n{log[-3000:]}")
    t = json.load(open(trace))
    t["log"] = log
    return t


def run_zchemprop(case: Case, data: Path, out: Path, threads: int, perturb: bool = False) -> str:
    if out.exists():
        shutil.rmtree(out)
    cmd = [str(ZCHEMPROP), "train", "-i", str(data), "-o", str(out), "--pytorch-seed", "42"]
    cmd += ["--trace", "-t", str(threads), *case.args]
    if perturb:
        cmd += ["--perturb-init", "1"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"zchemprop failed ({case.name}):\n{r.stderr[-3000:]}")
    return r.stderr


def model_dirs(root: Path) -> list[Path]:
    dirs = sorted(root.glob("model_*")) + sorted(root.glob("replicate_*/model_*"))
    return sorted(dirs, key=lambda p: (p.parent.name, p.name))


# --- checks ----------------------------------------------------------------------


@dataclass
class Check:
    name: str
    dev_z: float
    dev_c: float | None = None
    floor: float = 0.0
    exact: bool = False
    note: str = ""
    # zchemprop against itself started one ulp away.
    dev_u: float | None = None

    @property
    def calibration(self) -> float:
        return max(self.dev_c or 0.0, self.dev_u or 0.0)

    @property
    def tol(self) -> float:
        if self.exact:
            return self.floor
        return K * self.calibration + self.floor

    @property
    def ok(self) -> bool:
        return (not math.isnan(self.dev_z)) and self.dev_z <= self.tol


def rel(a, b) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if a.shape != b.shape:
        return float("inf")
    if a.size == 0:
        return 0.0
    both_nan = np.isnan(a) & np.isnan(b)
    d = np.abs(a - b) / np.maximum(np.abs(b), 1e-12)
    d[both_nan] = 0
    return float(np.nanmax(np.where(np.isnan(d), np.inf, d)))


def state_dict(path: Path) -> dict[str, np.ndarray]:
    d = torch.load(path, map_location="cpu", weights_only=False)
    sd = d["state_dict"] if "state_dict" in d else d
    return {k: v.numpy() for k, v in sd.items() if not k.startswith("metrics.")}


def weight_dev(final: dict, ref: dict, init: dict) -> float:
    """Largest |difference| of a parameter relative to how far training moved
    that tensor (max |final - init|)."""
    worst = 0.0
    for k, v in ref.items():
        if k not in init or k.startswith("predictor.criterion") or "output_transform" in k:
            continue
        if k not in final:
            return float("inf")
        moved = float(np.abs(v.astype(np.float64) - init[k]).max())
        if moved == 0:
            continue
        worst = max(worst, float(np.abs(final[k].astype(np.float64) - v).max()) / moved)
    return worst


def parse_test_metrics(log: str, pattern: str) -> dict[tuple[int, str], float]:
    out = {}
    count: dict[str, int] = {}
    for m in re.finditer(pattern, log):
        name, value = m.group("name"), float(m.group("v"))
        j = count.get(name, 0)
        count[name] = j + 1
        out[(j, name)] = value
    return out


def read_preds(path: Path, task: str) -> np.ndarray:
    df = pd.read_csv(path)
    if task == "multiclass":
        cols = [c for c in df.columns if c.endswith("_prob")]
        return np.array(
            [[[float(x) for x in s.split(",")] for s in df[c]] for c in cols], np.float64
        ).transpose(1, 0, 2)
    return df.iloc[:, 1:].to_numpy(np.float64)


def chemprop_predict(model: Path, smiles: list[str]) -> np.ndarray:
    from chemprop.data import MoleculeDatapoint, MoleculeDataset, build_dataloader
    from chemprop.models import MPNN

    m = MPNN.load_from_file(model, map_location="cpu", strict=True)
    m.eval()
    points: list[MoleculeDatapoint] = [MoleculeDatapoint.from_smi(s) for s in smiles]  # ty: ignore[invalid-assignment]
    ds = MoleculeDataset(points)
    with torch.no_grad():
        return torch.cat([m(b.bmg) for b in build_dataloader(ds, 64, shuffle=False)]).numpy()


def task_of(case: Case) -> str:
    if "--task-type" in case.args:
        return case.args[case.args.index("--task-type") + 1]
    return "regression"


def compare(case: Case, data: Path, work: Path) -> list[Check]:
    base = work / case.name
    base.mkdir(parents=True, exist_ok=True)
    c = run_chemprop(case, data, base / "chemprop", False)
    cp = run_chemprop(case, data, base / "chemprop_f64", True)
    zlog = run_zchemprop(case, data, base / "zchemprop", 0)
    run_zchemprop(case, data, base / "zchemprop_t1", 1)
    ulog = run_zchemprop(case, data, base / "zchemprop_ulp", 0, perturb=True)
    checks: list[Check] = []
    task = task_of(case)
    cdir, pdir, zdir, z1dir, udir = (
        base / x for x in ("chemprop", "chemprop_f64", "zchemprop", "zchemprop_t1", "zchemprop_ulp")
    )

    # Thread independence: every output file byte for byte.
    diff = 0
    for f in zdir.rglob("*"):
        if f.is_file():
            g = z1dir / f.relative_to(zdir)
            diff += int(not g.exists() or g.read_bytes() != f.read_bytes())
    checks.append(Check("threads: files differing (-t 0 vs -t 1)", diff, exact=True))

    if (cdir / "splits.json").exists():
        same = json.load(open(cdir / "splits.json")) == json.load(open(zdir / "splits.json"))
        checks.append(Check("splits.json differs", float(not same), exact=True))

    cmodels, zmodels, pmodels, umodels = (model_dirs(x) for x in (cdir, zdir, pdir, udir))
    checks.append(Check("model count differs", float(len(cmodels) != len(zmodels)), exact=True))
    orders_c = list(c["orders"])
    for j, (cm, zm, pm, um) in enumerate(zip(cmodels, zmodels, pmodels, umodels, strict=False)):
        tag = f"{cm.parent.name + '/' if cm.parent != cdir else ''}{cm.name}"
        tc, tp = c["models"][j], cp["models"][j]
        tz = json.load(open(zm / "trace.json"))
        tu = json.load(open(um / "trace.json"))
        init_c = {k: v.numpy() for k, v in torch.load(cm / "init_state.pt").items()}
        init_z = state_dict(zm / "init.pt")
        bad = sum(
            int(not np.array_equal(init_z[k], v))
            for k, v in init_c.items()
            if k in init_z and not k.startswith("metrics.")
        )
        missing = sum(
            int(k not in init_z)
            for k in init_c
            if not k.startswith(("metrics.", "bn.running", "bn.num_batches"))
        )
        checks.append(Check(f"{tag}: initial tensors not bit-identical", bad + missing, exact=True))
        n_epochs = len(tz["orders"])
        oc = orders_c[:n_epochs]
        orders_c = orders_c[n_epochs:]
        checks.append(
            Check(
                f"{tag}: epochs with another batch order",
                sum(int(a != b) for a, b in zip(oc, tz["orders"], strict=False))
                + abs(len(oc) - n_epochs),
                exact=True,
            )
        )
        checks.append(
            Check(f"{tag}: step count difference", abs(len(tc["lr"]) - len(tz["lr"])), exact=True)
        )
        checks.append(
            Check(
                f"{tag}: learning rate (max rel)", rel(tz["lr"], tc["lr"]), floor=1e-12, exact=True
            )
        )
        checks.append(
            Check(
                f"{tag}: step loss (max rel)",
                rel(tz["loss"], tc["loss"]),
                rel(tp["loss"], tc["loss"]),
                floor=1e-6,
                dev_u=rel(tu["loss"], tz["loss"]),
            )
        )
        ce = [e for e in tc["epochs"]]
        pe = [e for e in tp["epochs"]]
        zm_csv = pd.read_csv(zm / "metrics.csv")
        um_csv = pd.read_csv(um / "metrics.csv")
        for key, zkey in (("train_loss_epoch", "train_loss_epoch"), ("val_loss", "val_loss")):
            if key not in ce[0]:
                continue
            cv = [e[key] for e in ce]
            pv = [e.get(key, np.nan) for e in pe]
            zv = zm_csv[zkey].to_numpy()[: len(cv)]
            uv = um_csv[zkey].to_numpy()[: len(cv)]
            checks.append(
                Check(
                    f"{tag}: {key} per epoch (max rel)",
                    rel(zv, cv),
                    rel(pv, cv),
                    floor=1e-6,
                    dev_u=rel(uv, zv),
                )
            )
        for col in [x for x in zm_csv.columns if x.startswith("val/")]:
            if col not in ce[0]:
                continue
            cv = [e[col] for e in ce]
            pv = [e.get(col, np.nan) for e in pe]
            checks.append(
                Check(
                    f"{tag}: {col} per epoch (max rel)",
                    rel(zm_csv[col].to_numpy()[: len(cv)], cv),
                    rel(pv, cv),
                    floor=1e-6,
                    dev_u=rel(um_csv[col].to_numpy()[: len(cv)], zm_csv[col].to_numpy()[: len(cv)]),
                )
            )
        # Best epoch and final weights.
        best_c = first_int(r"best-epoch=(\d+)", str(next((cm / "checkpoints").glob("best-*"))))
        best_z = first_int(r"best epoch (\d+); model written to", zlog_models(zlog)[j])
        checks.append(
            Check(
                f"{tag}: best epoch differs ({best_z} vs {best_c})",
                float(best_z != best_c),
                exact=True,
            )
        )
        sd_c, sd_p, sd_z, sd_u = (
            state_dict(cm / "best.pt"),
            state_dict(pm / "best.pt"),
            state_dict(zm / "best.pt"),
            state_dict(um / "best.pt"),
        )
        checks.append(
            Check(
                f"{tag}: final weights (max |diff| / max |moved|)",
                weight_dev(sd_z, sd_c, init_c),
                weight_dev(sd_p, sd_c, init_c),
                floor=1e-6,
                dev_u=weight_dev(sd_u, sd_z, init_c),
            )
        )
        # Test predictions and metrics.
        if (cm / "test_predictions.csv").exists():
            pc, pz, pp, pu = (
                read_preds(x / "test_predictions.csv", task) for x in (cm, zm, pm, um)
            )
            scale = max(float(np.nanmax(np.abs(pc))), 1e-12)
            checks.append(
                Check(
                    f"{tag}: test predictions (max |diff| / max |pred|)",
                    float(np.nanmax(np.abs(pz - pc))) / scale,
                    float(np.nanmax(np.abs(pp - pc))) / scale,
                    floor=1e-5,
                    dev_u=float(np.nanmax(np.abs(pu - pz))) / scale,
                )
            )
            smiles = pd.read_csv(zm / "test_predictions.csv").iloc[:, 0].tolist()
            mine = chemprop_predict(zm / "best.pt", smiles)
            mine = mine if task == "multiclass" else mine.reshape(len(smiles), -1)
            checks.append(
                Check(
                    f"{tag}: chemprop on zchemprop's best.pt vs zchemprop (max rel)",
                    rel(mine, pz) if task != "classification" else float(np.abs(mine - pz).max()),
                    floor=1e-5,
                    exact=True,
                )
            )
            zp = base / f"zpredict_{j}.csv"
            subprocess.run(
                [
                    str(ZCHEMPROP),
                    "predict",
                    "-i",
                    str(cm / "test_predictions.csv"),
                    "--model-paths",
                    str(cm / "best.pt"),
                    "-o",
                    str(zp),
                    *(["--raw-outputs"] if task == "multiclass" else []),
                ],
                check=True,
                capture_output=True,
            )
            zpv = pd.read_csv(zp)
            ncol = pc.shape[1] * (pc.shape[2] if pc.ndim == 3 else 1)
            got = zpv.iloc[:, -ncol:].to_numpy(np.float64).reshape(pc.shape)
            checks.append(
                Check(
                    f"{tag}: zchemprop predict on chemprop's best.pt (max |diff| / max |pred|)",
                    float(np.abs(got - pc).max()) / scale,
                    floor=1e-5,
                    exact=True,
                )
            )
    # Test metrics as logged.
    tc_m = parse_test_metrics(c["log"], r"test/(?P<name>[\w-]+): (?P<v>[-+0-9.eEnaN]+)")
    tp_m = parse_test_metrics(cp["log"], r"test/(?P<name>[\w-]+): (?P<v>[-+0-9.eEnaN]+)")
    tz_m = parse_test_metrics(zlog, r"test/(?P<name>[\w-]+): (?P<v>[-+0-9.eEnaN]+)")
    tu_m = parse_test_metrics(ulog, r"test/(?P<name>[\w-]+): (?P<v>[-+0-9.eEnaN]+)")
    for key, v in tc_m.items():
        if key not in tz_m:
            checks.append(Check(f"test/{key[1]} (model {key[0]}) missing", 1.0, exact=True))
            continue
        checks.append(
            Check(
                f"model {key[0]}: test/{key[1]} (rel)",
                rel([tz_m[key]], [v]),
                rel([tp_m.get(key, np.nan)], [v]),
                floor=1e-6,
                dev_u=rel([tu_m.get(key, np.nan)], [tz_m[key]]),
            )
        )
    return checks


def first_int(pattern: str, text: str) -> int:
    m = re.search(pattern, text)
    if m is None:
        raise RuntimeError(f"no match for {pattern!r} in {text!r}")
    return int(m.group(1))


def zlog_models(log: str) -> list[str]:
    return [line for line in log.splitlines() if "best epoch" in line]


# --- scaffold split ----------------------------------------------------------------

SCAFFOLD_ORACLE = r"""
import json, sys, copy, warnings
import numpy as np
from rdkit import Chem
from astartes.molecules import train_val_test_split_molecules, train_test_split_molecules
warnings.simplefilter("ignore")
smiles = [l.split(",")[0] for l in open(sys.argv[1]).read().splitlines()[1:]]
sizes = [float(x) for x in sys.argv[2].split(",")]
seed = int(sys.argv[3])
mols = []
for s in smiles:
    m = Chem.MolFromSmiles(s)
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    mols.append(m)
kw = dict(train_size=sizes[0], test_size=sizes[2], return_indices=True, random_state=seed)
if sizes[1] == 0 or sizes[2] == 0:
    if sizes[2] == 0:
        kw["test_size"] = sizes[1]
    r = train_test_split_molecules(np.array(mols), sampler="scaffold", **kw)
    tr, te = r[-2], r[-1]
    va = []
    if sizes[2] == 0:
        va, te = te, []
else:
    kw["val_size"] = sizes[1]
    r = train_val_test_split_molecules(np.array(mols), sampler="scaffold", **kw)
    tr, va, te = r[-3], r[-2], r[-1]
sets = {"train": tr, "val": va, "test": te}
print(json.dumps({k: [int(i) for i in v] for k, v in sets.items()}))
"""


def scaffold_checks(data: dict[str, Path], work: Path) -> list[Check]:
    out = work / "scaffold"
    out.mkdir(parents=True, exist_ok=True)
    oracle = out / "oracle.py"
    oracle.write_text(SCAFFOLD_ORACLE)
    checks = []
    chembl = out / "chembl_2000.csv"
    if not chembl.exists():
        smiles = [line.split()[0] for line in open(CHEMBL)][:2000]
        pd.DataFrame({"smiles": smiles, "y": np.arange(len(smiles), dtype=float)}).to_csv(
            chembl, index=False
        )
    for name, path in (
        ("regression", data["regression.csv"]),
        ("classification", data["classification.csv"]),
        ("chembl2000", chembl),
    ):
        for sizes in ((0.8, 0.1, 0.1), (0.7, 0.1, 0.2), (0.9, 0.1, 0.0)):
            for seed in (0, 1, 7):
                r = subprocess.run(
                    [
                        "uv",
                        "run",
                        "--no-project",
                        "--with",
                        "rdkit==2025.9.1",
                        "--with",
                        "astartes[molecules]==1.3.3",
                        "python",
                        "-I",
                        str(oracle),
                        str(path),
                        ",".join(map(str, sizes)),
                        str(seed),
                    ],
                    capture_output=True,
                    text=True,
                )
                if r.returncode != 0:
                    checks.append(
                        Check(
                            f"scaffold oracle failed {name} {sizes} {seed}: {r.stderr[-300:]}",
                            1.0,
                            exact=True,
                        )
                    )
                    continue
                ref = json.loads(r.stdout.strip().splitlines()[-1])
                zd = out / f"z_{name}_{seed}_{'_'.join(map(str, sizes))}"
                if zd.exists():
                    shutil.rmtree(zd)
                z = subprocess.run(
                    [
                        str(ZCHEMPROP),
                        "train",
                        "-i",
                        str(path),
                        "-o",
                        str(zd),
                        "--split",
                        "scaffold_balanced",
                        "--split-sizes",
                        *map(str, sizes),
                        "--data-seed",
                        str(seed),
                        "--epochs",
                        "1",
                        "--warmup-epochs",
                        "0",
                        "--pytorch-seed",
                        "0",
                        "-q",
                        "--task-type",
                        "classification" if name == "classification" else "regression",
                    ],
                    capture_output=True,
                    text=True,
                )
                if z.returncode != 0:
                    checks.append(
                        Check(
                            f"scaffold zchemprop failed {name}: {z.stderr[-300:]}", 1.0, exact=True
                        )
                    )
                    continue
                mine = json.load(open(zd / "splits.json"))[0]
                checks.append(
                    Check(
                        f"scaffold {name} sizes {sizes} seed {seed}: partition differs",
                        float(mine != ref),
                        exact=True,
                    )
                )
    return checks


# --- main -------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--cases", help="comma-separated case names (default: all, and scaffold)")
    ap.add_argument("--work", type=Path, default=ROOT / "work/compare_training")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    all_cases = cases()
    if args.list:
        for c in all_cases:
            print(f"{c.name:18s} {c.note}")
        print(f"{'scaffold':18s} scaffold_balanced partitions against astartes on RDKit 2025.9.1")
        return 0
    wanted = (
        set(args.cases.split(",")) if args.cases else {c.name for c in all_cases} | {"scaffold"}
    )
    args.work.mkdir(parents=True, exist_ok=True)
    data = prepare_data(args.work)
    failed = 0
    total = 0
    for case in all_cases:
        if case.name not in wanted:
            continue
        print(f"== {case.name}: {case.note}", flush=True)
        try:
            checks = compare(case, data[case.data], args.work)
        except Exception as e:  # report and go on
            print(f"   FAILED TO RUN: {e}")
            failed += 1
            total += 1
            continue
        for ch in checks:
            total += 1
            failed += int(not ch.ok)
            if ch.exact:
                print(
                    f"   {'ok  ' if ch.ok else 'FAIL'} {ch.name}: {ch.dev_z:.3g}"
                    + (f" (tol {ch.tol:.1g})" if ch.tol else "")
                )
            else:
                cal = ch.calibration
                ratio = ch.dev_z / cal if cal else float("nan")
                print(
                    f"   {'ok  ' if ch.ok else 'FAIL'} {ch.name}: zchemprop {ch.dev_z:.3g}; "
                    f"chemprop f64 products {ch.dev_c or 0:.3g}, "
                    f"zchemprop 1-ulp {ch.dev_u or 0:.3g} "
                    f"(ratio {ratio:.2g}), tol {ch.tol:.3g}"
                )
    if "scaffold" in wanted:
        print(
            "== scaffold: scaffold_balanced partitions against astartes (RDKit 2025.9.1)",
            flush=True,
        )
        for ch in scaffold_checks(data, args.work):
            total += 1
            failed += int(not ch.ok)
            print(f"   {'ok  ' if ch.ok else 'FAIL'} {ch.name}: {ch.dev_z:.3g}")
    print(f"{total - failed} of {total} checks passed")
    print("all checks passed" if failed == 0 else f"{failed} checks FAILED")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
