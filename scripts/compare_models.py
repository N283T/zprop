"""Predictions and fingerprints of zchemprop against chemprop (Python, the oracle).

Subcommands:

``bundled``
    Every model file under chemprop's ``tests/data``: the ones zchemprop
    supports are run by both on the same molecules and compared (all outputs
    of the head, ``--raw-outputs``, and the fingerprints at FFN block 0, 1
    and -1); the others must be refused with an "unsupported model" error.

``variants``
    Small randomly initialised models (fixed seed) for what the bundled ones
    do not cover: activations, aggregations, batch norm, bias, undirected
    and atom-based message passing, depths, widths, every predictor head, the
    V1, ORGANIC and RIGR featurizers, feature scaling, ensembles.

``fixtures``
    Writes tiny variants (hidden size 8) and chemprop's outputs for a few
    molecules into ``tests/fixtures`` for ``zig build test``.

Molecules listed in a featurizer comparison report (``--exclude``, the TSV of
``compare_featurizers.py``) are left out: their graphs differ for known
reasons, so their predictions do too. On organic molecules no graph
differs, so the runs in the README exclude nothing.

Usage::

    zig build -Doptimize=ReleaseFast
    uv run scripts/compare_models.py bundled ../zchem/work/chembl_20k.smi --limit 2000
    uv run scripts/compare_models.py variants ../zchem/work/chembl_20k.smi --limit 1000
    uv run scripts/compare_models.py fixtures
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from chemprop import nn
from chemprop.data import BatchMolGraph
from chemprop.featurizers.atom import get_multi_hot_atom_featurizer
from chemprop.featurizers.bond import MultiHotBondFeaturizer, RIGRBondFeaturizer
from chemprop.featurizers.molgraph import SimpleMoleculeMolGraphFeaturizer
from chemprop.models import MPNN
from chemprop.models.utils import load_model, save_model
from chemprop.nn.transforms import GraphTransform, ScaleTransform, UnscaleTransform
from chemprop.utils import make_mol
from rdkit import rdBase

rdBase.DisableLog("rdApp.*")

CHEMPROP_DATA = Path.home() / "ghq/github.com/chemprop/chemprop/tests/data"

IN_SCOPE = [
    "example_model_v2_regression_mol.pt",
    "example_model_v2_regression_mol.ckpt",
    "example_model_v2_regression_mol_multitask.pt",
    "example_model_v2_regression_mol_with_metrics.ckpt",
    "example_model_v2_regression_mve_mol.pt",
    "example_model_v2_regression_evidential_mol.pt",
    "example_model_v2_regression_quantile_mol.pt",
    "example_model_v2_classification_mol.pt",
    "example_model_v2_classification_mol_with_metrics.ckpt",
    "example_model_v2_classification_dirichlet_mol.pt",
    "example_model_v2_classification_mol_multiclass.pt",
    "example_model_v2_multiclass_dirichlet_mol.pt",
    "example_model_v2_trained_on_cuda.pt",
]


def read_smiles(path: Path, limit: int | None, exclude: set[str]) -> list[str]:
    out = []
    with open(path) as f:
        for line in f:
            fields = line.split()
            if not fields or fields[0] in exclude:
                continue
            out.append(fields[0])
            if limit is not None and len(out) >= limit:
                break
    return out


def read_exclude(paths: list[Path]) -> set[str]:
    out: set[str] = set()
    for p in paths:
        with open(p) as f:
            for line in f:
                fields = line.rstrip("\n").split("\t")
                if len(fields) > 1:
                    out.add(fields[1])
    return out


def featurizer_for(mode: str) -> SimpleMoleculeMolGraphFeaturizer:
    bond = RIGRBondFeaturizer() if mode == "rigr" else MultiHotBondFeaturizer()
    return SimpleMoleculeMolGraphFeaturizer(
        atom_featurizer=get_multi_hot_atom_featurizer(mode), bond_featurizer=bond
    )


def mode_of(model: MPNN) -> str:
    """The atom featurizer: W_o's input is the atom features and the hidden state."""
    w_o = model.message_passing.W_o
    assert isinstance(w_o, torch.nn.Linear)
    d_v = w_o.in_features - w_o.out_features
    return {72: "v2", 133: "v1", 44: "organic", 52: "rigr"}[d_v]


def chemprop_outputs(model: MPNN, smiles: list[str], fp_indices: list[int], batch: int = 64):
    """The head's outputs (n x everything) and the encodings per index."""
    model.eval()
    feat = featurizer_for(mode_of(model))
    preds, fps = [], {i: [] for i in fp_indices}
    with torch.no_grad():
        for k in range(0, len(smiles), batch):
            bmg = BatchMolGraph([feat(make_mol(s)) for s in smiles[k : k + batch]])
            preds.append(model(bmg).reshape(len(bmg), -1).numpy())
            for i in fp_indices:
                fps[i].append(model.encoding(bmg, i=i).numpy())
    return np.concatenate(preds), {i: np.concatenate(v) for i, v in fps.items()}


def write_input(path: Path, smiles: list[str]) -> None:
    path.write_text("smiles\n" + "".join(s + "\n" for s in smiles))


def read_numbers(path: Path, skip: int) -> np.ndarray:
    with open(path) as f:
        rows = list(csv.reader(f))[1:]
    return np.array([[float(x) for x in r[skip:]] for r in rows], dtype=np.float64)


def zchemprop(binary: str, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([binary, *args], capture_output=True, text=True)


@dataclass
class Diff:
    max_abs: float = 0.0
    max_rel: float = 0.0
    n: int = 0
    over: int = 0

    def add(self, ref: np.ndarray, got: np.ndarray, rtol: float = 1e-4, atol: float = 1e-5) -> None:
        if ref.shape != got.shape:
            raise SystemExit(f"shape mismatch: chemprop {ref.shape}, zchemprop {got.shape}")
        d = np.abs(ref - got)
        self.max_abs = max(self.max_abs, float(d.max(initial=0)))
        rel = d / np.maximum(np.abs(ref), 1e-6)
        self.max_rel = max(self.max_rel, float(rel.max(initial=0)))
        self.n += ref.size
        self.over += int((d > atol + rtol * np.abs(ref)).sum())

    def __str__(self) -> str:
        return (
            f"max_abs {self.max_abs:.3g}  max_rel {self.max_rel:.3g}  "
            f"values {self.n}  over_tol {self.over}"
        )


def compare_model(
    binary: str, model_path: Path, smiles: list[str], work: Path, fp_indices: list[int]
) -> tuple[Diff, dict[int, Diff]]:
    model = load_model(model_path)
    assert isinstance(model, MPNN)
    ref_pred, ref_fps = chemprop_outputs(model, smiles, fp_indices)
    inp = work / "input.csv"
    write_input(inp, smiles)
    out = work / "preds.csv"
    r = zchemprop(
        binary,
        "predict",
        "-i",
        str(inp),
        "-o",
        str(out),
        "--model-paths",
        str(model_path),
        "--raw-outputs",
    )
    if r.returncode != 0:
        raise SystemExit(f"zchemprop failed on {model_path}: {r.stderr}")
    pred = Diff()
    pred.add(ref_pred.astype(np.float64), read_numbers(out, 1))
    fps = {}
    for i in fp_indices:
        fo = work / "fps.csv"
        r = zchemprop(
            binary,
            "fingerprint",
            "-i",
            str(inp),
            "-o",
            str(fo),
            "--model-paths",
            str(model_path),
            "--ffn-block-index",
            str(i),
        )
        if r.returncode != 0:
            raise SystemExit(f"zchemprop fingerprint failed on {model_path}: {r.stderr}")
        d = Diff()
        d.add(ref_fps[i].astype(np.float64), read_numbers(work / "fps_0.csv", 0))
        fps[i] = d
    return pred, fps


def cmd_bundled(args: argparse.Namespace) -> int:
    smiles = read_smiles(args.smiles, args.limit, read_exclude(args.exclude))
    work = Path("work/compare/bundled")
    work.mkdir(parents=True, exist_ok=True)
    bad = 0
    print(f"{len(smiles)} molecules from {args.smiles}")
    files = sorted(CHEMPROP_DATA.glob("*.pt")) + sorted(CHEMPROP_DATA.glob("*.ckpt"))
    files += sorted((CHEMPROP_DATA / "mol_atom_bond").rglob("*.pt"))
    for f in files:
        name = str(f.relative_to(CHEMPROP_DATA))
        if name in IN_SCOPE:
            pred, fps = compare_model(args.zchemprop, f, smiles, work, [0, 1, -1])
            ok = pred.over == 0 and all(d.over == 0 for d in fps.values())
            bad += not ok
            print(f"{'ok ' if ok else 'BAD'} {name}")
            print(f"      predict   {pred}")
            for i, d in fps.items():
                print(f"      fp[{i:>2}]    {d}")
        else:
            inp = work / "input.csv"
            write_input(inp, smiles[:5])
            r = zchemprop(
                args.zchemprop,
                "predict",
                "-i",
                str(inp),
                "-o",
                str(work / "x.csv"),
                "--model-paths",
                str(f),
            )
            refused = r.returncode != 0 and "unsupported model" in r.stderr
            bad += not refused
            msg = r.stderr.strip().split(": ", 1)[-1]
            print(
                f"{'ok ' if refused else 'BAD'} {name}: refused: {msg}"
                if refused
                else f"BAD {name}: not refused ({r.returncode}) {r.stderr}"
            )
    print("all checks passed" if bad == 0 else f"{bad} failures")
    return 1 if bad else 0


# --- random models ------------------------------------------------------------


def scale(n: int, rng: torch.Generator) -> tuple[np.ndarray, np.ndarray]:
    mean = torch.randn(n, generator=rng).numpy()
    sc = (torch.rand(n, generator=rng) * 2 + 0.5).numpy()
    return mean, sc


@dataclass
class Variant:
    name: str
    build: Callable[[int, torch.Generator], MPNN]
    mode: str = "v2"


def dims(mode: str) -> tuple[int, int]:
    f = featurizer_for(mode)
    return f.atom_fdim, f.bond_fdim


def make(
    d_h: int,
    rng: torch.Generator,
    *,
    mode: str = "v2",
    mp: str = "bond",
    activation: str | torch.nn.Module = "relu",
    depth: int = 3,
    bias: bool = False,
    undirected: bool = False,
    agg: str = "mean",
    norm: float = 100.0,
    batch_norm: bool = False,
    head: str = "regression",
    n_tasks: int = 1,
    n_classes: int = 3,
    hidden: int | list[int] | None = None,
    n_layers: int = 1,
    ffn_activation: str | torch.nn.Module = "relu",
    unscale: bool = True,
    graph_scale: bool = False,
    spectral_activation: str = "softplus",
) -> MPNN:
    d_v, d_e = dims(mode)
    gt = None
    if graph_scale:
        vm, vs = scale(d_v, rng)
        em, es = scale(d_e, rng)
        gt = GraphTransform(ScaleTransform(vm, vs), ScaleTransform(em, es))
    mp_cls = nn.BondMessagePassing if mp == "bond" else nn.AtomMessagePassing
    message = mp_cls(
        d_v=d_v,
        d_e=d_e,
        d_h=d_h,
        bias=bias,
        depth=depth,
        activation=activation,
        undirected=undirected,
        graph_transform=gt,
    )
    aggregation: nn.Aggregation
    if agg == "mean":
        aggregation = nn.MeanAggregation()
    elif agg == "sum":
        aggregation = nn.SumAggregation()
    elif agg == "norm":
        aggregation = nn.NormAggregation(norm=norm)
    else:
        aggregation = nn.AttentiveAggregation(output_size=d_h)
    hidden_dim = hidden if hidden is not None else d_h
    kw: dict[str, Any] = dict(
        input_dim=d_h, hidden_dim=hidden_dim, n_layers=n_layers, activation=ffn_activation
    )
    ot = None
    if unscale and head in ("regression", "mve", "evidential", "quantile"):
        m, s = scale(n_tasks, rng)
        ot = UnscaleTransform(m, s)
    predictor: nn.Predictor
    match head:
        case "regression":
            predictor = nn.RegressionFFN(n_tasks=n_tasks, output_transform=ot, **kw)
        case "mve":
            predictor = nn.MveFFN(n_tasks=n_tasks, output_transform=ot, **kw)
        case "evidential":
            predictor = nn.EvidentialFFN(n_tasks=n_tasks, output_transform=ot, **kw)
        case "quantile":
            predictor = nn.QuantileFFN(n_tasks=n_tasks, output_transform=ot, **kw)
        case "classification":
            predictor = nn.BinaryClassificationFFN(n_tasks=n_tasks, **kw)
        case "dirichlet":
            predictor = nn.BinaryDirichletFFN(n_tasks=n_tasks, **kw)
        case "multiclass":
            predictor = nn.MulticlassClassificationFFN(n_classes=n_classes, n_tasks=n_tasks, **kw)
        case "multiclass_dirichlet":
            predictor = nn.MulticlassDirichletFFN(n_classes=n_classes, n_tasks=n_tasks, **kw)
        case "spectral":
            predictor = nn.SpectralFFN(
                n_tasks=n_tasks, spectral_activation=spectral_activation, **kw
            )
        case _:
            raise ValueError(head)
    model = MPNN(message, aggregation, predictor, batch_norm=batch_norm)
    # Random parameters and batch-norm statistics from the seeded generator.
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=rng) / max(p.shape[-1], 1) ** 0.5)
        if batch_norm:
            bn = model.bn
            assert isinstance(bn, torch.nn.BatchNorm1d)
            assert bn.running_mean is not None and bn.running_var is not None
            bn.running_mean.copy_(torch.randn(bn.num_features, generator=rng) * 0.1)
            bn.running_var.copy_(torch.rand(bn.num_features, generator=rng) + 0.5)
    model.eval()
    return model


def variants() -> list[Variant]:
    return [
        Variant("regression_mean", lambda d, g: make(d, g, n_tasks=3)),
        Variant(
            "mve_sum_bn_bias_depth5_leakyrelu",
            lambda d, g: make(
                d,
                g,
                head="mve",
                agg="sum",
                batch_norm=True,
                bias=True,
                depth=5,
                activation="leakyrelu",
                ffn_activation="leakyrelu",
                n_tasks=2,
            ),
        ),
        Variant(
            "evidential_norm50_prelu_hidden_list",
            lambda d, g: make(
                d,
                g,
                head="evidential",
                agg="norm",
                norm=50.0,
                activation="prelu",
                ffn_activation="prelu",
                hidden=[d * 2, d],
                n_layers=2,
            ),
        ),
        Variant(
            "quantile_tanh_undirected_depth2",
            lambda d, g: make(
                d,
                g,
                head="quantile",
                activation="tanh",
                ffn_activation="tanh",
                undirected=True,
                depth=2,
                n_tasks=2,
            ),
        ),
        Variant(
            "classification_attentive_elu",
            lambda d, g: make(
                d,
                g,
                head="classification",
                agg="attentive",
                activation="elu",
                ffn_activation="elu",
                n_tasks=2,
            ),
        ),
        Variant("atom_mp_bn_regression", lambda d, g: make(d, g, mp="atom", batch_norm=True)),
        Variant(
            "atom_mp_undirected_dirichlet_selu",
            lambda d, g: make(
                d,
                g,
                mp="atom",
                undirected=True,
                head="dirichlet",
                activation="selu",
                ffn_activation="selu",
                n_tasks=2,
            ),
        ),
        Variant(
            "multiclass_no_hidden_layer",
            lambda d, g: make(d, g, head="multiclass", n_tasks=2, n_classes=4, n_layers=0),
        ),
        Variant(
            "multiclass_dirichlet_depth4_three_layers",
            lambda d, g: make(d, g, head="multiclass_dirichlet", depth=4, n_layers=3),
        ),
        Variant("spectral_softplus", lambda d, g: make(d, g, head="spectral", n_tasks=5)),
        Variant(
            "spectral_exp_depth1",
            lambda d, g: make(d, g, head="spectral", n_tasks=4, spectral_activation="exp", depth=1),
        ),
        Variant(
            "modules_as_activations",
            lambda d, g: make(
                d,
                g,
                activation=torch.nn.LeakyReLU(0.2),
                ffn_activation=torch.nn.ELU(0.7),
                n_layers=2,
            ),
        ),
        Variant("graph_scale_no_unscale", lambda d, g: make(d, g, graph_scale=True, unscale=False)),
        Variant("featurizer_v1", lambda d, g: make(d, g, mode="v1", batch_norm=True), "v1"),
        Variant(
            "featurizer_organic", lambda d, g: make(d, g, mode="organic", agg="sum"), "organic"
        ),
        Variant("featurizer_rigr", lambda d, g: make(d, g, mode="rigr", agg="norm"), "rigr"),
    ]


def cmd_variants(args: argparse.Namespace) -> int:
    smiles = read_smiles(args.smiles, args.limit, read_exclude(args.exclude))
    work = Path("work/compare/variants")
    work.mkdir(parents=True, exist_ok=True)
    print(f"{len(smiles)} molecules from {args.smiles}, d_h {args.d_h}, seed {args.seed}")
    bad = 0
    paths = []
    for k, v in enumerate(variants()):
        rng = torch.Generator().manual_seed(args.seed + k)
        model = v.build(args.d_h, rng)
        path = work / f"{v.name}.pt"
        save_model(path, model)
        paths.append(path)
        fp_idx = [0, 1, -1]
        pred, fps = compare_model(args.zchemprop, path, smiles, work, fp_idx)
        ok = pred.over == 0 and all(d.over == 0 for d in fps.values())
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {v.name}")
        print(f"      predict   {pred}")
        for i, d in fps.items():
            print(f"      fp[{i:>2}]    {d}")
    # An ensemble: mean of three regression models.
    ens = []
    for k in range(3):
        rng = torch.Generator().manual_seed(args.seed + 100 + k)
        model = make(args.d_h, rng, n_tasks=2, agg=["mean", "sum", "norm"][k])
        p = work / f"ensemble_{k}.pt"
        save_model(p, model)
        ens.append((p, model))
    refs = [chemprop_outputs(m, smiles, [])[0] for _, m in ens]
    ref = torch.stack([torch.from_numpy(r) for r in refs]).mean(0).numpy()
    inp = work / "input.csv"
    write_input(inp, smiles)
    out = work / "ensemble.csv"
    r = zchemprop(
        args.zchemprop,
        "predict",
        "-i",
        str(inp),
        "-o",
        str(out),
        "--model-paths",
        *(str(p) for p, _ in ens),
    )
    if r.returncode != 0:
        raise SystemExit(r.stderr)
    d = Diff()
    d.add(ref.astype(np.float64), read_numbers(out, 1))
    ind = Diff()
    ind.add(
        np.concatenate(refs, 1).astype(np.float64),
        read_numbers(work / "ensemble_individual.csv", 1),
    )
    ok = d.over == 0 and ind.over == 0
    bad += not ok
    print(f"{'ok ' if ok else 'BAD'} ensemble of 3\n      mean      {d}\n      individual {ind}")
    print("all checks passed" if bad == 0 else f"{bad} failures")
    return 1 if bad else 0


FIXTURE_SMILES = [
    "CCO",
    "c1ccccc1O",
    "C1CC2CCC2C1",
    "C=1CCCCC=1",
    "CC(=O)N[C@@H](C)C(=O)O",
    "C/C=C/C(Cl)=C\\Br",
    "[NH4+].[Cl-]",
    "O=C([O-])c1ccc[n+](C)c1",
    "C#N",
    "[Na+]",
    "OB(O)c1ccc(F)cc1",
    "CS(=O)(=O)N1CCC[C@H]1c1nc2ccccc2[nH]1",
    "N[C@@H](CCCNC(=N)N)C(=O)O",
    "[2H]C([2H])([2H])O",
    "C1=CC=CC=C1C1=CC=CC=C1",
]


def cmd_fixtures(args: argparse.Namespace) -> int:
    out_dir = Path("tests/fixtures")
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.pt"):
        old.unlink()
    lines = []
    names = []
    for k, v in enumerate(variants()):
        rng = torch.Generator().manual_seed(1000 + k)
        model = v.build(8, rng)
        path = out_dir / f"{v.name}.pt"
        save_model(path, model)
        names.append(v.name)
        model = load_model(path)
        assert isinstance(model, MPNN)
        pred, fps = chemprop_outputs(model, FIXTURE_SMILES, [0, -1])
        for i, s in enumerate(FIXTURE_SMILES):
            lines.append(f"{v.name}\tpredict\t{s}\t" + ",".join(f"{x:.9g}" for x in pred[i]))
            for idx, fp in fps.items():
                lines.append(f"{v.name}\tfp{idx}\t{s}\t" + ",".join(f"{x:.9g}" for x in fp[i]))
    # Models that must be refused.
    d_v, d_e = dims("v2")
    rng = torch.Generator().manual_seed(7)
    mp = nn.BondMessagePassing(d_v=d_v, d_e=d_e, d_h=8, d_vd=2)
    model = MPNN(mp, nn.MeanAggregation(), nn.RegressionFFN(input_dim=10, hidden_dim=8))
    save_model(out_dir / "refused_vertex_descriptors.pt", model)
    blocks = [nn.BondMessagePassing(d_v=d_v, d_e=d_e, d_h=8) for _ in range(2)]
    mc = nn.MulticomponentMessagePassing(blocks, n_components=2)
    from chemprop.models import MulticomponentMPNN

    model2 = MulticomponentMPNN(
        mc, nn.MeanAggregation(), nn.RegressionFFN(input_dim=16, hidden_dim=8)
    )
    save_model(out_dir / "refused_multicomponent.pt", model2)
    del rng
    (out_dir / "expected.tsv").write_text("".join(line + "\n" for line in lines))
    models = names + ["refused_vertex_descriptors", "refused_multicomponent"]
    zig = [
        "//! Generated by scripts/compare_models.py fixtures; do not edit.",
        "",
        "pub const models = .{",
    ]
    zig += [f'    .{{ "{n}", @embedFile("{n}.pt") }},' for n in models]
    zig += ["};", "", 'pub const expected = @embedFile("expected.tsv");', ""]
    (out_dir / "data.zig").write_text("\n".join(zig))
    size = sum(p.stat().st_size for p in out_dir.iterdir())
    print(f"wrote {len(models)} models and {len(lines)} expected rows to {out_dir} ({size} bytes)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("bundled", "variants"):
        p = sub.add_parser(name)
        p.add_argument("smiles", type=Path)
        p.add_argument("--limit", type=int, default=1000)
        p.add_argument("--exclude", type=Path, nargs="*", default=[])
        p.add_argument("--zchemprop", default="zig-out/bin/zchemprop")
        if name == "variants":
            p.add_argument("--d-h", type=int, default=64)
            p.add_argument("--seed", type=int, default=0)
    sub.add_parser("fixtures")
    args = ap.parse_args()
    torch.set_num_threads(max(torch.get_num_threads(), 1))
    match args.command:
        case "bundled":
            return cmd_bundled(args)
        case "variants":
            return cmd_variants(args)
        case _:
            return cmd_fixtures(args)


if __name__ == "__main__":
    sys.exit(main())
