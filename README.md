# zchemprop

[chemprop](https://github.com/chemprop/chemprop) v2 in pure Zig. This first
stage is inference: zchemprop reads chemprop's own `.pt` and `.ckpt` model
files and gives the predictions and learned fingerprints chemprop gives, with
no Python, PyTorch or RDKit at run time. Molecules are read by
[zchem](../zchem), whose RDKit-compatible atom and bond values reproduce
chemprop's featurization exactly on ordinary organic molecules.

Training (hand-written backward passes and Adam) is planned for a later
stage.

## Build

Zig 0.17.1 and a zchem checkout next to this one (`../zchem`, branch
`feature/rdkit-atom-values` or later, which has `zchem.rdkit_props`):

```bash
zig build -Doptimize=ReleaseFast        # zig-out/bin/zchemprop
zig build test --summary all            # self-contained unit and fixture tests
```

## Usage

```bash
# Predictions: the input CSV with the prediction columns appended.
zchemprop predict -i molecules.csv -o preds.csv --model-paths model.pt

# An ensemble: the mean of the models' outputs, and every model's own
# outputs in preds_individual.csv.
zchemprop predict -i molecules.csv -o preds.csv --model-paths m0.pt m1.pt m2.pt

# Every output of the head (variance, evidential parameters, interval,
# Dirichlet uncertainty, class probabilities) as numbers.
zchemprop predict -i molecules.csv -o preds.csv --model-paths model.pt --raw-outputs

# Learned representations (chemprop fingerprint): fps_0.csv, one per model.
zchemprop fingerprint -i molecules.csv -o fps.csv --model-paths model.pt --ffn-block-index 0
```

Options follow chemprop's CLI: `-s/--smiles-columns`, `--no-header-row`,
`--multi-hot-atom-featurizer-mode` (by default the featurizer whose width
matches the model), `--keep-h`, `--ignore-stereo`, `-b/--batch-size`, `-o`
(default `INPUT_preds.csv`, `INPUT_fps.csv`). zchemprop adds `-t/--threads`
(default: all CPUs), `--raw-outputs`, `--skip-invalid` (leave the outputs of
an unreadable SMILES empty instead of failing, as chemprop does) and
`--timing`. chemprop options that would change the result and that zchemprop
does not implement (`--add-h`, `--reorder-atoms`, extra descriptors and
features, reactions, uncertainty and calibration methods, ...) are refused;
`--accelerator`, `--devices` and `--num-workers` are accepted and ignored.
`zchemprop featurize -i FILE.smi` writes chemprop's molecule graphs as text
(for the differential tests).

The output columns are chemprop's: the model's `output_columns`, or `pred_0`,
`pred_1`, ...; for MVE, evidential and quantile models the mean only (as
chemprop's `--uncertainty-method none`); for multiclass models the predicted
class and the probabilities as one `"%.6e"`-joined field. For binary
Dirichlet models zchemprop writes the probability (chemprop's CLI fails on
that output); `--raw-outputs` adds the uncertainty.

## What is supported

Single-molecule chemprop v2 `MPNN` models, as saved by `chemprop train`
(`.pt`) or Lightning (`.ckpt`), evaluated in f32:

- message passing: `BondMessagePassing` (the default D-MPNN) and
  `AtomMessagePassing`, any depth and width, with or without bias, directed
  or undirected;
- activations: ReLU, LeakyReLU, PReLU, tanh, ELU, SELU, given by name or as
  torch modules;
- aggregation: mean, sum, norm, attentive;
- batch normalization (running statistics);
- the FFN with any number of layers and widths, and the predictor heads
  regression, MVE, evidential, quantile, binary classification, binary
  Dirichlet, multiclass, multiclass Dirichlet and spectral, multitask;
- target unscaling and vertex/edge feature scaling;
- the V2 (default), V1, ORGANIC and RIGR atom featurizers and their bond
  featurizers.

Refused with an error that names the feature: chemprop v1 checkpoints,
multicomponent models, reaction (CGR) models, mol-atom-bond models, extra
atom/bond features and descriptors, molecule descriptors, any class, head,
activation or state-dict entry zchemprop does not know. A model it cannot
evaluate exactly never gives a prediction.

Model files are untrusted input. The loader reads the zip archive (stored
entries; every offset, size and CRC checked) and the pickle with a
restricted reader that never imports or executes anything: globals are data,
and only a fixed table of torch rebuild functions is interpreted. Tensor views
must lie inside their storage and match the shapes the hyperparameters imply.

## Agreement with chemprop

Measured with chemprop at commit b904ada, RDKit 2026.09.2, torch 2.15.0
(`scripts/`, see "Verification"):

- Featurization (V, E, edge_index, rev_edge_index, compared exactly) on
  20,000 ChEMBL molecules and the 48,974 organic molecules of the CCD, for
  all four atom featurizers: identical, `--keep-h` and `--ignore-stereo`
  too. zchem keeps its own set of tetrahedral marks (it drops redundant
  marks on the bridgeheads of achiral cages and on some spiro centres and
  keeps a few RDKit drops, see zchem's `docs/rdkit-differences.md`), so the
  featurizer asks it for the marks and hybridization RDKit's `MolFromSmiles`
  leaves (`ParseOptions.rdkit_chiral_tags`, `rdkit_hybridizations`).
- Metal complexes (the rest of the CCD): zchem places dative bonds
  differently from RDKit in a few (12 with other bond types, 9 with other
  ring flags, 10 with another bond direction, 1 with other double-bond
  stereo), and reads 50 complexes RDKit rejects (chemprop cannot featurize
  those at all).
- Predictions and fingerprints: every in-scope bundled model of chemprop's
  `tests/data` (13 files, on 2,000 ChEMBL and 2,000 CCD molecules) and 16
  randomly initialised variants plus an ensemble (1,000 molecules) agree
  within float32 rounding (summation order of the matrix products): the
  largest relative difference of a prediction is about 1e-6 (absolute 9e-5
  on outputs in the hundreds, 4e-6 otherwise), fingerprints differ by at
  most 4e-6 (2e-5 for the ORGANIC variant), and no value is outside
  `1e-5 + 1e-4 |x|`. The 22 out-of-scope bundled files (two v1 checkpoints,
  six multicomponent or reaction models, 14 mol-atom-bond models) are
  refused. The CSV files of `predict` have chemprop's columns and formats;
  values differ from `chemprop predict`'s only in the last digit, now and
  then.

chemprop's own quirks are reproduced: a bond type outside single, double,
triple and aromatic sets no type bit; ring-closure bonds begin at the closing
atom; `SpectralFFN` applies its activation twice.

## Speed

20,000 ChEMBL molecules, the bundled 300-wide model
(`example_model_v2_regression_mol.pt`), Apple M4 (10 cores), best of three:

| | threads | featurization | network | total |
|---|---|---|---|---|
| zchemprop (ReleaseFast) | 1 | 0.51 s | 8.90 s | 9.4 s |
| zchemprop | 4 | 0.16 s | 2.38 s | 2.6 s |
| zchemprop | 10 | 0.11 s | 1.78 s | 1.9 s |
| chemprop, Python API | 1 / 4 / 10 (torch) | 4.48 s (1 process) | 6.05 / 3.08 / 3.24 s | |
| `chemprop predict` | default (4) | | | 16.7 s |

zchemprop's network is a plain SIMD matrix product: slower than torch with
Apple's Accelerate on one thread, faster with all cores. Featurization is
about nine times faster than RDKit plus chemprop's Python featurizer.

## Verification

The test oracle is chemprop installed from a local checkout through uv
(`pyproject.toml`; never a runtime dependency):

```bash
zig build -Doptimize=ReleaseFast
uv sync
uv run scripts/compare_featurizers.py ../zchem/work/chembl_20k.smi
uv run scripts/compare_featurizers.py --organic ../zchem/work/ccd_openeye.smi
uv run scripts/compare_models.py bundled ../zchem/work/chembl_20k.smi --limit 2000
uv run scripts/compare_models.py variants ../zchem/work/chembl_20k.smi --limit 1000
uv run scripts/bench.py ../zchem/work/chembl_20k.smi
uv run scripts/compare_models.py fixtures   # regenerates tests/fixtures
```

## Credits

zchemprop reimplements [chemprop](https://github.com/chemprop/chemprop)
(MIT license, © the Chemprop developers): its featurizers, models and model
file format. If you use it, cite chemprop:

- Heid, E.; Greenman, K. P.; Chung, Y.; Li, S.-C.; Graff, D. E.; Vermeire,
  F. H.; Wu, H.; Green, W. H.; McGill, C. J. "Chemprop: A Machine Learning
  Package for Chemical Property Prediction." *J. Chem. Inf. Model.* 2024,
  64 (1), 9–17.
- Yang, K. et al. "Analyzing Learned Molecular Representations for Property
  Prediction." *J. Chem. Inf. Model.* 2019, 59 (8), 3370–3388.

RIGR features: Zalte, A. S. et al. *J. Chem. Inf. Model.* 2025, 65 (20),
10832–10843. RDKit is the reference for every atom and bond value.
