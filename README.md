# zchemprop

[chemprop](https://github.com/chemprop/chemprop) v2 in pure Zig: training
and inference of single-molecule models with no Python, PyTorch or RDKit at
run time. zchemprop reads chemprop's own `.pt` and `.ckpt` model files and
gives the predictions and learned fingerprints chemprop gives; `zchemprop
train` trains models as `chemprop train` does (the same splits, initial
weights, batch order and learning-rate schedule; losses, weights and test
predictions that differ only by float32 rounding, which a long run amplifies
exactly as it amplifies chemprop's own) and writes `best.pt` files that
Python chemprop loads. Molecules are read by [zchem](../zchem), whose
RDKit-compatible atom and bond values reproduce chemprop's featurization
exactly on ordinary organic molecules.

## Build

Zig 0.17.1 and a zchem checkout next to this one (`../zchem`, on a `main`
that has `zchem.rdkit_props`, added by N283T/zchem#166):

```bash
zig build -Doptimize=ReleaseFast        # zig-out/bin/zchemprop
zig build test --summary all            # self-contained unit and fixture tests
```

## Usage

```bash
# Training (chemprop's options): OUT/model_0/best.pt, test_predictions.csv,
# metrics.csv, and OUT/splits.json, OUT/config.toml.
zchemprop train -i data.csv -o OUT --pytorch-seed 0
zchemprop train -i tox21.csv -o OUT --task-type classification --metrics roc prc \
    --epochs 30 --ensemble-size 5 --split scaffold_balanced --batch-norm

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

# Any of these on the Apple GPU (see "GPU"): float32 results that differ
# from the CPU's in rounding only.
zchemprop train -i data.csv -o OUT --pytorch-seed 0 --accelerator mps
```

Options follow chemprop's CLI: `-s/--smiles-columns`, `--no-header-row`,
`--multi-hot-atom-featurizer-mode` (by default the featurizer whose width
matches the model), `--keep-h`, `--ignore-stereo`, `-b/--batch-size`, `-o`
(default `INPUT_preds.csv`, `INPUT_fps.csv`). zchemprop adds `-t/--threads`
(default: all CPUs), `--raw-outputs`, `--skip-invalid` (leave the outputs of
an unreadable SMILES empty instead of failing, as chemprop does), `--timing`
and `--profile` (time per phase). chemprop options that would change the
result and that zchemprop does not implement (`--add-h`, `--reorder-atoms`,
extra descriptors and features, reactions, uncertainty and calibration
methods, ...) are refused. `--accelerator` selects the device: `cpu` and
`auto` (the default) the CPU, `mps`, `gpu` and `metal` the Apple GPU (see
"GPU"); any other value is refused. `--devices` takes `auto`, `1` or `-1`
(zchemprop uses one device; other values are refused), `--num-workers` is
accepted and changes nothing.
`zchemprop featurize -i FILE.smi` writes chemprop's molecule graphs as text
(for the differential tests).

The output columns are chemprop's: the model's `output_columns`, or `pred_0`,
`pred_1`, ...; for MVE, evidential and quantile models the mean only (as
chemprop's `--uncertainty-method none`); for multiclass models the predicted
class and the probabilities as one `"%.6e"`-joined field. For binary
Dirichlet models zchemprop writes the probability (chemprop's CLI fails on
that output); `--raw-outputs` adds the uncertainty.

## What is supported

Prediction (training: see "Training" below) of single-molecule chemprop v2
`MPNN` models, as saved by `chemprop train`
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

## Training

`zchemprop train` covers chemprop's single-molecule regression,
classification and multiclass models with their default losses (mse, bce,
ce), with chemprop's option names: `-i/--data-path` (one CSV), `-o`,
`-s/--smiles-columns`, `--target-columns`, `--ignore-columns`,
`--no-header-row`, `-w/--weight-column`, `--task-weights`, `--task-type`,
`-l/--loss-function` (the default only), `--splits-column`, `--splits-file`,
`--split/--split-type random|scaffold_balanced`, `--split-sizes`,
`--data-seed`, `--pytorch-seed`, `--epochs`, `--warmup-epochs`, `--init-lr`,
`--max-lr`, `--final-lr`, `-b/--batch-size`, `--patience`, `--min-delta`,
`--grad-clip`, `--ensemble-size`, `--num-replicates`, `--dropout`,
`--batch-norm`, `--message-hidden-dim`, `--depth`, `--message-bias`,
`--undirected`, `--ffn-hidden-dim`, `--ffn-num-layers`, `--aggregation`
(mean, sum, norm), `--aggregation-norm`, `--activation` (RELU, LEAKYRELU,
ELU, TANH, PRELU), `--multiclass-num-classes`, `--metrics` (mse, mae, rmse,
r2; roc, prc, accuracy, f1, binary-mcc; multiclass-mcc), `--tracking-metric`,
`--show-individual-scores`, `--save-smiles-splits`, the featurizer options
of `predict`. Every other
chemprop option is refused with a message that names it (`-n/--num-workers`,
`--no-cache` and `--remove-checkpoints` are accepted: they change nothing
here; `--accelerator` and `--devices` are those of `predict`, so `train
--accelerator mps` trains on the GPU). chemprop's `-t` is `--task-type`;
zchemprop's `-t` is the thread count. For testing, `--trace` also writes
each model's initial weights (`init.pt`) and the batch orders, learning
rates and losses of every step (`trace.json`), and `--perturb-init SEED`
moves every initial weight by one ulp. Without `-o` the output goes to
`chemprop_training/STEM/TIME` with the time in UTC.

Outputs follow chemprop's layout: `OUT/config.toml` (the settings, with the
seed), `OUT/splits.json`, and per model `[replicate_R/]model_J/best.pt`,
`test_predictions.csv` (chemprop's columns and formats) and `metrics.csv` (one
row per epoch: train loss, val_loss, val metrics, learning rate). There are
no Lightning checkpoints or logs. Test metrics are printed (`test/<metric>`,
chemprop's per-task mean).

What zchemprop reproduces (details with chemprop's file and line numbers in
`docs/chemprop-training.md`):

- the splits: astartes' random split (numpy's Mersenne Twister, the rotated
  permutation, the normalization of sizes that do not sum to one, two-way
  splits) and its scaffold-balanced allocation; replicate `r` uses
  `data_seed + r`;
- the initial weights of `torch.manual_seed(pytorch_seed + j)` bit for bit
  (torch's `uniform_` on the Mersenne Twister, `nn.Linear`'s bounds, layer
  order);
- the batch order: numpy's `default_rng(data_seed)` (PCG64) shuffling the
  training set every epoch, one sampler shared by the ensemble members of a
  replicate, as chemprop does;
- target scaling (scikit-learn's StandardScaler on the training rows), losses
  with row and task weights, Adam, gradient-norm clipping, the Noam-like
  schedule per step (`final_lr` is never reached), batch norm (biased batch
  variance, unbiased running variance, the last incomplete training batch
  dropped), validation in scaled units, checkpoint and early-stopping rules
  (ties keep the earlier epoch; a non-finite monitored value stops), test
  metrics per task then averaged, and the written model (`best.pt`), which
  Python chemprop loads with `strict=True`.

The same command and seed write the same bytes whatever the thread count:
work is split into fixed pieces (matrix tiles, row and element chunks), each
computed the same way by whichever thread runs it. The matrix products give
the same bits with the SIMD kernel and the SME kernel (Apple M4), so a run is
also the same with and without SME; x86 machines without FMA instructions
round products differently (last bits). Without
`--pytorch-seed` chemprop is not reproducible; zchemprop draws a seed, prints
it and records it in `config.toml`.

### Deliberate differences

- `--tracking-metric prc`: chemprop's PR-AUC metric has no
  `higher_is_better`, so chemprop keeps the epoch with the lowest PR AUC;
  zchemprop keeps the highest.
- Batch norm: chemprop also drops the last incomplete batch of the
  validation and test sets (so `val_loss` misses up to a batch of molecules,
  and a validation set smaller than a batch crashes it); zchemprop evaluates
  every validation molecule. The training set still drops its last
  incomplete batch, as in chemprop.
- Dropout: chemprop's masks come from torch's global generator, which the
  data loader also draws from, so they cannot be reproduced. zchemprop uses a
  counter-based generator (a hash of seed, step, site and element; the same
  masks for any thread count), checked by the gradient tests (with fixed
  masks) and by statistics (keep rate, independence), and by
  `scripts/compare_learning.py`. Runs with dropout agree with chemprop's in
  distribution, not step by step.
- A training batch without any present target: chemprop's loss is 0/0 and
  its NaN gradient poisons every weight; zchemprop takes the gradient as 0
  (the step still advances the schedule) and warns.
- Multiclass MCC: chemprop takes the sample count as the sum of predicted
  probabilities, so a task whose predictions all fall in one class gives 0,
  NaN or a quotient of rounding errors depending on rounding; zchemprop uses
  the exact count (0 there).
- Refused where chemprop trains on undefined values: a regression task with
  no value in the training set (chemprop scales it with NaN), a validation
  set without any target, classification targets other than 0 and 1 (chemprop
  trains on them but its metrics truncate them to integers), missing or
  negative row weights, infinite targets.
- `--split scaffold_balanced` takes Murcko scaffolds from zchem (canonical
  SMILES without stereo or isotopes, atom maps cleared, as
  `MurckoScaffoldSmiles(includeChirality=False)`). chemprop's own scaffold
  split raises in its environment with RDKit 2026.09.2 (`MurckoDecompose`);
  the partitions agree with astartes run on RDKit 2025.9.1.
- Not implemented (refused): several data files, `--epochs -1`, other losses,
  task types and activations, extra features and descriptors, transfer
  learning, `--class-balance`, `--save-data-splits` (chemprop rewrites the
  input through pandas, whose number formatting zchemprop does not copy).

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

Training (`scripts/compare_training.py`: 15 cases on chemprop's test data and
ChEMBL-derived sets: regression single and multi-task, row and task weights
with clipping, binary classification with missing labels, multiclass,
batch norm, every activation and aggregation, depth 1 to 4, extra FFN
layers, bias, undirected, ensembles with replicates, a splits column, a
two-way split, no validation set; plus 27 scaffold partitions):

- exact: splits.json, the initial weights (bit for bit), the batch order of
  every epoch, the learning rate of every step (to 2e-15), the best epoch,
  the scaffold-balanced partitions (against astartes on RDKit 2025.9.1 with
  real Murcko keys), and zchemprop's own files for 1 and 10 threads (byte for
  byte);
- within rounding: chemprop loads every `best.pt` zchemprop writes
  (`strict=True`) and predicts zchemprop's test predictions to 1e-6
  relative (3e-7 without batch norm); `zchemprop predict` gives chemprop's
  own test predictions from chemprop's `best.pt` to 2e-7;
- the training itself: on most cases the per-step loss differs from
  chemprop's by 1e-7 to 5e-6 relative over the whole run, epoch losses and
  metrics by about 1e-7, test predictions by 1e-7 to 1e-5. For scale,
  chemprop with only its matrix products rounded differently (float64, then
  float32) moves 10 to 10,000 times more on most of these cases (1e-3 on
  the default regression): a float32 run amplifies any rounding-level change
  (Adam normalizes small gradients; units cross the kink of ReLU). In three
  cases (multiclass, an architecture with `--message-bias --undirected`, the
  ensemble) the runs bifurcate: zchemprop moves away from chemprop by
  exactly as much as it moves from itself when started one ulp away (6e-4 in
  the step loss for the architecture case). Batch norm is the most
  sensitive: the step losses agree to 1e-7 for about 20 steps and then
  drift to 3e-2 (chemprop's float64-products run: 2e-1); test MSE agrees to
  2e-3.

Those figures are for the script's cases; do not expect them of every run.
In three further regression runs on other data (not part of the script;
600 ChEMBL molecules, up to 8, 12 and 30 epochs), the first epoch agreed
to within 1e-7 in `val_loss`, but later epochs were up to 6e-4, 3e-3 and
1e-2 apart, and in the last one, with `--patience` and `--min-delta`,
zchemprop stopped after 19 epochs and chemprop after 10. chemprop alone
does the same: in the two larger of those, moving one initial weight by
one ulp could change its `val_loss` by 7e-3 and 3e-2 and move the early
stop from 10 epochs to 13. Further classification and multiclass runs on
the same molecules stayed within 2e-5 in `val_loss`. Initial weights and
splits were identical in all five runs.

Learning quality (`scripts/compare_learning.py`: 5,000 ChEMBL molecules,
RDKit's Crippen logP as the target, 30 epochs, default settings): after the
warm-up this training is chaotic (the two programs, and each against itself
with rounding-level changes, part by 1e-4 around step 45 and by 4e-2 by step
70), so runs of the same seed end as independent draws and only
distributions can be compared. Test MAE over seven seeds: chemprop 0.236 ±
0.016, chemprop with float64 products 0.229 ± 0.012, zchemprop 0.230 ±
0.009. Over three seeds (chemprop, zchemprop): with dropout 0.2, 0.262 and
0.261; with batch norm, 0.135 and 0.129. Validation curves agree in shape and level (mean val_loss
at epoch 29: 0.0236 and 0.0206 without dropout, 0.0236 and 0.0244 with).
Test RMSE is dominated by one test molecule far outside the training range
(an error of 13 to 15 log units in every run) and varies between 0.62 and
0.88 for both programs.

## Speed

Apple M4 (10 cores: 4 performance, 6 efficiency). zchemprop's matrix
products use the M4's SME unit through its own kernel (bit-identical to the
plain SIMD kernel and to a sequential sum); other CPUs use the SIMD kernel,
which has not been timed against torch there.

### Prediction

20,000 ChEMBL molecules, the bundled 300-wide model
(`example_model_v2_regression_mol.pt`), `uv run scripts/bench.py
../zchem/work/chembl_20k.smi`:

| | threads | featurization | network | total |
|---|---|---|---|---|
| zchemprop (ReleaseFast) | 1 | 0.68 s | 2.09 s | 2.8 s |
| zchemprop | 4 | 0.20 s | 0.79 s | 1.0 s |
| zchemprop | 10 | 0.14 s | 0.72 s | 0.9 s |
| chemprop, Python API | 1 / 4 / 10 (torch) | 4.50 s (1 process) | 6.04 / 3.09 / 3.27 s | |
| `chemprop predict` | default (4) | | | 16.6 s |

### Training

Whole `train` commands (reading, featurization, splitting, training,
test predictions, writing), 5 epochs, warm-up 2, batch 64, ChEMBL
molecules with RDKit's MolLogP as target; chemprop with `--accelerator
cpu`, single-threaded (`OMP_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`) and
with torch's default threads; `uv run scripts/bench_train.py --sizes
2000,20000 --epochs 5 --threads 1,4,10`. The factor is the speed-up over
single-threaded chemprop.

| molecules | model | chemprop 1 thread | chemprop default | zchemprop -t 1 | -t 4 | -t 10 |
|---|---|---|---|---|---|---|
| 2,000 | d_h 300, FFN 300 (default) | 14.7 s | 12.1 s | 2.3 s (6.3x) | 1.2 s (12.7x) | 1.1 s (12.9x) |
| 2,000 | d_h 100, FFN 100 | 10.8 s | 9.9 s | 0.7 s (14.5x) | 0.4 s (30.6x) | 0.4 s (27.1x) |
| 2,000 | d_h 600, depth 4, FFN 2 x 600 | 25.5 s | 18.1 s | 8.0 s (3.2x) | 4.3 s (5.9x) | 4.2 s (6.1x) |
| 20,000 | d_h 300, FFN 300 (default) | 71.0 s | 46.1 s | 22.9 s (3.1x) | 11.3 s (6.3x) | 10.8 s (6.6x) |
| 20,000 | d_h 100, FFN 100 | 32.4 s | 24.2 s | 7.3 s (4.4x) | 3.4 s (9.6x) | 3.6 s (8.9x) |
| 20,000 | d_h 600, depth 4, FFN 2 x 600 | 176.2 s | 105.0 s | 79.1 s (2.2x) | 43.4 s (4.1x) | 42.4 s (4.2x) |

One run of the script, each cell timed once, except chemprop's last
default-threads cell: it read 130.9 s in that run, and 105.3 s and
105.0 s in two repeats; the table has the best. Against chemprop with its
default threads, zchemprop with its default threads is from about 2.5
times (large model, 20,000) to over 20 times (small model, 2,000) faster.
The short runs flatter zchemprop: from the two sizes of the small model,
about 8 s of chemprop's time does not grow with the data. On 20,000
molecules with the default model the ratio is 4.3.

Beyond four threads training gains little: the M4's four performance cores
share one SME unit (the largest products of a step run at about 1.1
TFLOP/s on one thread and 1.7 on four, `zig build bench-gemm`), and the
efficiency cores add little to the many short parallel steps. The model
file is the same, byte for byte, for every thread count, and `-t` above
the number of logical CPUs uses one thread per CPU.

On a busy machine a training step does not wait for workers that the
system has descheduled, only for the tasks they hold. 5,000 ChEMBL
molecules, 3 epochs (`train -i DATA.csv --epochs 3 --pytorch-seed 1 -q
-t N`), median of three:

| situation | -t 1 | -t 4 | -t 10 (default) |
|---|---|---|---|
| one run | 3.3 s | 1.6 s | 1.7 s |
| two runs at once (until both end) | 4.2 s | 2.8 s | 2.9 s |
| one run beside four busy loops | 3.9 s | 2.4 s | 2.6 s |
| one run beside ten busy loops | 6.1 s | 5.2 s | 5.2 s |

An earlier version of the thread team, which ended each parallel step only
when every worker had checked in, took 8.2 s for two runs at once and
9.6 s beside four busy loops with the default threads (single timings).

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

# Training
uv run scripts/compare_training.py          # every case; "all checks passed"
uv run scripts/compare_learning.py --n 5000 --seeds 3 --epochs 30
uv run scripts/bench_train.py
uv run scripts/make_training_fixtures.py    # regenerates tests/fixtures/training*
```

`compare_training.py` derives its tolerances from chemprop itself: for
every case it also trains chemprop with its matrix products computed in
float64 (the difference is chemprop's own product rounding) and zchemprop
from a start one ulp away; a quantity passes when zchemprop's deviation
from chemprop is at most three times the larger of those two deviations,
plus a floor of a few float32 ulps (see the script). `zig build test` needs
no Python: it checks the random number generators, splits, initial weights,
learning rates, batch orders and two tiny chemprop training runs from
`tests/fixtures/training`, finite-difference gradients of every layer and
loss (in f64), the matrix product bit for bit against the naive chain, and
that a written model predicts in `predict` exactly what training's
evaluation computed.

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
