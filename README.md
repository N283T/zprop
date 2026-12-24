# zprop

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25596543.svg)](https://doi.org/10.5281/zenodo.25596543)

[chemprop](https://github.com/chemprop/chemprop) v2 in pure Zig: training
and inference of single-molecule models with no Python, PyTorch or RDKit at
run time. zprop reads chemprop's own `.pt` and `.ckpt` model files and
gives the predictions and learned fingerprints chemprop gives; `zprop
train` trains models as `chemprop train` does (the same splits, initial
weights, batch order and learning-rate schedule; losses, weights and test
predictions that differ only by float32 rounding, which a long run amplifies
exactly as it amplifies chemprop's own) and writes `best.pt` files that
Python chemprop loads. Molecules are read by [zchem](https://github.com/N283T/zchem), whose
RDKit-compatible atom and bond values reproduce chemprop's featurization
exactly on ordinary organic molecules.

## Build

Zig 0.17.1 (`build.zig.zon` fetches the pinned public [`N283T/zchem`](https://github.com/N283T/zchem) dependency automatically; runtime supports CPU, Apple Metal, and NVIDIA CUDA via `dlopen`/NVRTC with no compile-time CUDA SDK required):

```bash
zig build -Doptimize=ReleaseFast        # zig-out/bin/zprop
zig build test --summary all            # self-contained unit and fixture tests
```

## Usage

```bash
# Training (chemprop's options): OUT/model_0/best.pt, test_predictions.csv,
# metrics.csv, and OUT/splits.json, OUT/config.toml.
zprop train -i data.csv -o OUT --pytorch-seed 0
zprop train -i tox21.csv -o OUT --task-type classification --metrics roc prc \
    --epochs 30 --ensemble-size 5 --split scaffold_balanced --batch-norm

# Predictions: the input CSV with the prediction columns appended.
zprop predict -i molecules.csv -o preds.csv --model-paths model.pt

# An ensemble: the mean of the models' outputs, and every model's own
# outputs in preds_individual.csv.
zprop predict -i molecules.csv -o preds.csv --model-paths m0.pt m1.pt m2.pt

# Every output of the head (variance, evidential parameters, interval,
# Dirichlet uncertainty, class probabilities) as numbers.
zprop predict -i molecules.csv -o preds.csv --model-paths model.pt --raw-outputs

# Learned representations (chemprop fingerprint): fps_0.csv, one per model.
zprop fingerprint -i molecules.csv -o fps.csv --model-paths model.pt --ffn-block-index 0

# Any of these on the Apple GPU (see "GPU"): float32 results that differ
# from the CPU's in rounding only.
zprop train -i data.csv -o OUT --pytorch-seed 0 --accelerator mps
```

Options follow chemprop's CLI: `-s/--smiles-columns`, `--no-header-row`,
`--multi-hot-atom-featurizer-mode` (by default the featurizer whose width
matches the model), `--keep-h`, `--ignore-stereo`, `-b/--batch-size`, `-o`
(default `INPUT_preds.csv`, `INPUT_fps.csv`). zprop adds `-t/--threads`
(default: all CPUs), `--raw-outputs`, `--skip-invalid` (leave the outputs of
an unreadable SMILES empty instead of failing, as chemprop does), `--timing`
and `--profile` (time per phase). chemprop options that would change the
result and that zprop does not implement (`--add-h`, `--reorder-atoms`,
extra descriptors and features, reactions, uncertainty and calibration
methods, ...) are refused. `--accelerator` selects the device: `cpu` and
`auto` (the default) the CPU, `mps`, `gpu` and `metal` the Apple GPU (see
"GPU"); any other value is refused. `--devices` takes `auto`, `1` or `-1`
(zprop uses one device; other values are refused), `--num-workers` is
accepted and changes nothing.
`zprop featurize -i FILE.smi` writes chemprop's molecule graphs as text
(for the differential tests).

The output columns are chemprop's: the model's `output_columns`, or `pred_0`,
`pred_1`, ...; for MVE, evidential and quantile models the mean only (as
chemprop's `--uncertainty-method none`); for multiclass models the predicted
class and the probabilities as one `"%.6e"`-joined field. For binary
Dirichlet models zprop writes the probability (chemprop's CLI fails on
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
activation or state-dict entry zprop does not know. A model it cannot
evaluate exactly never gives a prediction.

Model files are untrusted input. The loader reads the zip archive (stored
entries; every offset, size and CRC checked) and the pickle with a
restricted reader that never imports or executes anything: globals are data,
and only a fixed table of torch rebuild functions is interpreted. Tensor views
must lie inside their storage and match the shapes the hyperparameters imply.

## Training

`zprop train` covers chemprop's single-molecule regression,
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
zprop's `-t` is the thread count. For testing, `--trace` also writes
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

What zprop reproduces (details with chemprop's file and line numbers in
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

On the CPU (the default), the same command and seed write the same bytes
whatever the thread count:
work is split into fixed pieces (matrix tiles, row and element chunks), each
computed the same way by whichever thread runs it. The matrix products give
the same bits with the SIMD kernel and the SME kernel (Apple M4), so a run is
also the same with and without SME; x86 machines without FMA instructions
round products differently (last bits). Without
`--pytorch-seed` chemprop is not reproducible; zprop draws a seed, prints
it and records it in `config.toml`.

### Deliberate differences

- `--tracking-metric prc`: chemprop's PR-AUC metric has no
  `higher_is_better`, so chemprop keeps the epoch with the lowest PR AUC;
  zprop keeps the highest.
- Batch norm: chemprop also drops the last incomplete batch of the
  validation and test sets (so `val_loss` misses up to a batch of molecules,
  and a validation set smaller than a batch crashes it); zprop evaluates
  every validation molecule. The training set still drops its last
  incomplete batch, as in chemprop.
- Dropout: chemprop's masks come from torch's global generator, which the
  data loader also draws from, so they cannot be reproduced. zprop uses a
  counter-based generator (a hash of seed, step, site and element; the same
  masks for any thread count), checked by the gradient tests (with fixed
  masks) and by statistics (keep rate, independence), and by
  `scripts/compare_learning.py`. Runs with dropout agree with chemprop's in
  distribution, not step by step.
- A training batch without any present target: chemprop's loss is 0/0 and
  its NaN gradient poisons every weight; zprop takes the gradient as 0
  (the step still advances the schedule) and warns.
- Multiclass MCC: chemprop takes the sample count as the sum of predicted
  probabilities, so a task whose predictions all fall in one class gives 0,
  NaN or a quotient of rounding errors depending on rounding; zprop uses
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
  input through pandas, whose number formatting zprop does not copy).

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
  real Murcko keys), and zprop's own files for 1 and 10 threads (byte for
  byte);
- within rounding: chemprop loads every `best.pt` zprop writes
  (`strict=True`) and predicts zprop's test predictions to 1e-6
  relative (3e-7 without batch norm); `zprop predict` gives chemprop's
  own test predictions from chemprop's `best.pt` to 2e-7;
- the training itself: on most cases the per-step loss differs from
  chemprop's by 1e-7 to 5e-6 relative over the whole run, epoch losses and
  metrics by about 1e-7, test predictions by 1e-7 to 1e-5. For scale,
  chemprop with only its matrix products rounded differently (float64, then
  float32) moves 10 to 10,000 times more on most of these cases (1e-3 on
  the default regression): a float32 run amplifies any rounding-level change
  (Adam normalizes small gradients; units cross the kink of ReLU). In three
  cases (multiclass, an architecture with `--message-bias --undirected`, the
  ensemble) the runs bifurcate: zprop moves away from chemprop by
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
zprop stopped after 19 epochs and chemprop after 10. chemprop alone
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
0.016, chemprop with float64 products 0.229 ± 0.012, zprop 0.230 ±
0.009. Over three seeds (chemprop, zprop): with dropout 0.2, 0.262 and
0.261; with batch norm, 0.135 and 0.129. Validation curves agree in shape and level (mean val_loss
at epoch 29: 0.0236 and 0.0206 without dropout, 0.0236 and 0.0244 with).
Test RMSE is dominated by one test molecule far outside the training range
(an error of 13 to 15 log units in every run) and varies between 0.62 and
0.88 for both programs.

## GPU (Apple silicon, Metal)

`--accelerator mps` (or `gpu`, `metal`) runs `train`, `predict` and
`fingerprint` on the Apple GPU through Metal; `cpu` and `auto` (the default)
run on the CPU. Apple silicon Macs only (M1 and later, GPU family Apple7);
on other machines, or when Metal cannot be used, the command stops with the
reason before it writes anything: it never falls back to the CPU on its
own. Nothing beyond the system frameworks is needed: the shaders are
compiled from source when the GPU is opened (Metal caches the result), so a build needs
neither Xcode's `metal` tool nor an Objective-C compiler.

```bash
zprop train -i data.csv -o OUT --pytorch-seed 0 --accelerator mps
zprop predict -i molecules.csv -o preds.csv --model-paths model.pt --accelerator mps
```

What runs where (also printed when the GPU is opened): on the GPU, message
passing, aggregation, batch norm, the FFN, the loss and its gradient, the
backward pass, gradient clipping and Adam, validation and the test
predictions; on the CPU, reading, featurization, splits, building each
batch (while the GPU runs the previous one), the predictor heads (sigmoid,
softmax, unscaling, ...), metrics and writing. Every option of `train`,
`predict` and `fingerprint` works on the GPU (`featurize` runs on the CPU
only and refuses `--accelerator mps`).

**What is guaranteed.** The GPU computes in float32 like the CPU, and
differs from it by rounding only:

- Inference: the matrix products are the CPU's arithmetic (one fused
  multiply-add chain per value, in the same order), and so are the gathers,
  aggregation, batch norm and the ReLU family; on the bundled models and the
  random variants 91% of predictions (20,000 molecules: 1.86 million predictions) are the CPU's bits, the largest
  difference is 2e-6 absolute (1.1e-5 relative), and no value is outside
  `1e-5 + 1e-4 |x|`. The rest comes from Metal's exp, tanh and log (ELU,
  SELU, tanh, attentive aggregation). On 1,000,000 ChEMBL molecules the
  bundled 300-wide ReLU model's GPU predictions are the CPU's, character
  for character.
- A molecule's prediction does not depend on the batch it is in or on
  `-b`, and the same GPU command gives the same bytes every time (all
  reductions run in a fixed order; no atomics).
- Training: the gradients of one step differ from the CPU's by float32
  rounding (other summation orders in some reductions and in the split
  weight-gradient products): against an exact (float64) reference, the
  GPU's error is distributed like the CPU's own (median 1.5e-7 relative per
  tensor against 1.6e-7, at most 5 times the CPU's on any tensor; see
  `tests/gpu.zig`). Dropout masks are the CPU's. Over a run, float32
  training amplifies rounding (see "Agreement with chemprop"), so a GPU run
  and a CPU run of the same seed end as two draws of the same distribution:
  over 5 seeds the held-out metrics of the two differ by less than the
  seed-to-seed spread (table below).
- `best.pt` files written by GPU runs load in Python chemprop with
  `strict=True` and predict what zprop predicts.

**What is not guaranteed.** GPU results are not the CPU's bytes (use the CPU
when you need those: they do not depend on the thread count or the
machine); they may change with the GPU model or a macOS update; long runs
diverge from the CPU run of the same seed as described.

Memory: training allocates every GPU buffer once, for the largest batch the
data can form; a batch the GPU cannot hold (memory, or arrays beyond the
kernels' 32-bit indices) is refused at the start, by name ("use a smaller
--batch-size").

Gradient clipping on the GPU computes the norm without float32 overflow
(the squares of the gradient scaled by a power of two, which changes no bit
of an ordinary norm). A non-finite gradient is handled as on the CPU: a NaN
norm leaves the gradient unclipped, an infinite one scales it by zero (an
infinite element becomes NaN); either way the weights become NaN and the
run stops at the end of the epoch on its non-finite loss.

Held-out quality, GPU against CPU (`scripts/compare_gpu.py learning`:
5,000 ChEMBL molecules, RDKit's Crippen logP as the target, 20 epochs,
pytorch seeds 0-4; classification is logP > 3, multiclass logP in three
bins; mean and standard deviation over the seeds):

| task | setting | metric | CPU | GPU | GPU - CPU |
|---|---|---|---|---|---|
| regression | default | MAE | 0.315 (0.016) | 0.323 (0.006) | +0.008 (+0.6 sd) |
| regression | dropout 0.2 | MAE | 0.347 (0.018) | 0.348 (0.008) | +0.001 (+0.0 sd) |
| regression | batch norm | MAE | 0.155 (0.011) | 0.148 (0.011) | -0.007 (-0.7 sd) |
| regression | dropout 0.2 | RMSE | 1.194 (0.036) | 1.160 (0.017) | -0.034 (-1.2 sd) |
| classification | default | ROC AUC | 0.9771 (0.0006) | 0.9773 (0.0011) | +0.0003 (+0.4 sd) |
| classification | dropout 0.2 | ROC AUC | 0.9760 (0.0015) | 0.9762 (0.0017) | +0.0001 (+0.1 sd) |
| classification | batch norm | ROC AUC | 0.9892 (0.0007) | 0.9892 (0.0007) | -0.0000 (-0.0 sd) |
| multiclass | default | MCC | 0.840 (0.013) | 0.843 (0.013) | +0.003 (+0.3 sd) |
| multiclass | dropout 0.2 | MCC | 0.830 (0.007) | 0.838 (0.008) | +0.008 (+1.1 sd) |
| multiclass | batch norm | MCC | 0.879 (0.014) | 0.870 (0.009) | -0.010 (-0.9 sd) |

(sd: the pooled seed-to-seed standard deviation; the standard error of a
difference of two 5-seed means is 0.63 sd. The script prints every metric:
RMSE and R2, PR AUC and accuracy too; none differs by more than 1.2 sd.)

### When to use the GPU

On an M4 (10-core GPU, the same memory as the CPU) the GPU trains 1.1 to
1.9 times faster than the CPU with all its threads in every case measured
(1.5 to 1.9 times for default-sized models, at any batch size from 8 to
1024; only a 32-wide model, which is over in 0.16 s, gains just 7%). For
prediction it wins only when there is enough work: 1.1 to 1.3 times faster
with the 300-wide default model from 20,000 molecules on, 1.7 times with
1024-wide and wider models (tables under "Speed"). The CPU's matrix
products already run on the M4's matrix unit (SME) at 1.2 to 1.8 TFLOP/s;
the GPU's reach 2 to 3 TFLOP/s in float32, and the rest of a step is bound
by memory bandwidth, which the two share. So:

- use `--accelerator mps` for training (any size) and for prediction of
  tens of thousands of molecules or more, or with wide models;
- use the CPU when you need results that are the same bytes on every
  machine and for every thread count;
- use the CPU for prediction of small jobs, narrow models and small
  batches. Opening the GPU and compiling the shaders adds about 0.03 s once
  Metal has cached the compiled shaders, and the GPU's per-batch cost does
  not shrink with the batch. Measured on an idle M4 (median of three):

  | prediction | CPU | GPU | CPU / GPU |
  |---|---|---|---|
  | 100 molecules, d_h 300 | 0.02 s | 0.05 s | 0.40x |
  | 1,000 molecules, d_h 300 | 0.06 s | 0.08 s | 0.70x |
  | 20,000 molecules, d_h 32 | 0.22 s | 0.28 s | 0.77x |
  | 20,000 molecules, d_h 64 | 0.27 s | 0.29 s | 0.93x |
  | 20,000 molecules, d_h 300, `-b 16` | 0.76 s | 0.86 s | 0.88x |
  | 20,000 molecules, d_h 300, `-b 1` | 1.19 s | 4.61 s | 0.26x |
  | 20,000 molecules, d_h 300, `-b 1024` | 0.98 s | 0.79 s | 1.25x |

  (300 molecules, 3 epochs of training: 0.13 s on both.)
- the GPU is much less sensitive to a busy CPU (single runs): training
  20,000 molecules (5 epochs, default model) takes 11.8 s on the CPU and
  6.7 s on the GPU alone, but 55.8 s on the CPU and 7.3 s on the GPU next
  to ten busy loops. Two GPU runs at once share the GPU (12.0 s for both,
  as one after the other).

Larger Apple GPUs (Pro, Max) have more cores and more memory bandwidth
than the M4 used here; they have not been measured.

## Speed

Apple M4 (10 cores: 4 performance, 6 efficiency). zprop's matrix
products use the M4's SME unit through its own kernel (bit-identical to the
plain SIMD kernel and to a sequential sum); other CPUs use the SIMD kernel,
which has not been timed against torch there.

### Prediction

20,000 ChEMBL molecules, the bundled 300-wide model
(`example_model_v2_regression_mol.pt`), `uv run scripts/bench.py
../zchem/work/chembl_20k.smi`:

| | threads | featurization | network | total |
|---|---|---|---|---|
| zprop (ReleaseFast) | 1 | 0.68 s | 2.09 s | 2.8 s |
| zprop | 4 | 0.20 s | 0.79 s | 1.0 s |
| zprop | 10 | 0.14 s | 0.72 s | 0.9 s |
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

| molecules | model | chemprop 1 thread | chemprop default | zprop -t 1 | -t 4 | -t 10 |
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
default threads, zprop with its default threads is from about 2.5
times (large model, 20,000) to over 20 times (small model, 2,000) faster.
The short runs flatter zprop: from the two sizes of the small model,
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

### GPU against CPU

Whole commands, the same command with and without `--accelerator mps`; the
CPU with all 10 threads (the default); median of three runs (two for the
largest), range in parentheses; `uv run scripts/bench_gpu.py`. Training on
ChEMBL molecules with RDKit's logP, batch 64 unless given, seed 0; the d_h
2048 models have depth 6 (the size of foundation models) and random
initial weights. Prediction with chemprop's bundled 300-wide model and a
random 2048-wide model of depth 6, `--skip-invalid`.

| case | CPU | GPU | CPU / GPU |
|---|---|---|---|
| train 2,000, 5 epochs, d_h 300 (default) | 1.20 s (1.19-1.42) | 0.79 s (0.79-0.93) | 1.52x |
| train 2,000, 5 epochs, d_h 100, FFN 100 | 0.44 s (0.44-0.44) | 0.28 s (0.28-0.29) | 1.58x |
| train 2,000, 5 epochs, d_h 600, depth 4, FFN 2 x 600 | 4.38 s (4.37-4.51) | 2.75 s (2.74-2.77) | 1.59x |
| train 20,000, 5 epochs, d_h 300 (default) | 11.57 s (11.51-11.64) | 6.97 s (6.96-6.97) | 1.66x |
| train 20,000, 5 epochs, d_h 100, FFN 100 | 3.91 s (3.89-4.12) | 2.18 s (2.16-2.23) | 1.79x |
| train 20,000, 5 epochs, d_h 600, depth 4, FFN 2 x 600 | 42.56 s (42.37-42.90) | 26.04 s (25.97-26.04) | 1.63x |
| train 2,000, 3 epochs, d_h 2048, depth 6, batch 256 | 35.60 s (35.37-35.84) | 20.76 s (20.65-20.87) | 1.72x |
| train 5,000, 3 epochs, d_h 2048, depth 6, batch 1024 | 85.83 s (85.81-85.86) | 55.49 s (55.01-55.96) | 1.55x |
| predict 20,000, bundled d_h 300 | 1.10 s (0.89-1.32) | 0.95 s (0.81-1.10) | 1.15x |
| predict 100,000, bundled d_h 300 | 4.36 s (4.33-4.40) | 3.46 s (3.41-3.51) | 1.26x |
| predict 20,000, d_h 2048, depth 6 | 44.79 s (44.75-44.82) | 25.48 s (25.21-25.75) | 1.76x |
| predict 100,000, d_h 2048, depth 6 | 222.39 s (222.20-222.58) | 126.90 s (125.93-127.86) | 1.75x |

Where the time goes (`--profile`; `ZPROP_GPU_KERNEL_TIMES=1` gives the
GPU time per kernel). Default model, 20,000 molecules: on the CPU a step
takes about 8.6 ms, of which the matrix products are 62% (the backward
pass's 43%) and the element-wise and gather passes 28%; batching is 1.5%
and featurization 1.4% of the run. On the GPU a step takes about 5 ms:
products 63%, the fused activation passes 14%, gathers and message
differences 13%; the CPU builds the next batch meanwhile (0.25 ms) and
waits for the GPU the rest of the time. With d_h 2048 the products are 90%
of the GPU's time, at about 3 TFLOP/s (Metal Performance Shaders' own
product reaches about the same on these shapes, `zig build bench-gpu`).
For prediction with the 300-wide model the GPU's products run at about 1.5
TFLOP/s and the gathers are bound by memory bandwidth; the CPU featurizes
the next 16,384 molecules while the GPU runs the current ones.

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

# GPU (see CLAUDE.md for what each must print)
uv run scripts/compare_gpu.py inference ../zchem/work/chembl_20k.smi --limit 5000
uv run scripts/compare_gpu.py determinism
uv run scripts/compare_gpu.py chemprop
uv run scripts/compare_gpu.py learning --seeds 5 --epochs 20
uv run scripts/bench_gpu.py
uv run scripts/compare_exact.py BASELINE_BINARY   # the CPU track, byte for byte
uv run scripts/check_outputs.py                     # output files: devices, FIFOs, links, modes
```

`compare_training.py` derives its tolerances from chemprop itself: for
every case it also trains chemprop with its matrix products computed in
float64 (the difference is chemprop's own product rounding) and zprop
from a start one ulp away; a quantity passes when zprop's deviation
from chemprop is at most three times the larger of those two deviations,
plus a floor of a few float32 ulps (see the script). `zig build test` needs
no Python: it checks the random number generators, splits, initial weights,
learning rates, batch orders and two tiny chemprop training runs from
`tests/fixtures/training`, finite-difference gradients of every layer and
loss (in f64), the matrix product bit for bit against the naive chain, and
that a written model predicts in `predict` exactly what training's
evaluation computed.

## Output files

Output files (predictions, fingerprints, `featurize -o`, and everything
`train` writes) never appear truncated under their final name: a new file,
or an existing regular file (also through a symbolic link, which stays a
link), is written to a hidden temporary file in the same directory
(`.NAME.RANDOM.partial`, with the existing file's permissions), synced and
renamed over it when complete, and deleted after any failure. Everything
else is written directly, as a plain create and write: an existing device,
FIFO or socket, any path under `/dev/` or `/proc/` (`-o /dev/stdout`,
`/dev/null`, `/dev/fd/N`), and any file whose directory does not allow the
temporary file (a writable file in a read-only directory). Only a run
killed by a signal can leave a temporary file behind.
`scripts/check_outputs.py` checks every case.

## Credits

zprop reimplements [chemprop](https://github.com/chemprop/chemprop)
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
