# `chemprop train`: what zchemprop reproduces

A survey of chemprop's training behaviour for single-molecule models, written
before `zchemprop train` and kept as the reference with file and line numbers.
Where zchemprop deliberately differs, README.md ("Training: deliberate
differences") says so. The survey's working scripts became
`scripts/train_harness.py` (the instrumented chemprop run) and
`scripts/rng_reference.py` (the random number generators and splits); its
NumPy replica of the training loop and its hand-written model file are
superseded by `src/net.zig`, `src/train.zig` and `src/writer.zig`.


chemprop b904ada, lightning 2.6.6, torch 2.15.0, astartes 1.3.3, RDKit 2026.09.2.

- `C/` = the `chemprop/` package directory of a chemprop checkout (commit b904ada)
- `SP/` = the `site-packages/` directory of this repository's uv environment (`.venv/lib/python3.X/site-packages/`)
- `S/`: the survey's scratch scripts (not kept; see above)
- **[V]** = verified by running (CPU, arm64 macOS). **[S]** = read in source only.

## 0. How it was verified
- [V] `S/replica.py`: NumPy training with hand-written backward passes, starting from chemprop's initial weights (only the featurizer is borrowed).
  - Cases: A = default regression, 5 epochs. B = row weights + task weight 2.5 + `-l mse` + clip 0.3. C = 12-task BCE with NaNs.
  - A/B/C: LR identical, step losses within 2e-7 relative, weights within 2.5e-7 absolute.
  - D = batch norm: step losses agree to about 1e-6 for about 55 of 100 steps, then drift to about 1e-2. Gradients (incl. BN) match autograd to 1e-6 at the checkpoint. Perturbing W_i by 1 ulp drifts at least as much, so float32 sensitivity is the likely cause.
- [V] `S/rng_reimpl.py`: pure-Python split and shuffle RNGs, equal to numpy/astartes/chemprop.
- [V] `S/init_reimpl.py`: seeded initial weights bit-identical without torch.
- [V] `S/zig_like_writer.py`: hand-emitted model file loads with `strict=True` and predicts identically.

## 1. Surprises (read first)
- [V] Default regression test metric is **mse**, not rmse (the `--metrics` help text is wrong). `--metrics[0]` does not drive checkpointing; `--tracking-metric` does (default `val_loss`).
- [V] `--batch-norm` sets `drop_last=True` on train, val and test loaders (`C/cli/train.py:2328-2355`).
  - Train and val drop any trailing partial batch (`val_loss` covers the truncated val set).
  - n_val < batch size: zero val batches, run crashes ("`val_loss` which is not available").
  - Test predictions are complete: Lightning forces `drop_last=False` for predict.
  - Without BN the value is `False`: a trailing batch of size 1 is kept (the "drop size-1 batch" auto rule never runs from the CLI).
- [V] All ensemble members share one train sampler: model_1 continues the shuffle sequence where model_0 stopped.
- [V] Validation metrics are pooled over all tasks (and in scaled space for regression). Test metrics are per task then averaged (original units).
- [V] A batch with no present targets gives loss NaN and NaN gradients (poisons the weights).
- [V] `last.ckpt` is only rewritten when the best checkpoint is saved, so it equals best, not the final epoch.
- [V] `--tracking-metric prc` selects the **worst** PR AUC epoch (mode min).
- [V] `--split scaffold_balanced` crashes in this venv (`MurckoDecompose`: "bad any cast", RDKit 2026.09.2).
- [V] `--accelerator auto` (default) selects **MPS** on this Mac. Compare against `--accelerator cpu`.

## 2. CLI defaults
| option | default | ref |
|---|---|---|
| `--epochs` | 50; must be > warmup unless -1 | `C/cli/train.py:519,633` |
| `-b` | 64 | `C/cli/common.py:41` |
| `-n/--num-workers` | 0; no numeric effect expected [S] | `common.py:34` |
| `--warmup-epochs` | 2 | `train.py:510` |
| `--init-lr / --max-lr / --final-lr` | 1e-4 / 1e-3 / 1e-4 | `516-518` |
| `--split` / `--split-sizes` | random / 0.8 0.1 0.1 | `545,553` |
| `--data-seed` | 0 (split and shuffle) | `583` |
| `--pytorch-seed` | none (random) | `590` |
| `--ensemble-size` / `--num-replicates` | 1 / 1 | `195,565` |
| `--patience` | none, becomes = epochs (never triggers) | `521,1922` |
| `--min-delta` | 0 | `527` |
| `--grad-clip` | none | `533` |
| `--tracking-metric` | val_loss | `494` |
| `--dropout` / `--batch-norm` | 0.0 / off | `225,309` |
| precision | float32 ("32-true") [V] | |
| model | d_h 300, depth 3, agg norm /100, FFN 1 hidden layer of 300, ReLU, no bias in W_i/W_h, d_v 72, d_e 14 | [V] |

Seeds:
- [V] Replicate r: split seed = `data_seed + r` (`C/data/splitting.py:179`). Sampler seed = `data_seed` for **every** replicate.
- [V] Model j: `torch.manual_seed(pytorch_seed + j)`, `deterministic=True` (`train.py:1798-1805`). The same seed is reused in every replicate [S].
- [S] No pytorch seed: `torch.seed()`, `deterministic=False`. Splits and batch order stay reproducible.

## 3. Data
- CSV via `pandas.read_csv` (`C/cli/utils/parsing.py:38-96`) [S].
- SMILES = column 0, or `-s NAME`. `--no-header-row` is supported.
- Targets = `--target-columns`, else all columns except SMILES, `--ignore-columns`, `--splits-column`, `-w` (`parsing.py:98-124`). Column order = output order.
- Missing = pandas NA tokens (empty, `NA`, `N/A`, `NaN`, `nan`, `null`, `None`, `#N/A`, ...) giving NaN. Other non-numeric text is an error. All-missing rows are kept. Infinite values are not supported.
- Targets are converted to **float32 first** (`parsing.py:91`), then widened to f64 for scaling, then cast to f32 per batch.
- `-w COL`: float32 row weight, default 1. `--task-weights`: one per task, default 1. Neither is normalized.
- Invalid SMILES: [V] aborts with `RuntimeError: SMILES x is invalid!` (`C/utils/utils.py:74`). Nothing is skipped.
- Datasets are built in split-index order (permuted), not file order [V].
- `--splits-column` [S]: lowercased `train|val|test`, file order, other values ignored.
- `--splits-file` [S]: JSON `[{train,val?,test?}]`, lists or strings `"0-2,4"` (inclusive ranges); sets num_replicates = length.
- 2 data files [S]: file 1 is split train/val (needs `split_sizes[2]==0`), file 2 = test. 3 files = train/val/test, replicates forced to 1, no splits.json (`train.py:1150-1226`).

### 3.1 RNG primitives [V]
- `mt19937(seed)`: standard `init_genrand`: `k0=seed`, `ki = 1812433253*(k[i-1] ^ (k[i-1]>>30)) + i` (u32); standard twist and tempering. (numpy legacy RandomState and torch CPU.)
- `interval(g, max)`: if max==0 return 0; `mask = 2^bitlen(max)-1`; repeat `v = g.next32() & mask` until `v <= max`.
- `shuffle(g, x)`: `for i = n-1 down to 1: j = interval(g, i); swap(x[i], x[j])`.
- `PCG64(seed)` (`numpy.random.default_rng`): SeedSequence(seed) gives 4 u64 w; `initstate = w0<<64|w1`, `initseq = w2<<64|w3`; `inc = initseq<<1|1`; `state=0; step; state+=initstate; step`.
  - `step: state = state*0x2360ed051fc65da44385df649fccf645 + inc (mod 2^128)`.
  - `next64`: step, then `rotr64(hi ^ lo, state>>122)`.
  - `next32`: returns the low half, buffers the high half for the next call. **The buffer persists across shuffle calls.**
  - SeedSequence code: `seed_sequence_words` in `S/rng_reimpl.py`.

### 3.2 Random split [V] (`splitting.py:144`, `SP/astartes/samplers/interpolation/random_split.py`, `SP/astartes/main.py:216,331`)
- `p = [0..N-1]; shuffle(mt19937(seed), p); order = p[1:] + p[:1]` (rotate left by one).
- `n_tr = floor(N*f_tr)`, `n_va = floor(N*f_va)`; train = first n_tr, val = next n_va, test = **all the rest**.
- Normalization: if `f_tr + f_te + f_va != 1.0` (f64, in that order): `f_tr /= s`, `f_te /= s`, but **f_va is left as is**. E.g. `--split-sizes 0.7 0.1 0.2` triggers it (0.7+0.2+0.1 = 0.9999999999999999); the default does not.
- Two-way (val or test size 0): first `floor(N*f_tr)` = train, the **whole remainder** is the other set. If the sum != 1.0: `f_tr = a/(a+b)`.
- (1,0,0): all rows in train, in file order [S].

### 3.3 scaffold_balanced
Allocation [V] with stand-in keys; real Murcko keys not run (`splitting.py:110`, `SP/astartes/samplers/extrapolation/scaffold.py`, `abstract_sampler.py:87`, `main.py:147`).
- key_i = `MurckoScaffoldSmiles(mol, includeChirality=False)`, atom maps cleared [S]. Acyclic = "" (one group). Only the partition and first-appearance order matter, not the string.
- Groups in order of first appearance; members ascending.
- `n_va = floor(N*f_va)`, `n_te = floor(N*f_te)`, `M = min(n_te, n_va)` (two-way: `min(floor(N*f_tr), floor(N*f_te))` [S]).
- Stable sort by size ascending. `small = size <= M`, `large = rest` (sorted order). `shuffle(PCG64(seed), small)` (the list of groups).
- For g in small+large: if `|test|+|g| <= n_te`, into test; else if `|val|+|g| <= n_va`, into val; else train. Members are appended in group order.
- An empty set raises an error [V].

Other splits [S]: `random_with_repeated_smiles` (random split over sorted unique canonical SMILES, then expanded); `kennard_stone` and `kmeans` (AIMSim Morgan 2048, jaccard).

### 3.4 Batching (`C/data/dataloader.py:24-96`, `C/data/samplers.py:8-27`)
- [V] Train: `rg = PCG64(data_seed)`, `idx = [0..n_train-1]`. **Each epoch**: `shuffle(rg, idx)` in place (cumulative), then consecutive slices of b. `idx` indexes the train list (split order). `__iter__` is called exactly once per epoch.
- [V] Steps per epoch = `ceil(n_train/b)`; with BN `floor(n_train/b)`.
- [V] Val/test are not shuffled (split order).
- `--class-balance` [S] (`samplers.py:30-64`): positive = `row.any()` (**NaN counts as true**). With `default_rng(data_seed)` shuffle pos then neg each epoch (cumulative); interleave pos0,neg0,pos1,...; length `2*min`.

## 4. Target normalization
Task types containing "regression" only (`train.py:2279-2312`; `C/data/datasets.py:138-154`).
- [V] Fit per task on **train** present values: `mu = mean`, `sigma = population std (ddof=0)`.
- [S] sigma = 1 if `var <= n*eps*var + (n*mu*eps)^2`, eps = f64 epsilon (`SP/sklearn/preprocessing/_data.py:97`). [V] constant column gives 1; an all-missing column gives mu, sigma = NaN.
- [V] train and val targets become `(y-mu)/sigma`. Test targets stay raw.
- [V] Stored as `predictor.output_transform.{mean,scale}`, f32, shape (1,t) (`C/nn/transforms.py:45-55`).
- [V] The transform is identity in training mode; in eval mode `yhat = z*scale + mean`.
- [V] `on_validation_model_eval` keeps it in training mode (`C/models/model.py:163-168`): **train loss, val_loss and val/* are in scaled space**; test metrics and predictions are in original units.
- Classification and multiclass: no scaling.

## 5. Initialization
No custom init exists anywhere in chemprop (grep).
- [V] Every Linear: weight and bias ~ `U(-1/sqrt(fan_in), +1/sqrt(fan_in))` (`SP/torch/nn/modules/linear.py:124-128`).
- [V] Shapes (out,in): W_i (300,86) no bias; W_h (300,300) no bias; W_o (300,372)+b; ffn0 (300,300)+b; ffn_last (n_out,300)+b. n_out = t, or t*n_classes.
- [V] BN: gamma=1, beta=0, running_mean=0, running_var=1, num_batches_tracked=0.
- PReLU: init 0.25 [S].
- [V] Bit-exact recipe (arm64): `g = mt19937(low32(seed))`.
  - Draw order: W_i.w, [W_i.b], W_h.w, [W_h.b], W_o.w, W_o.b, then each FFN layer w, b (bracketed ones only with `--message-bias` [S]). Tensors are filled row-major.
  - Per element: `r = f32(g.next32() & 0xFFFFFF) * 2^-24`; `x = fma_f32(r, f32(hi)-f32(lo), f32(lo))` (single rounding; without fma, 1-ulp mismatches).
  - Weight bound in f64: `a = sqrt(5)`; `sqrt(3) * (sqrt(2/(1+a*a)) / sqrt(fan_in))`. Bias bound: `1/sqrt(fan_in)`.
  - x86 builds not checked.

## 6. Dropout and batch norm
- Dropout is inverted (keep with 1-p, scale 1/(1-p)), off in eval.
- [V] sites:
  - after every message update `H_t = drop(relu(H0 + W_h M_t))`, t = 1..depth-1 (`C/nn/message_passing/base.py:135-141`);
  - after `relu(W_o[V|M])`, per atom, before aggregation (`base.py:180-182`);
  - FFN: before every Linear except the first: `relu -> drop -> Linear` (`C/nn/ffn.py:48-60`).
- Not on the initial `relu(H0)`, not on the output, not directly on the first FFN input. With `--atom-descriptors`, also after W_d [S].
- Bit parity with torch dropout is impractical: it uses the global torch RNG, and each DataLoader iterator also draws an int64 from it (`SP/torch/utils/data/dataloader.py:690`) [S].
- [V] BN = `BatchNorm1d(300)` after aggregation, before X_d and the FFN (`model.py:94,130`). eps 1e-5, momentum 0.1, affine, running stats.
  - Train: normalize with batch mean and **biased** var (/N). `running = 0.9*running + 0.1*batch`, with **unbiased** var (/(N-1)) for running_var. num_batches_tracked += 1.
  - Eval: running stats. A training batch of size 1 raises; from the CLI that can only happen with `-b 1`, because BN sets drop_last.

## 7. Losses (`C/nn/metrics.py:78-124`)
`mask = isfinite(y)`; `y = nan_to_num(y, 0)` (`model.py:148-161`).

    N    = sum(mask)                      # count of present (row,task); NOT a sum of weights
    loss = sum_bt l_bt * w_b * tw_t * mask_bt / N
    dloss/dz_bt = (dl/dz) * w_b * tw_t * mask_bt / N

- MSE: `l=(z-y)^2`, `dl=2(z-y)`. [V]
- BCE with logits: `l = max(z,0) - z*y + log1p(exp(-|z|))`, `dl = sigmoid(z)-y`. [V]
- CE, z shape (b,t,K): `l = logsumexp(z_bt) - z_bt[int(y_bt)]`, `dl = softmax - onehot`; mask and N per (b,t). Formula [S] (a multiclass run was done, not replicated). Labels must be integers in 0..K-1; `--multiclass-num-classes` default 3.
- Training uses `train_step` (logits for classification and multiclass; unscaled-identity output for regression).
- [V] **val_loss** = same formula with data weights and task weights, accumulated over all val batches: `sum(all numerators)/sum(all N)` (not a batch-size-weighted mean).
- [V] Logged epoch train_loss = `sum(loss_step*N_step)/sum(N_step)`.

Other losses (`-l`) [S]:
| type | default loss | other valid losses |
|---|---|---|
| regression | mse | mae, rmse (sqrt of the whole ratio), bounded-mse/mae/rmse (targets with `<`/`>`), quantile-point = pinball-point |
| regression-mve | mve | |
| regression-evidential | evidential (`--v-kl`, default 0 on the CLI; `--eps`) | |
| regression-quantile | quantile = pinball (`--alpha` 0.1) | |
| classification | bce | binary-mcc |
| classification-dirichlet | dirichlet | |
| multiclass | ce | multiclass-mcc |
| multiclass-dirichlet | dirichlet | |
| spectral | sid | earthmovers = wasserstein |

Also registered: nlogprob_enrichment. The CLI does not check loss/type compatibility.

## 8. Optimizer and LR
- [V] `torch.optim.Adam(all params, lr=init_lr)` (`model.py:209`): one group, betas (0.9, 0.999), eps 1e-8, **weight_decay 0**, no amsgrad, not AdamW. Biases, BN gamma/beta and PReLU are included. 8 tensors by default.
- [V] f32 update, k = 1-based step:

        m += (g - m)*(1-b1);  v = b2*v + (1-b2)*g*g
        p -= (lr/(1-b1^k)) * m / (sqrt(v)/sqrt(1-b2^k) + eps)

- [S] A parameter without a gradient (W_h at depth 1) is skipped.
- Schedule (`C/schedulers.py:55-65`, `model.py:208-229`), **per optimizer step**:

        spe = steps per epoch (3.4);  W = warmup_epochs*spe;  Cd = (epochs - warmup_epochs)*spe
        lr(s), s = 0-based optimizer step:
          s < W        : init + s*(max-init)/W
          W <= s < W+Cd: max * (final/max)^((s-W)/Cd)
          else         : final

- [V] The first step uses `lr(0) = init_lr`; the scheduler advances after each step (`SP/lightning/pytorch/loops/training_epoch_loop.py:360`).
- [V] n_train=400, b=64, 5 epochs (spe 7, W 14, Cd 21): s=0..3: 1e-4, 1.642857e-4, 2.285714e-4, 2.928571e-4. s=14: 1e-3. s=15: 8.961505e-4. s=32..34: 1.389495e-4, 1.245197e-4, 1.115884e-4. **final_lr is never used by a step.**
- [V] warmup 0: lr(0) = max_lr.
- [S] epochs -1: Cd = 100*W. Early stopping does not change the schedule.
- [V] Clipping: global L2 norm over all grads; `coef = min(1, clip/(norm+1e-6))`; all grads are scaled before Adam.

### Per step
forward (train mode), loss, zero grads, backward, optional clip, Adam with lr(s), s += 1.

### Backward notes [V] (`S/replica.py: forward_backward`)
- The residual is the **pre-activation** `H0 = W_i x`. `H = relu(H0)` initially; `H_t = relu(H0 + W_h M_t)`. dH0 collects the initial-ReLU path plus every update's dZ.
- Message: `S = scatter_sum(H, dst)`, `M_e = S[src_e] - H[rev_e]`. Backward: `dS = scatter_sum(dM, src)`; `dH_e = dS[dst_e] - dM[rev_e]`.
- Final: `Mv = scatter_sum(H, dst)`, so `dH_e = dMv[dst_e]`. Input is `[V|Mv]` into W_o.
- Norm agg: `dA_atom = dG[mol]/100`.
- BN: `dx = gamma*dy_in`; `dG = (1/sqrt(var+eps)) * (dx - mean0(dx) - xhat*mean0(dx*xhat))`; `dgamma = sum0(dy_in*xhat)`; `dbeta = sum0(dy_in)`.
- ReLU'(0) = 0.

## 9. Loop, selection, early stop, metrics
- [V] Each epoch: train all batches, then full validation (eval mode; output transform left in train mode).
- Monitor `val_loss`, mode min. `--tracking-metric m` monitors `val/m`; mode = max if the metric's higher_is_better is true ([V] r2, roc, accuracy, f1, mcc), else min (`train.py:1870-1899`). m must be in `--metrics`, the default metric, or val_loss.
- [V] **Chemprop bug:** `prc` has `higher_is_better = None`, so `--tracking-metric prc` uses mode **min** and keeps the epoch with the lowest PR AUC.
- [V] No val set: monitor `train_loss` (epoch value), mode min (`train.py:1892-1897`).
- Checkpoint [S] (`train.py:1908-1920`; `SP/lightning/pytorch/callbacks/model_checkpoint.py:488-520,735`): top 1, strict `<` / `>` (ties keep the earlier epoch), NaN becomes +/-inf.
- EarlyStopping [S] (`SP/.../early_stopping.py:246`): improved iff `cur + min_delta < best` (min) or `cur - min_delta > best` (max), else wait += 1; stop when `wait >= patience`. **A non-finite monitored value stops immediately.**
- [V] After fit, test predictions use the **best** checkpoint; best.pt = best checkpoint (`train.py:1943-1999`).

Defaults: [V] listed from registry. regression* = mse; classification* = roc; multiclass* = multiclass-mcc; spectral = sid.
Registered metrics [V]: mse, mae, rmse, bounded-{mse,mae,rmse}, r2, binary-mcc, multiclass-mcc, roc, prc, accuracy, f1 (no "ce").

Aggregation (`model.py:187-201`): row weights are replaced by 1; predictions are `forward()` output (probabilities); for n_targets>1 take `[...,0]`; metric task_weights are 1.
- [V] **val/m**: one state over all val batches, all tasks pooled.
  - mse = sum sq err / count; rmse = its sqrt.
  - roc, prc: all present (row,task) entries flattened (micro). accuracy, f1, mae, r2 pool the same way [S] (r2 flattening [V]).
  - multiclass-mcc: MCC per task, then mean [V].
- [V] **test/m** (`train.py:2006-2040`): each task column computed alone over its present rows, then an **unweighted mean over tasks**; data and task weights ignored.
  - mse: mean squared error.
  - roc: exact trapezoidal AUC, ties handled; **a single-class task gives 0.0** and is still averaged.
  - prc: trapezoid over the PR-curve points (= sklearn `precision_recall_curve` + `auc`).
  - accuracy: `(p > 0.5) == y`; f1 = `2TP/(2TP+FP+FN)`, 0 if the denominator is 0 (`SP/torchmetrics/functional/classification/stat_scores.py:110`).
  - r2: `1 - SSres/SStot`.
  - multiclass-mcc: with argmax counts pred_k, true_k, correct c, total s: `(c*s - pred.true)/sqrt((s^2 - pred.pred)(s^2 - true.true))`, 0 if the product is 0.
  - binary-mcc [S] is **soft**: TP = sum(y*p), etc., on probabilities; `(TP*TN-FP*FN)/sqrt(prod + 1e-8)`, per task then mean.

## 10. Outputs
Default dir `chemprop_training/<csv stem>/<YYYY-MM-DDTHH-MM-SS>/` [S]. Tree [V]:

    config.toml
    splits.json                      [{"train":[...],"val":[...],"test":[...]}, ...one per replicate]
    [replicate_r/]                   only if num_replicates > 1
      train.csv val.csv test.csv                          (--save-data-splits)
      train_smiles.csv val_smiles.csv test_smiles.csv     (--save-smiles-splits)
      model_j/
        best.pt
        test_predictions.csv         smiles col(s) + target-named cols holding PREDICTIONS
        checkpoints/best-epoch={E}-{monitor with / -> _}={value:.2f}.ckpt, last.ckpt
        trainer_logs/version_0/{metrics.csv, hparams.yaml}

- [V] `--remove-checkpoints`: no `checkpoints/`. Logger is CSV because tensorboard is not installed (otherwise TensorBoard files).
- [V] metrics.csv columns: `epoch, step, train_loss_epoch, [train_loss_step], val/<m>..., val_loss`.
- [V] Multiclass predictions: `<col>` = argmax label, plus `<col>_prob` = string `"p0,p1,p2"`.
- No ensemble-average file; test results are only logged, one set per model.

### 10.1 best.pt (`C/models/utils.py:10-27`) [V] (`S/dump_pt.py`)
torch zip, pickle protocol 2. Top level: `hyper_parameters` (lightning `AttributeDict`), `state_dict` (`OrderedDict` with `_metadata`), `output_columns` (list[str]).

    hyper_parameters:
      batch_norm bool, metrics None | [metric objects], warmup_epochs 2,
      init_lr, max_lr, final_lr, X_d_transform None
      message_passing (AttributeDict): d_v 72, d_e 14, d_h 300, bias False, depth 3, dropout 0.0,
        undirected False, d_vd 0, V_d_transform None,
        graph_transform GraphTransform(Identity, Identity) module,
        activation ReLU() module, cls chemprop.nn.message_passing.base.BondMessagePassing
      agg (dict): dim 0, norm 100 (int), cls chemprop.nn.agg.NormAggregation
      predictor (AttributeDict): n_tasks, input_dim 300, hidden_dim [300], n_layers 1, dropout,
        task_weights None (multiclass: f32 tensor, shape (t,)), threshold None,
        n_classes (multiclass only), criterion None (a loss object with -l [S]),
        output_transform UnscaleTransform module | None, activation ReLU(),
        cls chemprop.nn.predictors.{RegressionFFN|BinaryClassificationFFN|MulticlassClassificationFFN}

    state_dict (f32 unless noted):
      message_passing.W_i.weight (300,86)
      message_passing.W_h.weight (300,300)
      message_passing.W_o.weight (300,372), message_passing.W_o.bias (300)
      [bn.weight, bn.bias, bn.running_mean, bn.running_var (300); bn.num_batches_tracked i64 scalar]
      predictor.ffn.0.0.weight (300,300), .bias
      predictor.ffn.k.2.weight, .bias       k = 1..n_layers; last is (n_out,300)
      predictor.criterion.task_weights (1,t)      (multiclass too: (1,t), not t*K)
      [predictor.output_transform.mean, .scale (1,t)]          regression
      metrics.i.task_weights (1,1)  for each metric i
      metrics.last.task_weights (1,t)                          criterion clone

- Metric accumulator states are not saved.
- [V] PReLU: extra keys `message_passing.tau.weight` and `predictor.ffn.k.0.weight` (one shared parameter; the CLI passes one module instance).
- [V] CLI LEAKYRELU = slope **0.01**. The string "leakyrelu" gives **0.1** (`C/nn/utils.py:46`).

### 10.2 Minimal writer that Python chemprop loads [V]
Tested: regression, regression+BN, 12-task classification, multiclass. `load_from_file(strict=True)` gives identical predictions; `chemprop predict` CLI output was byte-identical for regression.
- Zip, **stored**: `archive/data.pkl`, `archive/data/<key>` (raw little-endian), `archive/version` = `3\n`. Nothing else was needed.
- Pickle: `\x80\x02` ... `.`.
- tensor = REDUCE `torch._utils._rebuild_tensor_v2(BINPERSID ('storage', GLOBAL torch.FloatStorage|LongStorage, key, 'cpu', numel), 0, size, stride, False, collections.OrderedDict())`.
- `hyper_parameters`: plain dicts; the keys above with `activation "relu"`, `graph_transform None`, `d_vd None`, `criterion None`, `task_weights None`, `metrics None`; `cls` = GLOBAL; multiclass needs `n_classes`.
- `output_transform`: REDUCE `chemprop.nn.transforms.UnscaleTransform([mean...], [scale...])` (flat float lists), or None. No module `__dict__` pickling is needed.
- `state_dict`: a plain dict. Omit `metrics.*` (added on load, `model.py:276-286`). **Required**: `predictor.criterion.task_weights` (without it: KeyError). With an output_transform, include its mean and scale.
- `output_columns`: list[str].
- Not tested: non-ReLU activations. For LeakyReLU or others use REDUCE of the torch class with explicit args. A non-default loss is lost with `criterion None` (only matters for fine-tuning or val loss).

## 11. Lightning implicit behaviour
- [V] 2 sanity val batches before training (eval mode). [S] They run inside `isolate_rng` and metrics are reset, so no numeric effect (`SP/lightning/pytorch/trainer/trainer.py:412,1120`).
- [S] No `seed_everything`.
- [V] Clipping default None; precision 32-true; devices auto = 1 on this Mac. (Multi-GPU would switch to DDP.)
- [S] `deterministic=True` calls `torch.use_deterministic_algorithms(True)`; CPU runs matched the replica.
- [V] `predict(ckpt_path=None)` reloads the best checkpoint.
- [S] Predict forces `drop_last=False` (`SP/lightning/pytorch/utilities/data.py:259-287`); [V] effect seen.
- Training results depend on f32 summation order at the 1e-7 level per step (more with BN): compare with tolerances.

## 12. Test CSVs (`tests/data/` of the chemprop checkout) [V] shapes
| task | file | notes |
|---|---|---|
| regression | `regression.csv` | 500 rows, `smiles,logSolubility`; main oracle |
| regression, tiny | `regression/mol/mol.csv` | 100 rows, lipo |
| multi-task regression | `regression/mol_multitask.csv` | 499 rows, 12 QM9 targets with very different scales, no NaN, 3 zero-bond molecules |
| splits column | `regression/mol/mol_with_splits.csv` | `split` column |
| binary, missing targets | `classification.csv` | 500 rows, 12 Tox21 tasks, about 16% NaN, 2 zero-bond molecules; some val tasks single-class |
| binary, smaller | `classification/mol.csv` | 500 rows, 4 tasks, about 21% NaN |
| multiclass | `classification/mol_multiclass.csv` | 499 rows, 3 classes, very imbalanced (479/15/5): smoke test only |

- Row weights: no ready CSV (`regression/weights.csv` is a single column only). The verification used `S/reg_weighted.csv` (regression.csv + random `wt`).

## 13. Reproducing an oracle run
    uv run scripts/train_harness.py TRACE.json [--f64-linear] -- -i DATA.csv -o OUT --accelerator cpu --pytorch-seed 42 --epochs 5
(records per-step LR and loss, sampler orders, per-epoch metrics and the initial state dict;
`scripts/compare_training.py` runs it and compares with `zchemprop train --trace`.)

## 14. Found while implementing zchemprop's training
- [V] chemprop is bit-reproducible run to run on CPU with `--pytorch-seed` (two runs: identical per-step losses).
- [V] chemprop's float32 products (Accelerate) give the same errors as a k-sequential float32 accumulation; for small products (a few molecules) the result equals the float64 product rounded to float32.
- [V] A float32 training run is chaotic after the warm-up: chemprop with float64 matrix products, zchemprop from a start one ulp away, and zchemprop against chemprop all depart by 1e-4 around step 45 and by about 4e-2 by step 70 (5,000 ChEMBL molecules, default settings, seed 0). Some option combinations bifurcate early (`--message-bias --undirected`: a 3.6e-4 jump at step 7 for both programs). A one-ulp move of chemprop's initial weights alone rounds away for the first ~40 steps (losses bit-identical) and is no yardstick.
- [V] Multiclass MCC: `s` (the sample count) is the sum of predicted probabilities, so a task whose predictions all fall in one class gives 0, NaN or noise depending on how the probabilities round (seen: chemprop 0, an f64 recomputation NaN).
- [V] `--splits-column` runs also write splits.json (`len(data_path) < 3`).
- [V] The scaffold-balanced partitions of astartes with real Murcko keys (RDKit 2025.9.1, child uv environment) on regression.csv, classification.csv and 2,000 ChEMBL molecules, sizes (0.8,0.1,0.1), (0.7,0.1,0.2), (0.9,0.1,0), seeds 0, 1, 7: identical to zchemprop's (zchem's Murcko scaffolds).
- [V] Test RMSE on ChEMBL logP is dominated by one test molecule far outside the training range (error 13 to 15 log units in every run); MAE is the robust comparison.
