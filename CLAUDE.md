# zchemprop

chemprop v2 in Zig: inference (`predict`, `fingerprint`) and training
(`train`: hand-written backward passes, Adam, chemprop's schedule, splits and
outputs). Depends on zchem (`../zchem`, path dependency, module `zchem`),
which needs `zchem.rdkit_props` (branch `feature/rdkit-atom-values` or later).

## Build & test

```bash
zig build                                   # zig-out/bin/zchemprop
zig build -Doptimize=ReleaseFast            # for comparisons and timings
zig build test --summary all                # self-contained: no Python, no files outside the repo
zig build test -Dtest-filter=TEXT
zig build bench-gemm -Doptimize=ReleaseFast -- THREADS   # matrix product throughput
uv run ruff format scripts && uv run ruff check scripts && uv run ty check scripts
```

`zig build test` includes `tests/training.zig` (RNG, split and init vectors
and two tiny chemprop training traces, `tests/fixtures/training_data.zig`,
written by `scripts/make_training_fixtures.py`; do not edit by hand) and the
finite-difference gradient checks of `net.zig` and `loss.zig` (in f64). The
tests also pass as x86_64 under Rosetta (`-Dtarget=x86_64-macos`), which
exercises the SIMD kernel without fused multiply-add.

Zig 0.17 (see zchem's CLAUDE.md for the pitfalls): unmanaged `ArrayList`,
`std.Io`, `main(init: std.process.Init)`, `std.enums.values` instead of
`std.meta.fields`. `@min`/`@max` with a small constant narrow the result
type (`7 + @min(x, 6)` is a `u3` and overflows): cast first.

## Layout

- `src/featurize.zig` — chemprop's atom featurizers (V1, V2, ORGANIC, RIGR),
  bond featurizers, `MolGraph`, `BatchGraph`. Values come from
  `zchem.rdkit_props`; chirality tags and hybridization are RDKit's, from
  `ParseOptions.rdkit_chiral_tags` / `rdkit_hybridizations` (zchem keeps
  another set of marks itself); bonds are emitted in RDKit's bond order
  (`ParseOptions.rdkit_bond_order`) and RDKit's direction
  (`bondOrientation`: ring closures begin at the closing atom unless the
  opening digit has the bond symbol, dative bonds at the donor)
- `src/tensor.zig` — `Matrix`, `Buffer`, `Linear` (torch layout; its
  product is `gemm.zig`'s), activations, softplus, softmax
- `src/gemm.zig` — `C = op(A) op(B)` (operands straight or transposed),
  packed and blocked; every element of C is one fused multiply-add chain
  over k in order (from zero, the bias or the old C), so results do not
  depend on tiling or threads and equal `gemm.reference` bit for bit. Two
  kernels with the same bits: SIMD (`@Vector`, any target; without FMA
  hardware it multiplies and adds separately) and SME (`FMOPA` in inline
  assembly, Apple aarch64 with `hw.optional.arm.FEAT_SME`; one streaming
  block per macro tile, predicated edges; at most `sme_threads` workers run
  it at once)
- `src/team.zig` — `Team`: persistent worker threads (spin with yields,
  then futex) for the many short parallel steps of a training step; `run`,
  `ranges`. A run waits for its tasks (claimed by compare-and-swap of one
  word), never for idle workers, so a descheduled thread does not stall it;
  at most one thread per logical CPU. The doc comment states the
  synchronization argument; keep it true when changing the protocol
- `src/net.zig` — the trainable MPNN (`Arch`, `Layout`: one flat parameter
  buffer in state-dict order, `initParams`: torch's initialization bit for
  bit, `Net(T).forward/backward`, `Cache`, `GraphIndex`: per-atom edge
  lists). Generic over the float type (f32 for training, f64 for the
  gradient checks). Every pass is split into fixed chunks of rows or
  elements that own their outputs (sums in edge or row order), so a run
  gives the same bits for any thread count
- `src/loss.zig` — mse, bce, ce with chemprop's weighting and their gradients
- `src/metrics.zig` — chemprop's metrics: `pooled` (val/*), `task` and
  `taskMean` (test/*)
- `src/rng.zig` — MT19937 (numpy legacy, torch CPU), PCG64 with numpy's
  SeedSequence, numpy's bounded integers and shuffle, torch's `uniform_` and
  `nn.Linear` init, the counter-based dropout generator
- `src/split.zig` — chemprop's random and scaffold-balanced splits through
  astartes (size normalization, rotation, two-way splits), `--splits-file`
  index text
- `src/train.zig` — one replicate: target scaling, the shared sampler,
  `trainModel` (steps, Adam, LR schedule, clipping, validation, checkpoint
  and early-stopping rules, test predictions through the written file and
  `model.zig`), `Trace` (`--trace`)
- `src/writer.zig` — `best.pt`: a stored zip with a protocol-2 pickle that
  Python chemprop loads with `strict=True`
- `src/cli_train.zig` — `zchemprop train`: options (chemprop's names;
  everything else refused by name), CSV reading as pandas, Murcko keys for
  scaffold splits, output files
- `src/model.zig` — `load` (checkpoint to `Model`, with every
  hyperparameter and tensor shape checked; anything unknown is
  `error.UnsupportedModel` with a `Diagnostic`), `fingerprint`, `encode`,
  `predict` (the forward pass over a `BatchGraph`, buffers in a `Workspace`)
- `src/torchfile.zig` — `torch.save` zip files: the pickle, storages,
  `TensorRef`, f32 copies
- `src/pickle.zig` — restricted pickle reader: globals and calls are data
- `src/zip.zig` — stored-entry zip reader with bounds and CRC checks
- `src/csv.zig` — CSV reading and field quoting
- `src/main.zig` — CLI: `predict`, `fingerprint`, `featurize`; `train`
  dispatches to `cli_train.zig`
- `tests/fixtures.zig`, `tests/fixtures/` — tiny chemprop models (d_h 8)
  with chemprop's outputs, two models that must be refused, and a fuzz test
  of damaged files; `tests/fixtures` is generated by
  `scripts/compare_models.py fixtures` (do not edit by hand)
- `scripts/compare_featurizers.py` — V, E, edge_index, rev_edge_index
  against chemprop, mismatches by class
- `scripts/compare_models.py` — `bundled` (chemprop's `tests/data` models),
  `variants` (random models), `fixtures`
- `scripts/bench.py` — prediction timings against chemprop
- `scripts/train_harness.py` — `chemprop train` instrumented (per-step LR
  and loss, sampler orders, initial state; `--f64-linear` for the tolerance
  calibration)
- `scripts/compare_training.py` — `zchemprop train` against chemprop, case
  by case (see "Verification")
- `scripts/compare_learning.py` — learning quality over several seeds
- `scripts/bench_train.py` — training timings against chemprop
- `scripts/make_training_fixtures.py`, `scripts/rng_reference.py` — the
  training fixtures and the pure-Python RNG and split references
- `docs/chemprop-training.md` — chemprop's training behaviour with file and
  line references (the survey zchemprop follows)

## Conventions

- chemprop (`~/ghq/github.com/chemprop/chemprop`, commit b904ada) is the
  reference: follow its code function by function, quirks included, and say
  so in a comment where it looks wrong (`SpectralFFN`'s double activation,
  the bond-type pad of `MultiHotBondFeaturizer`).
- A silently wrong prediction is the worst outcome. Every hyperparameter
  that changes the computation is read and checked; every state-dict entry
  must be used or be training-only (`metrics.*`, `predictor.criterion.*`);
  unknown classes, activations, heads and options are refused with a
  message naming them.
- Model files are untrusted: no recursion over pickled values, sizes checked
  against the input before allocating, tensor views inside their storage.
- Layer code is plain functions of explicit inputs and outputs over
  `Matrix`, so that backward passes can be written next to them; keep
  intermediate activations reachable (the `Workspace`) rather than fusing
  them away.
- Python scripts are the test oracle only (`uv run`, chemprop from the
  local checkout); they must pass ruff format, ruff check and ty check.
- Training must give the same bytes for any `-t`: parallel work is split
  into fixed tasks (matrix tiles, row and element chunks) that each own
  their outputs; a reduction over a dimension runs in a fixed order inside
  one task (or per fixed chunk, then over the chunks in order). Never let
  the thread count decide a chunk boundary of a sum.
- chemprop's quirks that change numbers users compare are reproduced
  (`docs/chemprop-training.md`); plain defects that lose or worsen results
  are not, and each such difference is listed in README.md.

## Verification

```bash
zig build -Doptimize=ReleaseFast
uv run scripts/compare_featurizers.py ../zchem/work/chembl_20k.smi
uv run scripts/compare_featurizers.py --organic ../zchem/work/ccd_openeye.smi
uv run scripts/compare_featurizers.py --details work/compare/all ../zchem/work/ccd_openeye.smi
```

Every mode: no mismatch. The whole CCD adds metal complexes (dative
bonds: `bond:bond_type` 12, `bond:ring` 9, `bond_direction` 10,
`bond:stereo` 1), 50 `rd_fail` (complexes RDKit rejects) and 212
`both_fail`. `--keep-h` and `--ignore-stereo` change nothing.

```bash
uv run scripts/compare_models.py bundled ../zchem/work/chembl_20k.smi --limit 2000
uv run scripts/compare_models.py variants ../zchem/work/chembl_20k.smi --limit 1000
```

Both must end in "all checks passed": every value within
`1e-5 + 1e-4 |x|` of chemprop's (`over_tol` 0) and every out-of-scope
bundled model refused. A change to a variant or to the fixture molecules
needs `uv run scripts/compare_models.py fixtures` and a look at the diff.

```bash
uv run scripts/compare_training.py            # about 25 minutes
uv run scripts/compare_training.py --cases reg,bn --work work/ct
```

Every check must pass ("all checks passed"; 330 checks over 15 cases and
27 scaffold partitions). Exact: thread independence (all output files byte
for byte, `-t 0` against `-t 1`), splits.json, initial weights, batch
orders, learning rates, best epochs, scaffold partitions (astartes on RDKit
2025.9.1 in a child uv environment, real Murcko keys). Within tolerance:
step losses, epoch losses and metrics, final weights, test predictions and
metrics, against the larger of chemprop's own deviation with float64 matrix
products and zchemprop's own deviation from a one-ulp start (times 3, plus
small floors); see the script's docstring. `--message-bias --undirected`
and some other combinations make both programs' runs bifurcate at
rounding-level changes; the calibration runs show it.

```bash
uv run scripts/compare_learning.py --n 5000 --seeds 3 --epochs 30   # ~15 min
uv run scripts/bench_train.py                                        # ~15 min
zig build test -Dtarget=x86_64-macos       # x86_64 SIMD kernel under Rosetta
zig build -Dtarget=x86_64-linux-musl -p work/cross-x86   # compile only;
zig build -Dtarget=aarch64-linux-musl -p work/cross-arm  # -p keeps zig-out
```

`uv run scripts/make_training_fixtures.py` regenerates
`tests/fixtures/training*` (after a deliberate change to the fixture runs).
