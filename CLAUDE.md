# zprop — chemprop v2 in Zig: inference and training (follows chemprop b904ada)

`predict`, `fingerprint` and `train` (hand-written backward passes, Adam,
chemprop's schedule, splits and outputs). Depends on zchem (`../zchem`,
path dependency, module `zchem`), which must provide `zchem.rdkit_props`.

## Checks

```bash
zig build                                   # zig-out/bin/zprop
zig build -Doptimize=ReleaseFast            # for comparisons and timings
zig build test --summary all                # self-contained: no Python, no files outside the repo
zig build test -Dtest-filter=TEXT
zig build test -Dtarget=x86_64-macos        # x86_64 under Rosetta: the SIMD kernel without FMA
zig build -Dtarget=x86_64-linux-musl -p work/cross-x86   # compile only;
zig build -Dtarget=aarch64-linux-musl -p work/cross-arm  # -p keeps zig-out
zig build bench-gemm -Doptimize=ReleaseFast -- THREADS   # matrix product throughput
zig build bench-gpu -Doptimize=ReleaseFast                # GPU products (and MPS's, for reference)
uv run ruff format scripts && uv run ruff check scripts && uv run ty check scripts
```

`zig build test` includes `tests/gpu.zig` (GPU passes against the CPU's,
every tensor against an f64 reference; skipped without a Metal device;
`ZPROP_GPU_REPORT=1` prints every comparison), `tests/training.zig` (RNG,
split and init vectors, two tiny chemprop training traces) and the
finite-difference gradient checks of `net.zig` and `loss.zig` (in f64).

Oracle comparisons (build ReleaseFast first). Expected counts and details
are in `docs/verification.md`.

```bash
uv run scripts/compare_featurizers.py ../zchem/work/chembl_20k.smi
uv run scripts/compare_featurizers.py --organic ../zchem/work/ccd_openeye.smi
uv run scripts/compare_featurizers.py --details work/compare/all ../zchem/work/ccd_openeye.smi
```

Every mode: no mismatch.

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
uv run scripts/compare_learning.py --n 5000 --seeds 3 --epochs 30   # ~15 min
uv run scripts/bench_train.py                                        # ~15 min
```

`compare_training.py` must end in "all checks passed". Batch orders,
learning rates, splits, initial weights, best epochs and thread
independence are exact; losses, weights and predictions are within a
tolerance calibrated from chemprop's float64 run and zprop's one-ulp run
(the script's docstring).

```bash
uv run scripts/compare_exact.py BASELINE   # CPU track: every file byte for byte ("all identical")
uv run scripts/check_outputs.py            # output files: devices, FIFOs, links, modes, failures
uv run scripts/compare_gpu.py inference ../zchem/work/chembl_20k.smi --limit 5000
uv run scripts/compare_gpu.py determinism
uv run scripts/compare_gpu.py chemprop
uv run scripts/compare_gpu.py learning --seeds 5 --epochs 20   # ~10 min
uv run scripts/bench_gpu.py --repeat 3                          # ~25 min, machine idle
ZPROP_GPU_REPORT=1 zig build test "-Dtest-filter=GPU gradients"
```

`BASELINE` is a ReleaseFast build of the commit before the change.
`inference` must end in "all checks passed" (every value within
`1e-5 + 1e-4 |x|` of the CPU's; GPU predictions the same bytes for `-b 64`
and `-b 1000` and for two runs); `determinism` and `chemprop` too.
`learning` prints the test metrics of both devices over seeds; their
difference should stay within about one seed-to-seed standard deviation.
Metal's validation: run GPU commands with `MTL_DEBUG_LAYER=1
MTL_SHADER_VALIDATION=1 MTL_SHADER_VALIDATION_REPORT_TO_STDERR=1` (without
the last one shader validation reports nothing) and check that stderr has
no report. `ZPROP_MEMLOG=1` prints GPU and process memory after each
epoch (they must stay flat). `ZPROP_GPU_KERNEL_TIMES=1` runs each dispatch
in its own command buffer and prints GPU time per kernel.

Generated files, never edited by hand: `tests/fixtures/` (inference
fixtures, from `uv run scripts/compare_models.py fixtures`) and
`tests/fixtures/training*` incl. `training_data.zig` (from
`uv run scripts/make_training_fixtures.py`, after a deliberate change to
the fixture runs).

## Reference & data

- chemprop at `~/ghq/github.com/chemprop/chemprop`, commit b904ada; its
  training behaviour, with file and line references, is surveyed in
  `docs/chemprop-training.md`.
- Molecule sets: `../zchem/work/chembl_20k.smi`, `../zchem/work/ccd_openeye.smi`.
- Python scripts are the test oracle only (`uv run`, chemprop from the
  local checkout).

## Conventions

- chemprop is the reference: follow its code function by function, quirks
  included, and say so in a comment where it looks wrong (`SpectralFFN`'s
  double activation, the bond-type pad of `MultiHotBondFeaturizer`).
- chemprop's quirks that change numbers users compare are reproduced
  (`docs/chemprop-training.md`); plain defects that lose or worsen results
  are not, and each such difference is listed in README.md.
- Featurization uses RDKit's chirality tags and hybridizations
  (`ParseOptions.rdkit_chiral_tags` / `rdkit_hybridizations`; zchem keeps
  another set of marks itself) and emits bonds in RDKit's bond order
  (`ParseOptions.rdkit_bond_order`) and direction (`bondOrientation`: ring
  closures begin at the closing atom unless the opening digit has the bond
  symbol, dative bonds at the donor).
- A silently wrong prediction is the worst outcome. Every hyperparameter
  that changes the computation is read and checked; every state-dict entry
  must be used or be training-only (`metrics.*`, `predictor.criterion.*`);
  unknown classes, activations, heads and options are refused with a
  message naming them (`error.UnsupportedModel` with a `Diagnostic`).
  `zprop train` takes chemprop's option names and refuses anything else by
  name.
- Model files are untrusted: no recursion over pickled values (globals and
  calls are data), sizes checked against the input before allocating,
  tensor views inside their storage.
- Written `best.pt` files must load in Python chemprop with `strict=True`;
  `initParams` reproduces torch's initialization bit for bit.
- Layer code is plain functions of explicit inputs and outputs over
  `Matrix`, so that backward passes can be written next to them; keep
  intermediate activations reachable (the `Workspace`) rather than fusing
  them away.
- Two tracks. The CPU (`--accelerator cpu`, the default) is the exact
  track: a change to it must leave every output byte the same
  (`scripts/compare_exact.py` against a build of the previous commit). The
  GPU is the fast track: results may differ from the CPU's by rounding
  (other summation orders in reductions and split products; Metal's exp,
  tanh and log), never by more (`tests/gpu.zig`,
  `scripts/compare_gpu.py`). GPU code never changes CPU code paths; shared
  CPU code (`model.applyHead`) was moved, not changed.
- `gemm.zig`: every element of C is one fused multiply-add chain over k in
  order (from zero, the bias or the old C), so results do not depend on
  tiling or threads and equal `gemm.reference` bit for bit. The SIMD and
  SME kernels give the same bits (without FMA hardware SIMD multiplies and
  adds separately); at most `sme_threads` workers run SME at once.
- Training must give the same bytes for any `-t`: parallel work is split
  into fixed tasks (matrix tiles, row and element chunks) that each own
  their outputs; a reduction over a dimension runs in a fixed order inside
  one task (or per fixed chunk, then over the chunks in order). Never let
  the thread count decide a chunk boundary of a sum.
- `team.zig`: a run waits for its tasks (claimed by compare-and-swap of one
  word), never for idle workers, so a descheduled thread does not stall it;
  at most one thread per logical CPU. Its doc comment states the
  synchronization argument; keep it true when changing the protocol.
- Metal is reached through the Objective-C runtime with frameworks opened
  by `dlopen`: no SDK, no Objective-C compiler, no `metal` tool at build
  time. Shaders (`src/shaders/`) are compiled from source when the GPU is
  opened. Metal code is compiled only on aarch64 macOS; elsewhere
  `Device.open` is `error.MetalUnavailable`.
- GPU synchronization and memory (`gpu.zig`, `metal.zig`; `gpu.zig`'s doc
  comment states the rules): one thread (the main thread) drives the GPU;
  worker threads never touch a Metal object. Every command buffer is
  retained until waited for and its status checked (`Context.waitSeq`,
  `drain`); a failure is an error with Metal's text, never a silent
  fallback. Command buffers do not retain buffers: free or replace one only
  through `Context.replaceBuffer` (it keeps the old buffer until the next
  full `drain`; on an error the old one stays alive), free one only after
  `drain`. The CPU writes a shared buffer only when no command buffer in
  flight reads it (inputs are double-buffered; `Inputs.last_use`). Every
  `begin`/`commit` is one autorelease pool; objects from `new...`/`alloc`
  are released exactly once. Long work is split into command buffers of
  about 35 ms (`split_flops`).
- GPU counts: every array a kernel indexes has fewer than 2^32 elements
  (`gpu.checkIndexable`, called before allocating in `Trainer.init` and per
  batch in `gpu_model`); a new array or kernel argument needs its entry
  there. Each kernel's threadgroup size is in `gpu.threadsOf`, checked
  against the pipeline when the pipelines are built.
- GPU kernels: every index into a buffer is checked against a size the
  kernel is given; every reduction runs over fixed chunks combined in a
  fixed order (no atomics), so a GPU run gives the same bytes every time;
  products without split-K are one fused multiply-add chain per element,
  as on the CPU (inference uses no split, so a molecule's result does not
  depend on its batch). Loops over simdgroup-matrix fragments must be fully
  unrolled (`UNROLL`; otherwise the fragments spill and products run four
  times slower). Bind every argument of a kernel even when unused (Metal's
  validation requires it). Keep a kernel's threadgroup memory at most
  16 KB: shader validation doubles it and the limit is 32 KB.
  `fp contract(off)`: the CPU code never fuses a multiply and an add, so
  neither do the kernels.
- Every output file goes through `main.OutputFile` / `outfile.OutFile`:
  `create`, `errdefer out.abort()`, `finish`. Do not write outputs with a
  plain `createFile`, and keep `scripts/check_outputs.py` passing.

## Gotchas

- Zig pitfalls are listed in zchem's agent instructions (CLAUDE.md / AGENTS.md): unmanaged `ArrayList`,
  `std.Io`, `main(init: std.process.Init)`, `std.enums.values` instead of
  `std.meta.fields`.
- `@min`/`@max` with a small constant narrow the result type
  (`7 + @min(x, 6)` is a `u3` and overflows): cast first.
