# Verification results and details

The commands and pass criteria are in CLAUDE.md ("Checks"). This file keeps
the expected numbers and the details behind them.

## Featurizers (`scripts/compare_featurizers.py`)

Every mode: no mismatch. The whole CCD (`../zchem/work/ccd_openeye.smi`)
adds metal complexes (dative bonds: `bond:bond_type` 12, `bond:ring` 9,
`bond_direction` 10, `bond:stereo` 1), 50 `rd_fail` (complexes RDKit
rejects) and 212 `both_fail`. `--keep-h` and `--ignore-stereo` change
nothing.

## Training (`scripts/compare_training.py`)

330 checks over 15 cases and 27 scaffold partitions.

- Exact: thread independence (all output files byte for byte, `-t 0`
  against `-t 1`), splits.json, initial weights, batch orders, learning
  rates, best epochs, scaffold partitions (astartes on RDKit 2025.9.1 in a
  child uv environment, real Murcko keys).
- Within tolerance: step losses, epoch losses and metrics, final weights,
  test predictions and metrics, against the larger of chemprop's own
  deviation with float64 matrix products and zprop's own deviation from a
  one-ulp start (times 3, plus small floors); see the script's docstring.
- `--message-bias --undirected` and some other combinations make both
  programs' runs bifurcate at rounding-level changes; the calibration runs
  show it.

## CPU track (`scripts/compare_exact.py`)

71 commands, every output file compared byte for byte.

## GPU tests (`tests/gpu.zig`)

One step's gradients against an f64 reference (24 configurations), several
training steps with Adam, clipping and batch norm (calibrated by a CPU run
started one ulp away), the clipped norm at gradient scales 1e-20 to 1e30
and non-finite, and `gpu_model` inference against `model.zig` (odd widths,
atom message passing, attentive, batch norm, molecules without bonds).
`train.zig` tests `evaluateGpu` against `evaluate`.
