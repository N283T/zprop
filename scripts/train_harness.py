"""Run `chemprop train` in-process with instrumentation (the oracle of
compare_training.py).

    train_harness.py TRACE.json [--f64-linear] [--perturb all|KEY:INDEX]
                     [--perturb-seed N] -- CHEMPROP ARGS

Records, per model: the initial state dict (``model_J/init_state.pt`` in the
output directory), the learning rate, loss and batch size of every optimizer
step and the logged metrics of every epoch; and the train sampler's order at
every ``__iter__`` (once per epoch, models in turn), into TRACE.json.

``--f64-linear`` evaluates every ``nn.Linear`` (forward and, through
autograd, backward) in float64 and rounds the result back to float32: the
difference to a normal run is chemprop's own float32 rounding in its matrix
products, the yardstick of compare_training.py's tolerances.

``--perturb`` moves chemprop's initial weights before the first step: ``all``
moves every float parameter by one ulp up or down (random signs, seeded),
``KEY:INDEX`` one element of one tensor by one ulp up. This measures how much
chemprop's own training moves when its starting point changes at the level of
float32 rounding, which is what the tolerances of the comparison are derived
from.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import lightning.pytorch as pl
import numpy as np
import torch
from chemprop.data import samplers

TRACE: dict = {"models": [], "orders": []}
STATE: dict = {"perturb": None, "perturb_seed": 0, "model": -1}

_orig_step = torch.optim.Adam.step


def _step(self, *a, **k):
    TRACE["models"][-1]["lr"].append(self.param_groups[0]["lr"])
    return _orig_step(self, *a, **k)


torch.optim.Adam.step = _step

_orig_iter = samplers.SeededSampler.__iter__


def _iter(self):
    _orig_iter(self)
    TRACE["orders"].append([int(i) for i in self.idxs])
    return iter(self.idxs)


samplers.SeededSampler.__iter__ = _iter


def perturb(module: torch.nn.Module) -> None:
    spec = STATE["perturb"]
    if spec is None:
        return
    with torch.no_grad():
        if spec == "all":
            rng = np.random.default_rng(STATE["perturb_seed"] + STATE["model"])
            for _, p in sorted(module.named_parameters()):
                x = p.detach().numpy()
                up = rng.random(x.shape) < 0.5
                moved = np.where(
                    up,
                    np.nextafter(x, np.float32(np.inf)),
                    np.nextafter(x, np.float32(-np.inf)),
                )
                p.copy_(torch.from_numpy(moved.astype(np.float32)))
        else:
            key, index = spec.rsplit(":", 1)
            p = dict(module.named_parameters())[key]
            flat = p.detach().view(-1)
            i = int(index)
            flat[i] = float(np.nextafter(np.float32(flat[i].item()), np.float32(np.inf)))


class Spy(pl.Callback):
    def on_train_start(self, trainer, pl_module):
        STATE["model"] += 1
        TRACE["models"].append({"lr": [], "loss": [], "size": [], "epochs": []})
        perturb(pl_module)
        out = Path(trainer.logger.save_dir)
        torch.save(
            {k: v.clone() for k, v in pl_module.state_dict().items()},
            out / "init_state.pt",
        )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        m = TRACE["models"][-1]
        m["loss"].append(float(outputs["loss"]))
        m["size"].append(len(batch[0]))

    def on_train_epoch_end(self, trainer, pl_module):
        TRACE["models"][-1]["epochs"].append(
            {k: float(v) for k, v in trainer.callback_metrics.items()}
            | {"epoch": trainer.current_epoch}
        )


_OrigTrainer = pl.Trainer


class SpyTrainer(_OrigTrainer):
    def __init__(self, *a, **k):
        if k.get("max_epochs") is not None:
            k["callbacks"] = [Spy(), *(k.get("callbacks") or [])]
        super().__init__(*a, **k)


pl.Trainer = SpyTrainer  # ty: ignore[invalid-assignment]


def main() -> None:
    argv = sys.argv[1:]
    if "--" not in argv:
        sys.exit(__doc__)
    split = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--perturb")
    ap.add_argument("--perturb-seed", type=int, default=0)
    ap.add_argument("--f64-linear", action="store_true")
    args = ap.parse_args(argv[:split])
    if args.f64_linear:
        linear = torch.nn.functional.linear

        def linear64(x, w, b=None):
            b64 = None if b is None else b.double()
            return linear(x.double(), w.double(), b64).float()

        torch.nn.functional.linear = linear64  # ty: ignore[invalid-assignment]
    STATE["perturb"] = args.perturb
    STATE["perturb_seed"] = args.perturb_seed
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.argv = ["chemprop", "train", *argv[split + 1 :]]
    from chemprop.cli.main import main as chemprop_main

    try:
        chemprop_main()
    finally:
        with open(args.trace, "w") as f:
            json.dump(TRACE, f)


if __name__ == "__main__":
    main()
