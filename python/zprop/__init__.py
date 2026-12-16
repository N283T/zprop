from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
from numpy.typing import NDArray

from ._lib import LibZprop, get_lib

__all__ = ["Model", "ZpropError", "load", "train"]

_DEVICE_CODES: dict[str, int] = {
    "cpu": 0,
    "auto": 1,
    "gpu": 2,
    "cuda": 3,
    "mps": 4,
    "metal": 4,
}

_PRECISION_CODES: dict[str, int] = {
    "fp32": 0,
    "tf32": 1,
    "bf16": 2,
}


class ZpropError(RuntimeError):
    """Error raised by zprop native operations or CLI calls."""


def _last_error(lib: LibZprop) -> str:
    raw = lib.raw.zprop_last_error()
    return raw.decode("utf-8", errors="replace") if raw else "unknown error"


def _pack_smiles(smiles: Sequence[str]) -> tuple[bytes, int]:
    if not smiles:
        return b"", 0
    parts: list[bytes] = []
    for s in smiles:
        if "\x00" in s:
            raise ZpropError("SMILES string cannot contain NUL byte")
        parts.append(s.encode("utf-8"))
    return b"\x00".join(parts) + b"\x00", len(smiles)


def _find_cli() -> str:
    env_bin = os.environ.get("ZPROP_BIN")
    if env_bin:
        p = Path(env_bin)
        if not p.is_file():
            raise ZpropError(f"ZPROP_BIN points to missing file: {env_bin}")
        return str(p)

    here = Path(__file__).resolve().parent
    for parent in [here, *here.parents]:
        candidate = parent / "zig-out" / "bin" / "zprop"
        if candidate.is_file():
            return str(candidate)

    found = shutil.which("zprop")
    if found:
        return found

    raise ZpropError(
        "Could not locate `zprop` binary. Build it with `zig build -Doptimize=ReleaseFast` "
        "or set ZPROP_BIN=/path/to/zprop"
    )


class Model:
    """Resident Chemprop v2 / baby-chemeleon model for zero-copy NumPy inference."""

    def __init__(self, lib: LibZprop, handle: int) -> None:
        self._lib = lib
        self._handle: int | None = handle

    def _require_open(self) -> int:
        if self._handle is None:
            raise ZpropError("Model is closed")
        return self._handle

    def close(self) -> None:
        if self._handle is not None:
            self._lib.raw.zprop_model_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        if getattr(self, "_handle", None) is not None:
            self.close()

    def __enter__(self) -> Model:
        self._require_open()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def d_h(self) -> int:
        return int(self._lib.raw.zprop_model_d_h(self._require_open()))

    @property
    def depth(self) -> int:
        return int(self._lib.raw.zprop_model_depth(self._require_open()))

    @property
    def is_encoder_only(self) -> bool:
        return bool(self._lib.raw.zprop_model_is_encoder_only(self._require_open()))

    @property
    def n_tasks(self) -> int:
        return int(self._lib.raw.zprop_model_n_tasks(self._require_open()))

    @property
    def output_size(self) -> int:
        return int(self._lib.raw.zprop_model_output_size(self._require_open()))

    @property
    def mp_type(self) -> str:
        raw = self._lib.raw.zprop_model_mp_type(self._require_open())
        return raw.decode("utf-8") if raw else ""

    @property
    def agg_type(self) -> str:
        raw = self._lib.raw.zprop_model_agg_type(self._require_open())
        return raw.decode("utf-8") if raw else ""

    @property
    def device(self) -> str:
        raw = self._lib.raw.zprop_model_device_name(self._require_open())
        return raw.decode("utf-8") if raw else ""

    def encoding_size(self, ffn_block_index: int = -1) -> int:
        return int(self._lib.raw.zprop_model_encoding_size(self._require_open(), ffn_block_index))

    @overload
    def fingerprint(
        self,
        smiles: Sequence[str],
        *,
        ffn_block_index: int = -1,
        batch_size: int = 256,
        skip_invalid: bool = False,
        return_mask: Literal[False] = False,
    ) -> NDArray[np.float32]: ...

    @overload
    def fingerprint(
        self,
        smiles: Sequence[str],
        *,
        ffn_block_index: int = -1,
        batch_size: int = 256,
        skip_invalid: bool = False,
        return_mask: Literal[True],
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]: ...

    def fingerprint(
        self,
        smiles: Sequence[str],
        *,
        ffn_block_index: int = -1,
        batch_size: int = 256,
        skip_invalid: bool = False,
        return_mask: bool = False,
    ) -> NDArray[np.float32] | tuple[NDArray[np.float32], NDArray[np.bool_]]:
        h = self._require_open()
        if batch_size < 1:
            raise ZpropError("batch_size must be >= 1")
        if self.is_encoder_only and ffn_block_index > 0:
            raise ZpropError(
                "encoder-only checkpoint has no FFN blocks (ffn_block_index must be <= 0)"
            )
        width = self.encoding_size(ffn_block_index)
        n = len(smiles)
        out = np.empty((n, width), dtype=np.float32)
        mask = np.empty(n, dtype=np.bool_) if return_mask else None
        if n > 0:
            packed, _ = _pack_smiles(smiles)
            out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            mask_ptr = (
                mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                if mask is not None
                else None
            )
            rc = self._lib.raw.zprop_fingerprint(
                h,
                packed,
                len(packed),
                n,
                ffn_block_index,
                batch_size,
                int(skip_invalid),
                out_ptr,
                out.size,
                mask_ptr,
            )
            if rc != 0:
                raise ZpropError(_last_error(self._lib))
        if mask is not None:
            return out, mask
        return out

    @overload
    def predict(
        self,
        smiles: Sequence[str],
        *,
        batch_size: int = 256,
        skip_invalid: bool = False,
        return_mask: Literal[False] = False,
    ) -> NDArray[np.float32]: ...

    @overload
    def predict(
        self,
        smiles: Sequence[str],
        *,
        batch_size: int = 256,
        skip_invalid: bool = False,
        return_mask: Literal[True],
    ) -> tuple[NDArray[np.float32], NDArray[np.bool_]]: ...

    def predict(
        self,
        smiles: Sequence[str],
        *,
        batch_size: int = 256,
        skip_invalid: bool = False,
        return_mask: bool = False,
    ) -> NDArray[np.float32] | tuple[NDArray[np.float32], NDArray[np.bool_]]:
        h = self._require_open()
        if batch_size < 1:
            raise ZpropError("batch_size must be >= 1")
        if self.is_encoder_only:
            raise ZpropError("model is encoder-only; call fingerprint() instead of predict()")
        width = self.output_size
        n = len(smiles)
        out = np.empty((n, width), dtype=np.float32)
        mask = np.empty(n, dtype=np.bool_) if return_mask else None
        if n > 0:
            packed, _ = _pack_smiles(smiles)
            out_ptr = out.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            mask_ptr = (
                mask.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                if mask is not None
                else None
            )
            rc = self._lib.raw.zprop_predict(
                h,
                packed,
                len(packed),
                n,
                batch_size,
                int(skip_invalid),
                out_ptr,
                out.size,
                mask_ptr,
            )
            if rc != 0:
                raise ZpropError(_last_error(self._lib))
        if mask is not None:
            return out, mask
        return out


def load(
    path: str | os.PathLike[str],
    *,
    device: str = "auto",
    precision: str = "fp32",
    threads: int = 0,
    keep_h: bool = False,
    ignore_stereo: bool = False,
) -> Model:
    """Load a `.pt` / `.ckpt` Chemprop v2 or baby-chemeleon model into resident memory."""
    dev_code = _DEVICE_CODES.get(device.lower())
    if dev_code is None:
        raise ZpropError(f"unknown device {device!r} (expected cpu, auto, gpu, cuda, mps, metal)")
    prec_code = _PRECISION_CODES.get(precision.lower())
    if prec_code is None:
        raise ZpropError(f"unknown precision {precision!r} (expected fp32, tf32, bf16)")
    if threads < 0:
        raise ZpropError(f"threads must be >= 0 (got {threads})")

    lib = get_lib()
    p_bytes = os.fspath(path).encode("utf-8")
    handle = lib.raw.zprop_model_load(
        p_bytes, dev_code, prec_code, threads, int(keep_h), int(ignore_stereo)
    )
    if not handle:
        raise ZpropError(_last_error(lib))
    return Model(lib, handle)


def train(
    data_path: str | os.PathLike[str],
    output_dir: str | os.PathLike[str] | None = None,
    *,
    smiles_column: str | None = None,
    target_columns: Sequence[str] | None = None,
    task_type: str | None = None,
    mp_type: str | None = None,
    aggregation: str | None = None,
    activation: str | None = None,
    from_foundation: str | os.PathLike[str] | None = None,
    message_hidden_dim: int | None = None,
    depth: int | None = None,
    epochs: int | None = None,
    warmup_epochs: int | None = None,
    batch_size: int | None = None,
    pytorch_seed: int | None = None,
    accelerator: str = "auto",
    precision: str = "fp32",
    quiet: bool = False,
    extra_args: Sequence[str] = (),
) -> Path:
    """Run `zprop train` via CLI and return the output directory path."""
    cli_bin = _find_cli()
    cmd: list[str] = [cli_bin, "train", "-i", os.fspath(data_path)]
    out_path = Path(os.fspath(output_dir)) if output_dir is not None else None
    if out_path is not None:
        cmd += ["-o", str(out_path)]
    if smiles_column is not None:
        cmd += ["-s", smiles_column]
    if target_columns:
        cmd += ["--target-columns", *target_columns]
    if task_type is not None:
        cmd += ["--task-type", task_type]
    if mp_type is not None:
        cmd += ["--mp-type", mp_type]
    if aggregation is not None:
        cmd += ["--aggregation", aggregation]
    if activation is not None:
        cmd += ["--activation", activation]
    if from_foundation is not None:
        cmd += ["--from-foundation", os.fspath(from_foundation)]
    if message_hidden_dim is not None:
        cmd += ["--message-hidden-dim", str(message_hidden_dim)]
    if depth is not None:
        cmd += ["--depth", str(depth)]
    if epochs is not None:
        cmd += ["--epochs", str(epochs)]
    if warmup_epochs is not None:
        cmd += ["--warmup-epochs", str(warmup_epochs)]
    if batch_size is not None:
        cmd += ["-b", str(batch_size)]
    if pytorch_seed is not None:
        cmd += ["--pytorch-seed", str(pytorch_seed)]
    if accelerator != "auto":
        cmd += ["--accelerator", accelerator]
    if precision != "fp32":
        cmd += ["--precision", precision]
    if quiet:
        cmd.append("-q")
    cmd.extend(extra_args)

    res: subprocess.CompletedProcess[Any] = subprocess.run(
        cmd, capture_output=True, text=True, check=False
    )
    if res.returncode != 0:
        msg = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
        raise ZpropError(f"zprop train failed: {msg}")
    return out_path if out_path is not None else Path("chemprop_training")
