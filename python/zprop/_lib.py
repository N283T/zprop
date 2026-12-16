from __future__ import annotations

import ctypes
import ctypes.util
import os
import sys
from functools import lru_cache
from pathlib import Path


def _lib_filenames() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libzprop.dylib", "libzprop.so")
    return ("libzprop.so", "libzprop.dylib")


def find_library() -> str:
    env_path = os.environ.get("ZPROP_LIB")
    if env_path:
        p = Path(env_path)
        if not p.is_file():
            raise FileNotFoundError(f"ZPROP_LIB points to missing file: {env_path}")
        return str(p)

    names = _lib_filenames()
    pkg_dir = Path(__file__).resolve().parent
    for name in names:
        candidate = pkg_dir / name
        if candidate.is_file():
            return str(candidate)

    for parent in [pkg_dir, *pkg_dir.parents]:
        lib_dir = parent / "zig-out" / "lib"
        if lib_dir.is_dir():
            for name in names:
                candidate = lib_dir / name
                if candidate.is_file():
                    return str(candidate)

    found = ctypes.util.find_library("zprop")
    if found:
        return found

    raise RuntimeError(
        "Could not locate libzprop shared library. Build with `zig build -Doptimize=ReleaseFast` "
        "or set ZPROP_LIB=/path/to/libzprop.so"
    )


class LibZprop:
    def __init__(self, path: str) -> None:
        self.path = path
        lib = ctypes.CDLL(path)
        self.raw = lib

        c_float_p = ctypes.POINTER(ctypes.c_float)
        c_uint8_p = ctypes.POINTER(ctypes.c_uint8)

        lib.zprop_last_error.argtypes = []
        lib.zprop_last_error.restype = ctypes.c_char_p

        lib.zprop_model_load.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
        ]
        lib.zprop_model_load.restype = ctypes.c_void_p

        lib.zprop_model_free.argtypes = [ctypes.c_void_p]
        lib.zprop_model_free.restype = None

        lib.zprop_model_d_h.argtypes = [ctypes.c_void_p]
        lib.zprop_model_d_h.restype = ctypes.c_size_t

        lib.zprop_model_depth.argtypes = [ctypes.c_void_p]
        lib.zprop_model_depth.restype = ctypes.c_size_t

        lib.zprop_model_is_encoder_only.argtypes = [ctypes.c_void_p]
        lib.zprop_model_is_encoder_only.restype = ctypes.c_int

        lib.zprop_model_n_tasks.argtypes = [ctypes.c_void_p]
        lib.zprop_model_n_tasks.restype = ctypes.c_size_t

        lib.zprop_model_output_size.argtypes = [ctypes.c_void_p]
        lib.zprop_model_output_size.restype = ctypes.c_size_t

        lib.zprop_model_encoding_size.argtypes = [ctypes.c_void_p, ctypes.c_int64]
        lib.zprop_model_encoding_size.restype = ctypes.c_size_t

        lib.zprop_model_mp_type.argtypes = [ctypes.c_void_p]
        lib.zprop_model_mp_type.restype = ctypes.c_char_p

        lib.zprop_model_agg_type.argtypes = [ctypes.c_void_p]
        lib.zprop_model_agg_type.restype = ctypes.c_char_p

        lib.zprop_model_device_name.argtypes = [ctypes.c_void_p]
        lib.zprop_model_device_name.restype = ctypes.c_char_p

        lib.zprop_fingerprint.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int64,
            ctypes.c_size_t,
            ctypes.c_int,
            c_float_p,
            ctypes.c_size_t,
            c_uint8_p,
        ]
        lib.zprop_fingerprint.restype = ctypes.c_int

        lib.zprop_predict.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_int,
            c_float_p,
            ctypes.c_size_t,
            c_uint8_p,
        ]
        lib.zprop_predict.restype = ctypes.c_int


@lru_cache(maxsize=1)
def get_lib() -> LibZprop:
    return LibZprop(find_library())
