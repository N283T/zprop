"""How ``zchemprop`` writes its output files (``src/outfile.zig``), case by
case, against a plain write to a regular file:

- ``-o /dev/stdout`` (into a pipe and into a regular file), ``/dev/null``,
  ``/dev/fd/1``, and a FIFO with a reader get the bytes directly;
- a symbolic link stays a link and its target gets the bytes;
- an existing file's mode (0600) is kept, a new file gets the mode of a
  plain create;
- a stale ``NAME.partial`` (read-only, or a directory) changes nothing;
- a failing run (an unreadable SMILES without ``--skip-invalid``, after the
  output was opened) leaves the old file and no temporary file;
- two concurrent runs to one path both succeed and leave one complete file;
- a writable file in a read-only directory is overwritten;
- ``train``'s files in an output directory whose ``best.pt`` is a link.

Usage::

    zig build -Doptimize=ReleaseFast
    uv run scripts/check_outputs.py [--zchemprop BIN]
"""

from __future__ import annotations

import argparse
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL = (
    Path.home() / "ghq/github.com/chemprop/chemprop/tests/data/example_model_v2_regression_mol.pt"
)
SMILES = ["CCO", "c1ccccc1O", "CC(=O)N[C@@H](C)C(=O)O", "C#N", "OB(O)c1ccc(F)cc1"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zchemprop", default=str(ROOT / "zig-out/bin/zchemprop"))
    args = ap.parse_args()
    z = args.zchemprop
    bad = 0

    def check(name: str, ok: bool, detail: str = "") -> None:
        nonlocal bad
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'} {name}" + (f": {detail}" if detail and not ok else ""))

    with tempfile.TemporaryDirectory() as d:
        w = Path(d)
        inp = w / "in.csv"
        inp.write_text("smiles\n" + "\n".join(SMILES) + "\n")
        bad_inp = w / "bad.csv"
        bad_inp.write_text("smiles\nCCO\nnot_a_smiles\n")

        def predict(out: str, input_path: Path = inp, **kw) -> subprocess.CompletedProcess:
            cmd = [z, "predict", "-i", str(input_path), "-o", out, "--model-paths", str(MODEL)]
            return subprocess.run(cmd, capture_output=True, **kw)

        ref = w / "ref.csv"
        r = predict(str(ref))
        assert r.returncode == 0, r.stderr
        expected = ref.read_bytes()

        def partials() -> list[str]:
            return sorted(p.name for p in w.rglob("*.partial"))

        # Devices and pipes.
        r = predict("/dev/stdout")
        check("-o /dev/stdout into a pipe", r.returncode == 0 and r.stdout == expected, r.stderr)
        with open(w / "redirected.csv", "wb") as f:
            r = subprocess.run(
                [z, "predict", "-i", str(inp), "-o", "/dev/stdout", "--model-paths", str(MODEL)],
                stdout=f,
                stderr=subprocess.PIPE,
            )
        check(
            "-o /dev/stdout into a regular file",
            r.returncode == 0 and (w / "redirected.csv").read_bytes() == expected,
            r.stderr.decode(),
        )
        r = predict("/dev/fd/1")
        check("-o /dev/fd/1", r.returncode == 0 and r.stdout == expected, r.stderr)
        r = predict("/dev/null")
        check("-o /dev/null", r.returncode == 0, r.stderr)
        fifo = w / "fifo"
        os.mkfifo(fifo)
        got: list[bytes] = []
        # A daemon reader: when the FIFO is replaced by a file, it never
        # gets data and must not keep the script alive.
        reader = threading.Thread(target=lambda: got.append(fifo.read_bytes()), daemon=True)
        reader.start()
        r = predict(str(fifo), timeout=120)
        reader.join(timeout=10)
        if reader.is_alive():
            with open(fifo, "wb"):  # unblock the reader
                pass
        check(
            "a FIFO with a reader",
            r.returncode == 0 and got == [expected] and stat.S_ISFIFO(os.lstat(fifo).st_mode),
            r.stderr,
        )

        # Links and modes.
        target = w / "target.csv"
        target.write_text("old")
        link = w / "link.csv"
        link.symlink_to(target)
        r = predict(str(link))
        check(
            "a symbolic link: still a link, target written",
            r.returncode == 0 and link.is_symlink() and target.read_bytes() == expected,
            r.stderr,
        )
        private = w / "private.csv"
        private.write_text("old")
        private.chmod(0o600)
        r = predict(str(private))
        check(
            "mode 0600 kept",
            r.returncode == 0
            and stat.S_IMODE(os.stat(private).st_mode) == 0o600
            and private.read_bytes() == expected,
            r.stderr,
        )
        new = w / "new.csv"
        plain = w / "plain.csv"
        plain.touch()  # the mode a plain create gives (umask)
        r = predict(str(new))
        check(
            "a new file gets a plain create's mode",
            r.returncode == 0
            and stat.S_IMODE(os.stat(new).st_mode) == stat.S_IMODE(os.stat(plain).st_mode),
        )

        # Stale temporary files.
        stale_out = w / "stale.csv"
        Path(str(stale_out) + ".partial").write_text("x")
        Path(str(stale_out) + ".partial").chmod(0o400)
        r = predict(str(stale_out))
        check(
            "a read-only NAME.partial present",
            r.returncode == 0 and stale_out.read_bytes() == expected,
            r.stderr,
        )
        stale2 = w / "stale2.csv"
        Path(str(stale2) + ".partial").mkdir()
        r = predict(str(stale2))
        check(
            "a directory NAME.partial present",
            r.returncode == 0 and stale2.read_bytes() == expected,
            r.stderr,
        )
        before = partials()

        # A failing run.
        keep = w / "keep.csv"
        keep.write_text("old")
        r = predict(str(keep), bad_inp)
        check(
            "a failing run: old file kept, no temporary file",
            r.returncode != 0 and keep.read_text() == "old" and partials() == before,
            r.stderr,
        )
        r = subprocess.run(
            [z, "train", "-i", str(bad_inp), "-o", str(w / "trainfail"), "-q", "--epochs", "3"],
            capture_output=True,
        )
        check("a failing train: no temporary file", r.returncode != 0 and partials() == before)

        # Concurrent runs.
        shared = w / "shared.csv"
        procs = [
            subprocess.Popen(
                [z, "predict", "-i", str(inp), "-o", str(shared), "--model-paths", str(MODEL)],
                stderr=subprocess.PIPE,
            )
            for _ in range(4)
        ]
        codes = [p.wait() for p in procs]
        check(
            "four concurrent runs to one path",
            codes == [0] * 4 and shared.read_bytes() == expected and partials() == before,
            str(codes),
        )

        # A writable file in a read-only directory.
        rod = w / "rodir"
        rod.mkdir()
        rof = rod / "out.csv"
        rof.write_text("old")
        rod.chmod(0o500)
        try:
            r = predict(str(rof))
            check(
                "a writable file in a read-only directory",
                r.returncode == 0 and rof.read_bytes() == expected,
                r.stderr,
            )
        finally:
            rod.chmod(0o700)

        # train: an output directory whose best.pt is a link.
        data = w / "train.csv"
        rows = [f"{s},{i * 0.5}" for i, s in enumerate(SMILES * 8)]
        data.write_text("smiles,y\n" + "\n".join(rows) + "\n")
        out = w / "trainout"
        (out / "model_0").mkdir(parents=True)
        elsewhere = w / "kept_best.pt"
        elsewhere.write_text("old")
        (out / "model_0/best.pt").symlink_to(elsewhere)
        r = subprocess.run(
            [
                z,
                "train",
                "-i",
                str(data),
                "-o",
                str(out),
                "-q",
                "--epochs",
                "3",
                "--pytorch-seed",
                "0",
            ],
            capture_output=True,
        )
        check(
            "train: best.pt link kept, target written",
            r.returncode == 0
            and (out / "model_0/best.pt").is_symlink()
            and elsewhere.read_bytes()[:2] == b"PK"
            and partials() == before,
            r.stderr.decode(),
        )
        shutil.rmtree(out)
    print("all checks passed" if bad == 0 else f"{bad} failures")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
