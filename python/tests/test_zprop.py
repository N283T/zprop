from __future__ import annotations

import csv
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import zprop

REPO_ROOT = Path(__file__).resolve().parents[2]
ZPROP_BIN = str(REPO_ROOT / "zig-out" / "bin" / "zprop")
SMILES = [
    "CCO",
    "c1ccccc1O",
    "[Na+]",
    "C",
    "CC(=O)N[C@@H](C)C(=O)O",
    "C#N",
    "OB(O)c1ccc(F)cc1",
    "c1ccc2ccccc2c1",
]
REAL_CKPTS = [
    (
        "jkpna512",
        Path(
            "/home/nagaet/ghq/github.com/N283T/baby-chemeleon/runs/distill-omni-v3-jkpna512-s2026/export/mp.pt"
        ),
        512,
        "jk_dmpnn",
        "pna_log",
    ),
    (
        "curated5_1024",
        Path(
            "/home/nagaet/ghq/github.com/N283T/baby-chemeleon/runs/exp_niche_and_featcal/Curated5_TA_0.20/mp.pt"
        ),
        1024,
        "jk_dmpnn",
        "pna_dual_smooth",
    ),
    (
        "chemeleon_2048",
        Path("/home/nagaet/ghq/github.com/N283T/baby-chemeleon/data/benchmarks/chemeleon_mp.pt"),
        2048,
        "dmpnn",
        "mean",
    ),
]


class TestZpropPythonAPI(unittest.TestCase):
    def test_real_checkpoints_match_cli_and_pytorch(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            in_csv = td_path / "mols.csv"
            with open(in_csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["smiles"])
                for s in SMILES:
                    w.writerow([s])

            for name, ckpt, expected_dh, expected_mp, expected_agg in REAL_CKPTS:
                if not ckpt.is_file():
                    continue
                with zprop.load(ckpt, device="cpu") as m_cpu:
                    self.assertEqual(m_cpu.device, "cpu")
                    self.assertEqual(m_cpu.d_h, expected_dh)
                    self.assertEqual(m_cpu.mp_type, expected_mp)
                    self.assertEqual(m_cpu.agg_type, expected_agg)
                    self.assertTrue(m_cpu.is_encoder_only)
                    self.assertEqual(m_cpu.encoding_size(-1), expected_dh)
                    self.assertEqual(m_cpu.encoding_size(0), expected_dh)

                    fp_cpu = m_cpu.fingerprint(SMILES, batch_size=3)
                    self.assertEqual(fp_cpu.dtype, np.float32)
                    self.assertEqual(fp_cpu.shape, (len(SMILES), expected_dh))

                    # Empty list & single-SMILES edge cases
                    empty = m_cpu.fingerprint([])
                    self.assertEqual(empty.shape, (0, expected_dh))
                    single = m_cpu.fingerprint([SMILES[0]])
                    self.assertEqual(single.shape, (1, expected_dh))
                    np.testing.assert_array_equal(single[0], fp_cpu[0])

                    # Exact bit-match against CLI .npy
                    cli_npy = td_path / f"{name}_cpu.npy"
                    subprocess.run(
                        [
                            ZPROP_BIN,
                            "fingerprint",
                            "-i",
                            str(in_csv),
                            "-o",
                            str(cli_npy),
                            "--model-paths",
                            str(ckpt),
                            "--accelerator",
                            "cpu",
                            "-b",
                            "3",
                        ],
                        check=True,
                        capture_output=True,
                    )
                    np.testing.assert_array_equal(fp_cpu, np.load(cli_npy))

                # Auto / CUDA checks (fp32, tf32, bf16)
                with zprop.load(ckpt, device="auto", precision="fp32") as m_auto:
                    auto_dev = m_auto.device
                    fp_auto = m_auto.fingerprint(SMILES, batch_size=3)
                    self.assertEqual(fp_auto.shape, (len(SMILES), expected_dh))
                    self.assertLessEqual(float(np.abs(fp_auto - fp_cpu).max()), 1e-4)

                if auto_dev == "cuda":
                    for prec in ("fp32", "tf32", "bf16"):
                        with zprop.load(ckpt, device="cuda", precision=prec) as m_cuda:
                            self.assertEqual(m_cuda.device, "cuda")
                            fp_c = m_cuda.fingerprint(SMILES, batch_size=3)
                            cli_c = td_path / f"{name}_{prec}.npy"
                            subprocess.run(
                                [
                                    ZPROP_BIN,
                                    "fingerprint",
                                    "-i",
                                    str(in_csv),
                                    "-o",
                                    str(cli_c),
                                    "--model-paths",
                                    str(ckpt),
                                    "--accelerator",
                                    "cuda",
                                    "--precision",
                                    prec,
                                    "-b",
                                    "3",
                                ],
                                check=True,
                                capture_output=True,
                            )
                            np.testing.assert_array_equal(fp_c, np.load(cli_c))

        # Differential check vs PyTorch baby-chemeleon on first real checkpoint
        jkpna_path = REAL_CKPTS[0][1]
        bc_src = Path("/home/nagaet/ghq/github.com/N283T/baby-chemeleon/src")
        if jkpna_path.is_file() and bc_src.is_dir():
            import torch

            sys.path.insert(0, str(bc_src))
            from baby_chemeleon.arch import load_arch_checkpoint  # ty: ignore[import-not-found]
            from chemprop import featurizers
            from chemprop.data import BatchMolGraph, MoleculeDatapoint, MoleculeDataset

            ckpt_obj = torch.load(jkpna_path, map_location="cpu", weights_only=False)
            loaded = load_arch_checkpoint(ckpt_obj)
            assert loaded is not None
            mp, agg = loaded
            mp.eval()
            agg.eval()
            ds = MoleculeDataset(
                [MoleculeDatapoint.from_smi(s) for s in SMILES],  # ty: ignore[invalid-argument-type]
                featurizers.SimpleMoleculeMolGraphFeaturizer(),
            )
            bmg = BatchMolGraph([dp.mg for dp in ds])
            with torch.no_grad():
                pt_fp = agg(mp(bmg), bmg.batch).cpu().numpy()

            with zprop.load(jkpna_path, device="auto", precision="fp32") as m:
                zp_fp = m.fingerprint(SMILES, batch_size=5)
            self.assertLessEqual(float(np.abs(zp_fp - pt_fp).max()), 1e-4)

    def test_error_handling_and_edge_cases(self) -> None:
        ckpt = REAL_CKPTS[0][1]
        if not ckpt.is_file():
            self.skipTest("jkpna512 checkpoint missing")

        with self.assertRaises(zprop.ZpropError):
            zprop.load(ckpt, device="cpu", precision="bf16")

        with zprop.load(ckpt, device="cpu") as m:
            with self.assertRaises(zprop.ZpropError):
                m.predict(SMILES)
            with self.assertRaises(zprop.ZpropError):
                m.fingerprint(SMILES, ffn_block_index=1)
            with self.assertRaises(zprop.ZpropError):
                m.fingerprint(["CC\x00O"])
            with self.assertRaises(zprop.ZpropError):
                m.fingerprint(["CCO", "bad_smiles_!!!"])

            arr, mask = m.fingerprint(
                ["CCO", "bad_smiles_!!!", "c1ccccc1"], skip_invalid=True, return_mask=True
            )
            self.assertEqual(arr.shape, (3, 512))
            self.assertEqual(mask.tolist(), [True, False, True])
            self.assertTrue(np.all(np.isfinite(arr[0])))
            self.assertTrue(np.all(np.isnan(arr[1])))
            self.assertTrue(np.all(np.isfinite(arr[2])))

        # Double close is safe; use-after-close raises ZpropError
        m.close()
        with self.assertRaises(zprop.ZpropError):
            m.fingerprint(["CCO"])

    def test_train_and_reload_predict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            train_csv = td_path / "train.csv"
            with open(train_csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["smiles", "y"])
                for i, s in enumerate(SMILES * 3):
                    w.writerow([s, f"{math.sin(i):.4f}"])

            out_dir = td_path / "run"
            zprop.train(
                train_csv,
                out_dir,
                mp_type="modern_dmpnn",
                aggregation="pna_dual_balanced",
                activation="SILU",
                message_hidden_dim=32,
                depth=3,
                epochs=2,
                warmup_epochs=1,
                batch_size=8,
                pytorch_seed=11,
                accelerator="auto",
                quiet=True,
            )
            best_pt = out_dir / "model_0" / "best.pt"
            self.assertTrue(best_pt.is_file())

            with zprop.load(best_pt, device="cpu") as m:
                self.assertFalse(m.is_encoder_only)
                self.assertEqual(m.mp_type, "modern_dmpnn")
                self.assertEqual(m.agg_type, "pna_dual_balanced")
                self.assertEqual(m.output_size, 1)

                preds, mask = m.predict(SMILES, skip_invalid=True, return_mask=True)
                self.assertEqual(preds.shape, (len(SMILES), 1))
                self.assertTrue(np.all(mask))
                self.assertTrue(np.all(np.isfinite(preds)))

                fp0 = m.fingerprint(SMILES, ffn_block_index=0)
                fp_last = m.fingerprint(SMILES, ffn_block_index=-1)
                self.assertEqual(fp0.shape, (len(SMILES), 32))
                self.assertEqual(fp_last.shape[0], len(SMILES))

                npy_out = td_path / "best_fp0.npy"
                in_csv = td_path / "mols.csv"
                with open(in_csv, "w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["smiles"])
                    for s in SMILES:
                        w.writerow([s])
                subprocess.run(
                    [
                        ZPROP_BIN,
                        "fingerprint",
                        "-i",
                        str(in_csv),
                        "-o",
                        str(npy_out),
                        "--model-paths",
                        str(best_pt),
                        "--ffn-block-index",
                        "0",
                        "--accelerator",
                        "cpu",
                    ],
                    check=True,
                    capture_output=True,
                )
                np.testing.assert_array_equal(fp0, np.load(npy_out))


if __name__ == "__main__":
    unittest.main()
