"""Unit tests for SparseSensoryEncoder, SYLALiquidModel, and DebugMonitor fail-fast."""

import tempfile
import unittest
from pathlib import Path

import torch

from syla.config import ExperimentConfig
from syla.debug_utils import DebugMonitor, inspect_npz_ascii
from syla.model import SYLALiquidModel, SparseSensoryEncoder


class TestEncoderAndDebug(unittest.TestCase):
    def test_topk_ste_sparsity_and_gradients(self) -> None:
        enc = SparseSensoryEncoder(input_dim=16, channels=4, grid_size=16, sparsity_ratio=0.15)
        x = torch.randn(4, 16)
        P_t, U_t, p_prob = enc(x)

        self.assertTrue(((P_t >= 0.0) & (P_t <= 1.0)).all())
        self.assertTrue(((U_t >= -1.0) & (U_t <= 1.0)).all())
        active_frac = float((P_t > 0.0).float().mean().item())
        self.assertLessEqual(active_frac, 0.15 + 1e-6)

        loss = (P_t * U_t).pow(2).sum() + 0.01 * p_prob.mean()
        loss.backward()
        for name, param in enc.named_parameters():
            self.assertIsNotNone(param.grad, f"Missing grad in encoder.{name}")
            self.assertGreater(float(param.grad.abs().sum().item()), 0.0, f"Zero grad in encoder.{name}")

    def test_end_to_end_cpu_smoke_and_debug_crash_dump(self) -> None:
        cfg = ExperimentConfig.from_profile("cpu_smoke", debug=True, debug_level="basic")
        model = SYLALiquidModel(cfg)
        x_seq = torch.randn(2, cfg.seq_len, cfg.input_dim)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mon = DebugMonitor(run_dir=tmp_path, level="basic", sparsity_limit=cfg.sparsity_ratio)
            logits, metrics = model(x_seq, monitor=mon)
            self.assertEqual(logits.shape, (2, cfg.num_classes))
            (logits.pow(2).mean() + cfg.lambda_sparse * metrics["sparse_loss"]).backward()
            audit = mon.audit_gradients(model, print_table=False)
            self.assertFalse(audit["has_issues"], f"Gradient issues: {audit['dead_params']} {audit['nan_params']}")

            # Verify fail-fast crash dump on NaN injection
            bad_S = torch.zeros(2, cfg.channels, 16, 16)
            bad_S[0, 0, 3, 3] = float("nan")
            with self.assertRaises(RuntimeError):
                mon.check_step(7, bad_S, phase="unit_test_nan")
            dump_file = tmp_path / "crash_dump_t7.npz"
            self.assertTrue(dump_file.exists())

            ascii_out = inspect_npz_ascii(dump_file, t=0, channel=0, field="S_t")
            self.assertIn("Inspect crash_dump_t7.npz", ascii_out)
            mon.close()


if __name__ == "__main__":
    unittest.main()
