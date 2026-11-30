"""Unit tests for Phase 1 wave physics and Phase 2 Gates 1 & 2."""

import unittest

import torch

from syla.config import ExperimentConfig
from syla.eval_gates import run_gate1, run_gate2, run_gate3
from syla.liquid_core import LiquidWaveCore


class TestLiquidCore(unittest.TestCase):
    def test_cfl_bound_always_below_half(self) -> None:
        core = LiquidWaveCore(channels=1, theta_c_init=25.0)
        c_sq = float((core.wave_speed ** 2).item())
        self.assertLess(c_sq, 0.5)

    def test_reflective_boundary_stability_without_damping(self) -> None:
        core = LiquidWaveCore(channels=1, gamma_on_min=1.0, gamma_on_range=0.0, gamma_off=1.0)
        S_t, S_prev, A_t = core.init_state(2, torch.device("cpu"))
        S_t[:, :, 8, 8] = 1.0
        P_on = torch.ones_like(S_t)
        U_zero = torch.zeros_like(S_t)
        # Turn off injection (alpha -> 0) by setting P=1 with U=S_t? No, use alpha=0 via P=0 when gamma_off=1.0
        P_zero = torch.zeros_like(S_t)
        for _ in range(40):
            S_next, A_next, _ = core.step(S_t, S_prev, A_t, P_zero, U_zero)
            S_prev, S_t, A_t = S_t, S_next, A_next
        self.assertTrue(torch.isfinite(S_t).all())
        self.assertLess(float(S_t.abs().max().item()), 5.0)

    def test_gate1_and_gate2_pass_on_cpu(self) -> None:
        cfg = ExperimentConfig.from_profile("cpu_smoke", channels=1)
        core = LiquidWaveCore(channels=cfg.channels)
        g1 = run_gate1(core, cfg, torch.device("cpu"))
        self.assertTrue(g1["finite_ok"])
        self.assertTrue(g1["energy_in_range"], f"Gate1 energy out of range: {g1}")
        self.assertTrue(g1["kill_switch_ok"], f"Gate1 kill switch failed: max|S_60|={g1['final_max_abs']}")
        self.assertTrue(g1["passed"])

        g2 = run_gate2(core, cfg, torch.device("cpu"))
        self.assertTrue(g2["passed"], f"Gate2 failed: {g2}")

    def test_gate3_passes_with_heldout_split(self) -> None:
        cfg = ExperimentConfig.from_profile("cpu_smoke", channels=4, gate3_samples=128, gate3_epochs=100)
        core = LiquidWaveCore(channels=cfg.channels)
        g3 = run_gate3(core, cfg, torch.device("cpu"))
        self.assertGreaterEqual(g3["eff_rank"], 12.0)
        self.assertGreater(g3["val_acc"], 0.90)
        self.assertTrue(g3["passed"])


if __name__ == "__main__":
    unittest.main()
