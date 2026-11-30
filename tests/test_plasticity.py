"""Unit tests for Phase 3 Organic Plasticity (multi-channel shapes & gradient flow)."""

import unittest

import torch

from syla.liquid_core import LiquidWaveCore
from syla.plasticity import OrganicPlasticity


class TestOrganicPlasticity(unittest.TestCase):
    def test_shapes_for_c1_and_c4(self) -> None:
        for C in (1, 4):
            plast = OrganicPlasticity(channels=C, grid_size=16, num_slots=6, d_sub=16)
            B = 3
            S_t = torch.randn(B, C, 16, 16)
            A_t = torch.rand(B, C, 16, 16) + 0.1
            H_t = plast.init_hebbian_state(B, torch.device("cpu"))
            h_k, H_next, aux = plast.step(S_t, A_t, H_t, tau_loc=0.8, beta_gate=5.0, lambda_prune=1e-3)

            self.assertEqual(h_k.shape, (B, 6, 16))
            self.assertEqual(H_next.shape, (B, 6, 16, C * 256))
            self.assertEqual(aux["W_eff"].shape, (B, 6, 16, C * 256))
            self.assertTrue(((aux["g_k"] >= 0.0) & (aux["g_k"] <= 1.0)).all())

    def test_gradient_flow_all_parameters_non_zero(self) -> None:
        core = LiquidWaveCore(channels=2)
        plast = OrganicPlasticity(channels=2, num_slots=4, d_sub=8)
        B = 2
        S_t, S_prev, A_t = core.init_state(B, torch.device("cpu"))
        H_t = plast.init_hebbian_state(B, torch.device("cpu"))

        P_t = torch.full((B, 2, 16, 16), 0.25)
        U_t = torch.randn(B, 2, 16, 16).clamp(-1.0, 1.0)

        h_sum = 0.0
        for _ in range(4):
            S_next, A_next, _ = core.step(S_t, S_prev, A_t, P_t, U_t)
            h_k, H_next, _ = plast.step(S_next, A_next, H_t, tau_loc=1.0, beta_gate=5.0, lambda_prune=1e-3)
            S_prev, S_t, A_t, H_t = S_t, S_next, A_next, H_next
            h_sum = h_sum + h_k.pow(2).mean()

        (h_sum + S_t.pow(2).mean()).backward()

        for name, param in list(core.named_parameters()) + list(plast.named_parameters()):
            self.assertIsNotNone(param.grad, f"Gradient is None for {name}")
            self.assertTrue(torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}")
            self.assertGreater(float(param.grad.abs().sum().item()), 0.0, f"Zero gradient for {name}")


if __name__ == "__main__":
    unittest.main()
