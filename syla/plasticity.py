"""Phase 3: Differentiable organic sub-cell pool, soft-attention, and Hebbian synapses."""

from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class OrganicPlasticity(nn.Module):
    """Pre-allocated K sub-cell slots with scaled soft-attention and soft-pruned Hebbian weights."""

    def __init__(
        self,
        channels: int = 1,
        grid_size: int = 16,
        num_slots: int = 8,
        d_sub: int = 32,
        theta_thresh_min: float = 0.5,
        theta_thresh_max: float = 1.5,
        hebbian_eta: float = 0.05,
        hebbian_gamma: float = 0.85,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.grid_size = grid_size
        self.num_slots = num_slots
        self.d_sub = d_sub
        self.d_flat = channels * grid_size * grid_size
        self.hebbian_eta = hebbian_eta
        self.hebbian_gamma = hebbian_gamma

        # Spatial prior masks M_k in R^{16x16}, broadcast across C channels; initialized with diverse spatial centers
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, grid_size),
            torch.linspace(-1.0, 1.0, grid_size),
            indexing="ij",
        )
        priors = []
        for k in range(num_slots):
            angle = 2.0 * math.pi * k / max(1, num_slots)
            cy = 0.55 * math.sin(angle)
            cx = 0.55 * math.cos(angle)
            bump = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / 0.45)
            priors.append(bump)
        prior_stack = torch.stack(priors, dim=0).unsqueeze(1)  # [K, 1, 16, 16]
        # Store raw logits and map through sigmoid/softplus so M_k > 0
        self.M_raw = nn.Parameter(torch.log(prior_stack.clamp(min=1e-3)))

        # Differentiable activation thresholds initialized across [theta_thresh_min, theta_thresh_max]
        thresh_init = torch.linspace(theta_thresh_min, theta_thresh_max, num_slots)
        self.theta_thresh = nn.Parameter(thresh_init)

        # Sub-cell pre-projection & base synaptic weights
        scale_sub = 1.0 / math.sqrt(self.d_flat)
        self.W_sub = nn.Parameter(torch.randn(num_slots, self.d_flat, d_sub) * scale_sub)
        self.b_sub = nn.Parameter(torch.zeros(num_slots, d_sub))

        self.W_base = nn.Parameter(torch.randn(num_slots, d_sub, self.d_flat) * scale_sub)
        self.b_eff = nn.Parameter(torch.zeros(num_slots, d_sub))

    @property
    def spatial_masks(self) -> torch.Tensor:
        return F.softplus(self.M_raw)

    def init_hebbian_state(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Allocate zeroed fast-weight trace H_0 of shape [B, K, D_sub, D_flat]."""
        return torch.zeros(
            (batch_size, self.num_slots, self.d_sub, self.d_flat),
            device=device,
            dtype=dtype,
        )

    @torch.no_grad()
    def calibrate_thresholds(self, A_sample: torch.Tensor, quantile: float = 0.70) -> None:
        """Calibrate theta_thresh from observed weighted_A distribution across slots."""
        B = A_sample.shape[0]
        M_k = self.spatial_masks
        attn_logits = (A_sample.unsqueeze(1) * M_k.unsqueeze(0)).reshape(B, self.num_slots, self.d_flat)
        pi_k = F.softmax(attn_logits, dim=-1)
        weighted_A = (pi_k * A_sample.reshape(B, 1, self.d_flat)).sum(dim=-1)  # [B, K]

        q_low = float(torch.quantile(weighted_A.flatten(), max(0.15, quantile - 0.35)).item())
        q_high = float(torch.quantile(weighted_A.flatten(), min(0.95, quantile + 0.15)).item())
        if q_high <= q_low + 1e-4:
            q_high = q_low + 0.1
        spread = torch.linspace(q_low, q_high, self.num_slots, device=self.theta_thresh.device)
        self.theta_thresh.copy_(spread.clamp(min=0.05))

    def step(
        self,
        S_t: torch.Tensor,
        A_t: torch.Tensor,
        H_prev: torch.Tensor,
        tau_loc: float = 1.0,
        beta_gate: float = 5.0,
        lambda_prune: float = 1e-3,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Run one differentiable sub-cell recruitment and Hebbian projection step."""
        B = S_t.shape[0]
        M_k = self.spatial_masks  # [K, 1, 16, 16]

        # Broadcast M_k across channels C -> [B, K, C, 16, 16] -> [B, K, D_flat]
        attn_logits = (A_t.unsqueeze(1) * M_k.unsqueeze(0)).reshape(B, self.num_slots, self.d_flat)
        pi_k = F.softmax(attn_logits / max(tau_loc, 1e-3), dim=-1)  # [B, K, D_flat]

        S_flat = S_t.reshape(B, 1, self.d_flat)
        A_flat = A_t.reshape(B, 1, self.d_flat)

        # Peak-normalized attention keeps z_k bounded in [0, S_flat] for any C and tau_loc
        pi_scale = pi_k / (pi_k.max(dim=-1, keepdim=True).values + 1e-8)
        z_k = pi_scale * S_flat  # [B, K, D_flat]

        # Differentiable threshold gate g_k in [0, 1]
        weighted_A = (pi_k * A_flat).sum(dim=-1)  # [B, K]
        g_k = torch.sigmoid(beta_gate * (weighted_A - self.theta_thresh.unsqueeze(0)))  # [B, K]

        # Pre-projection u_k and per-sample Hebbian outer product
        u_k = torch.tanh(torch.einsum("bkd,kds->bks", z_k, self.W_sub) + self.b_sub.unsqueeze(0))
        A_vec = A_t.reshape(B, self.d_flat)
        hebb_outer = torch.einsum("bks,bd->bksd", u_k, A_vec)
        H_next = self.hebbian_gamma * H_prev + self.hebbian_eta * hebb_outer

        W_dyn = self.W_base.unsqueeze(0) + H_next  # [B, K, D_sub, D_flat]

        # Differentiable soft-thresholding (soft-pruning)
        W_eff = torch.sign(W_dyn) * F.relu(W_dyn.abs() - lambda_prune)

        # Direct effective projection so W_base receives non-zero gradients from step 1
        proj = torch.einsum("bkd,bksd->bks", z_k, W_eff) + self.b_eff.unsqueeze(0)
        h_k = g_k.unsqueeze(-1) * torch.tanh(proj)  # [B, K, D_sub]

        # Spatial attention map aggregated over channels for telemetry [B, K, 16, 16]
        pi_spatial = pi_k.reshape(B, self.num_slots, self.channels, self.grid_size, self.grid_size).sum(dim=2)
        synapse_norm_map = (
            W_eff.reshape(B, self.num_slots, self.d_sub, self.channels, self.grid_size, self.grid_size)
            .pow(2)
            .sum(dim=(2, 3))
            .sqrt()
        )

        aux = {
            "g_k": g_k,
            "pi_spatial": pi_spatial,
            "W_eff": W_eff,
            "synapse_norm_map": synapse_norm_map,
        }
        return h_k, H_next, aux
