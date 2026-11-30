"""Phase 1: CFL-safe 2nd-order discrete wave physics with Kill-Switch damping."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .debug_utils import DebugMonitor


class LiquidWaveCore(nn.Module):
    """2D 16x16 multi-channel discrete wave reservoir with Kill-Switch damping."""

    def __init__(
        self,
        channels: int = 1,
        grid_size: int = 16,
        c_max: float = 0.65,
        theta_c_init: float = 1.0,
        gamma_on_min: float = 0.80,
        gamma_on_range: float = 0.19,
        theta_gamma_init: float = 1.5,
        gamma_off: float = 0.50,
        alpha_init: float = 0.85,
        learnable_alpha: bool = True,
        gamma_a: float = 0.90,
        warmup_steps: int = 10,
        idle_sparsity: float = 0.05,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.grid_size = grid_size
        self.c_max = c_max
        self.gamma_on_min = gamma_on_min
        self.gamma_on_range = gamma_on_range
        self.gamma_off = gamma_off
        self.gamma_a = gamma_a
        self.warmup_steps = warmup_steps
        self.idle_sparsity = idle_sparsity

        # Learnable physics parameters
        self.theta_c = nn.Parameter(torch.tensor(float(theta_c_init)))
        self.theta_gamma = nn.Parameter(torch.tensor(float(theta_gamma_init)))
        alpha_clamped = min(max(alpha_init, 1e-3), 1.0 - 1e-3)
        alpha_logit = math.log(alpha_clamped / (1.0 - alpha_clamped))
        if learnable_alpha:
            self.theta_alpha = nn.Parameter(torch.tensor(alpha_logit))
        else:
            self.register_buffer("theta_alpha", torch.tensor(alpha_logit))

        # Fixed 5-point discrete Laplacian kernel per channel (groups=C)
        kernel = torch.tensor(
            [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
            dtype=torch.float32,
        )
        self.register_buffer("laplacian_kernel", kernel.view(1, 1, 3, 3).repeat(channels, 1, 1, 1))

    @property
    def wave_speed(self) -> torch.Tensor:
        return self.c_max * torch.sigmoid(self.theta_c)

    @property
    def gamma_on(self) -> torch.Tensor:
        return self.gamma_on_min + self.gamma_on_range * torch.sigmoid(self.theta_gamma)

    @property
    def alpha(self) -> torch.Tensor:
        return torch.sigmoid(self.theta_alpha)

    def laplacian(self, S_t: torch.Tensor) -> torch.Tensor:
        """Reflective-boundary 2D Laplacian so waves bounce cleanly at edges."""
        padded = F.pad(S_t, (1, 1, 1, 1), mode="reflect")
        return F.conv2d(padded, self.laplacian_kernel, groups=self.channels)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        shape = (batch_size, self.channels, self.grid_size, self.grid_size)
        S_t = torch.zeros(shape, device=device, dtype=dtype)
        S_prev = torch.zeros(shape, device=device, dtype=dtype)
        A_t = torch.zeros(shape, device=device, dtype=dtype)
        return S_t, S_prev, A_t

    def step(
        self,
        S_t: torch.Tensor,
        S_prev: torch.Tensor,
        A_t: torch.Tensor,
        P_t: torch.Tensor,
        U_t: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Execute one out-of-place wave step and update activity trace A_t."""
        c = self.wave_speed
        c_sq = c * c
        gamma_on = self.gamma_on
        gamma_eff = self.gamma_off + (gamma_on - self.gamma_off) * P_t
        I_t = P_t * (U_t - S_t) * self.alpha

        lap = self.laplacian(S_t)
        S_next = gamma_eff * (2.0 * S_t - S_prev + c_sq * lap) + I_t
        A_next = self.gamma_a * A_t + S_next.abs()

        aux = {
            "c_sq": c_sq,
            "gamma_on": gamma_on,
            "gamma_eff": gamma_eff,
            "I_t": I_t,
        }
        return S_next, A_next, aux

    def warmup(
        self,
        batch_size: int,
        device: torch.device,
        steps: Optional[int] = None,
        generator: Optional[torch.Generator] = None,
        shared_across_batch: bool = False,
        monitor: Optional[DebugMonitor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pre-data warmup with low-energy idle pattern (5% sparsity, zero-mean U_idle)."""
        n_steps = self.warmup_steps if steps is None else steps
        S_t, S_prev, A_t = self.init_state(batch_size, device)
        if n_steps <= 0:
            return S_t, S_prev, A_t

        b_gen = 1 if shared_across_batch else batch_size
        for t in range(n_steps):
            rand_mask = torch.rand(
                (b_gen, self.channels, self.grid_size, self.grid_size),
                device=device,
                generator=generator,
            )
            P_idle = (rand_mask < self.idle_sparsity).float()
            U_idle = torch.empty_like(P_idle).uniform_(-0.5, 0.5, generator=generator)
            U_idle = U_idle - U_idle.mean(dim=(-2, -1), keepdim=True)
            if shared_across_batch and batch_size > 1:
                P_idle = P_idle.expand(batch_size, -1, -1, -1)
                U_idle = U_idle.expand(batch_size, -1, -1, -1)

            S_next, A_next, aux = self.step(S_t, S_prev, A_t, P_idle, U_idle)
            S_prev, S_t, A_t = S_t, S_next, A_next
            if monitor is not None:
                monitor.check_step(
                    t,
                    S_t,
                    S_prev=S_prev,
                    A_t=A_t,
                    P_t=P_idle,
                    U_t=U_idle,
                    c_sq=float(aux["c_sq"].item()),
                    phase="warmup",
                )
        return S_t, S_prev, A_t
