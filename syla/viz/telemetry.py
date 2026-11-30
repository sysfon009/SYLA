"""Decoupled GPU/CPU pre-allocated tensor telemetry recorder (no in-loop .cpu() sync)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


class TelemetryRecorder:
    """Records sample-0 detached tensors into pre-allocated device buffers."""

    def __init__(
        self,
        total_steps: int,
        channels: int,
        grid_size: int = 16,
        num_slots: int = 8,
        device: torch.device = torch.device("cpu"),
        high_precision_main: bool = False,
        record_plasticity: bool = True,
        phase_markers: Optional[Dict[str, int]] = None,
        physics_meta: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.total_steps = total_steps
        self.channels = channels
        self.grid_size = grid_size
        self.num_slots = num_slots
        self.device = device
        self.record_plasticity = record_plasticity
        self.phase_markers = phase_markers or {}
        self.physics_meta = physics_meta or {}
        self.recorded_steps = 0

        main_dtype = torch.float32 if high_precision_main else torch.float16
        self.main_grid = torch.zeros((total_steps, channels, grid_size, grid_size), device=device, dtype=main_dtype)
        self.power_grid = torch.zeros((total_steps, channels, grid_size, grid_size), device=device, dtype=torch.float16)
        self.activity_map = torch.zeros((total_steps, channels, grid_size, grid_size), device=device, dtype=torch.float16)

        if record_plasticity:
            self.subcell_attn = torch.zeros((total_steps, num_slots, grid_size, grid_size), device=device, dtype=torch.float16)
            self.subcell_gates = torch.zeros((total_steps, num_slots), device=device, dtype=torch.float32)
            self.synapse_map = torch.zeros((total_steps, num_slots, grid_size, grid_size), device=device, dtype=torch.float16)
        else:
            self.subcell_attn = None
            self.subcell_gates = None
            self.synapse_map = None

        self.full_w_eff: Optional[torch.Tensor] = None

    @torch.no_grad()
    def record_step(
        self,
        t: int,
        S_t: torch.Tensor,
        P_t: torch.Tensor,
        A_t: torch.Tensor,
        subcell_attn: Optional[torch.Tensor] = None,
        subcell_gates: Optional[torch.Tensor] = None,
        synapse_map: Optional[torch.Tensor] = None,
        W_eff: Optional[torch.Tensor] = None,
    ) -> None:
        """Record sample index 0 at step t without any CPU transfer."""
        if t < 0 or t >= self.total_steps:
            return
        self.main_grid[t].copy_(S_t[0].detach().to(self.main_grid.dtype))
        self.power_grid[t].copy_(P_t[0].detach().to(torch.float16))
        self.activity_map[t].copy_(A_t[0].detach().to(torch.float16))

        if self.record_plasticity and self.subcell_attn is not None:
            if subcell_attn is not None:
                self.subcell_attn[t].copy_(subcell_attn[0].detach().to(torch.float16))
            if subcell_gates is not None:
                self.subcell_gates[t].copy_(subcell_gates[0].detach().to(torch.float32))
            if synapse_map is not None:
                self.synapse_map[t].copy_(synapse_map[0].detach().to(torch.float16))

        if W_eff is not None:
            if self.full_w_eff is None:
                shape = (self.total_steps, *W_eff.shape[1:])
                self.full_w_eff = torch.zeros(shape, device=self.device, dtype=torch.float16)
            self.full_w_eff[t].copy_(W_eff[0].detach().to(torch.float16))

        self.recorded_steps = max(self.recorded_steps, t + 1)

    def finalize_and_save(self, out_dir: Path, prefix: str = "telemetry") -> tuple[Path, Path]:
        """Single .cpu().numpy() transfer after unroll finishes, saved as .npz + metadata.json."""
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        T = max(1, self.recorded_steps)

        arrays: Dict[str, np.ndarray] = {
            "main_grid": self.main_grid[:T].cpu().numpy(),
            "power_grid": self.power_grid[:T].cpu().numpy(),
            "activity_map": self.activity_map[:T].cpu().numpy(),
        }
        if self.record_plasticity and self.subcell_attn is not None:
            arrays["subcell_attn"] = self.subcell_attn[:T].cpu().numpy()
            arrays["subcell_gates"] = self.subcell_gates[:T].cpu().numpy()
            arrays["synapse_map"] = self.synapse_map[:T].cpu().numpy()
        if self.full_w_eff is not None:
            arrays["W_eff_full"] = self.full_w_eff[:T].cpu().numpy()

        npz_path = out_dir / f"{prefix}.npz"
        np.savez_compressed(npz_path, **arrays)

        meta = {
            "steps": T,
            "channels": self.channels,
            "grid_size": self.grid_size,
            "num_slots": self.num_slots if self.record_plasticity else 0,
            "has_plasticity": bool(self.record_plasticity and self.subcell_attn is not None),
            "phase_markers": self.phase_markers,
            "physics": self.physics_meta,
        }
        meta_path = out_dir / f"{prefix}_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return npz_path, meta_path
