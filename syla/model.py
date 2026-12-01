"""Phase 4: Sparse Sensory Encoder (Top-K STE + L1), SYLA-Liquid unroll, Readout Gate, and dataset."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .config import ExperimentConfig
from .debug_utils import DebugMonitor
from .liquid_core import LiquidWaveCore
from .plasticity import OrganicPlasticity


class SparseSensoryEncoder(nn.Module):
    """Maps input vector x_t to hard-sparse switch P_t in [0, 1] (STE) and bipolar U_t in [-1, 1]."""

    def __init__(
        self,
        input_dim: int,
        channels: int = 1,
        grid_size: int = 16,
        sparsity_ratio: float = 0.15,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.channels = channels
        self.grid_size = grid_size
        self.cells_per_channel = grid_size * grid_size
        self.k_active = max(1, int(math.floor(sparsity_ratio * self.cells_per_channel)))

        hidden = max(64, channels * 32)
        out_dim = channels * self.cells_per_channel
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
        )
        self.p_head = nn.Linear(hidden, out_dim)
        self.u_head = nn.Linear(hidden, out_dim)

    def forward(self, x_t: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (P_t, U_t, p_prob) with hard Top-K <= sparsity_ratio and STE gradient pass-through."""
        B = x_t.shape[0]
        feat = self.net(x_t)
        # Silence gate: avoid pumping encoder bias noise into the reservoir when x_t == 0
        sensory_drive = torch.tanh(x_t.abs().mean(dim=-1, keepdim=True) * 2.0).view(B, 1, 1)
        p_prob = torch.sigmoid(self.p_head(feat)).reshape(B, self.channels, self.cells_per_channel) * sensory_drive
        u_t = torch.tanh(self.u_head(feat)).reshape(B, self.channels, self.grid_size, self.grid_size)

        # Hard Top-K mask per channel
        _, topk_idx = torch.topk(p_prob, k=self.k_active, dim=-1, sorted=False)
        mask = torch.zeros_like(p_prob)
        mask.scatter_(-1, topk_idx, 1.0)

        p_hard = p_prob * mask
        # Forward value strictly equals p_hard (<= k_active non-zeros); backward passes dP/dp_prob = 1 everywhere
        p_ste = p_hard + (p_prob - p_prob.detach()) * (1.0 - mask)
        P_t = p_ste.reshape(B, self.channels, self.grid_size, self.grid_size)
        return P_t, u_t, p_prob


class ReadoutGate(nn.Module):
    """Combines pooled final wave grid state and active sub-cell slot outputs into class logits."""

    def __init__(self, channels: int, num_slots: int, d_sub: int, num_classes: int) -> None:
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(4)
        self.max_pool = nn.AdaptiveMaxPool2d(4)
        grid_feat_dim = 2 * channels * 16
        subcell_feat_dim = num_slots * d_sub
        self.head = nn.Sequential(
            nn.LayerNorm(grid_feat_dim + subcell_feat_dim),
            nn.Dropout(0.25),
            nn.Linear(grid_feat_dim + subcell_feat_dim, num_classes),
        )

    def forward(self, S_final: torch.Tensor, h_final: torch.Tensor) -> torch.Tensor:
        B = S_final.shape[0]
        avg_f = self.avg_pool(S_final).reshape(B, -1)
        max_f = self.max_pool(S_final).reshape(B, -1)
        sub_f = h_final.reshape(B, -1)
        return self.head(torch.cat([avg_f, max_f, sub_f], dim=-1))


class SYLALiquidModel(nn.Module):
    """End-to-end Sparse Sensory Encoder + Liquid Wave Core + Organic Plasticity + Readout Gate."""

    def __init__(self, cfg: ExperimentConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = SparseSensoryEncoder(
            input_dim=cfg.input_dim,
            channels=cfg.channels,
            grid_size=cfg.grid_size,
            sparsity_ratio=cfg.sparsity_ratio,
        )
        self.core = LiquidWaveCore(
            channels=cfg.channels,
            grid_size=cfg.grid_size,
            c_max=cfg.c_max,
            theta_c_init=cfg.theta_c_init,
            gamma_on_min=cfg.gamma_on_min,
            gamma_on_range=cfg.gamma_on_range,
            theta_gamma_init=cfg.theta_gamma_init,
            gamma_off=cfg.gamma_off,
            alpha_init=cfg.alpha_init,
            learnable_alpha=cfg.learnable_alpha,
            gamma_a=cfg.gamma_a,
            warmup_steps=cfg.warmup_steps,
            idle_sparsity=cfg.idle_sparsity,
        )
        self.plasticity = OrganicPlasticity(
            channels=cfg.channels,
            grid_size=cfg.grid_size,
            num_slots=cfg.num_slots,
            d_sub=cfg.d_sub,
            theta_thresh_min=cfg.theta_thresh_min,
            theta_thresh_max=cfg.theta_thresh_max,
            hebbian_eta=cfg.hebbian_eta,
            hebbian_gamma=cfg.hebbian_gamma,
        )
        self.readout = ReadoutGate(
            channels=cfg.channels,
            num_slots=cfg.num_slots,
            d_sub=cfg.d_sub,
            num_classes=cfg.num_classes,
        )

    @torch.no_grad()
    def calibrate_from_batch(self, x_sample: torch.Tensor) -> None:
        """Calibrate plasticity theta_thresh across observed A_t levels on a sample batch."""
        was_training = self.training
        self.eval()
        B, T, _ = x_sample.shape
        device = x_sample.device
        S_t, S_prev, A_t = self.core.warmup(B, device, steps=self.cfg.warmup_steps)
        A_snapshots = []
        for t in range(T):
            P_t, U_t, _ = self.encoder(x_sample[:, t])
            S_next, A_next, _ = self.core.step(S_t, S_prev, A_t, P_t, U_t)
            S_prev, S_t, A_t = S_t, S_next, A_next
            if t >= max(0, T // 4):
                A_snapshots.append(A_t)
        if A_snapshots:
            self.plasticity.calibrate_thresholds(torch.cat(A_snapshots, dim=0), quantile=0.65)
        if was_training:
            self.train()

    def _run_chunk(
        self,
        x_chunk: torch.Tensor,
        S_t: torch.Tensor,
        S_prev: torch.Tensor,
        A_t: torch.Tensor,
        H_t: torch.Tensor,
        tau_loc: float,
        beta_gate: float,
        lambda_prune: float,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure out-of-place chunk function safe for gradient checkpointing."""
        sparse_acc = S_t.new_zeros(())
        h_last = S_t.new_zeros((S_t.shape[0], self.cfg.num_slots, self.cfg.d_sub))
        last_prune_pct = S_t.new_zeros(())
        for t in range(x_chunk.shape[1]):
            P_t, U_t, p_prob = self.encoder(x_chunk[:, t])
            S_next, A_next, _ = self.core.step(S_t, S_prev, A_t, P_t, U_t)
            h_k, H_next, plast_aux = self.plasticity.step(
                S_next,
                A_next,
                H_t,
                tau_loc=tau_loc,
                beta_gate=beta_gate,
                lambda_prune=lambda_prune,
            )
            S_prev, S_t, A_t, H_t = S_t, S_next, A_next, H_next
            h_last = h_k
            sparse_acc = sparse_acc + p_prob.mean()
            with torch.no_grad():
                last_prune_pct = 100.0 * (plast_aux["W_eff"] == 0.0).float().mean()
        return S_t, S_prev, A_t, H_t, h_last, sparse_acc, last_prune_pct

    def forward(
        self,
        x_seq: torch.Tensor,
        tau_loc: float = 1.0,
        beta_gate: float = 5.0,
        lambda_prune: float = 1e-3,
        use_warmup: bool = True,
        monitor: Optional[DebugMonitor] = None,
        telemetry=None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Unroll sequence x_seq [B, T, input_dim] and return (logits, metrics)."""
        B, T, _ = x_seq.shape
        device = x_seq.device

        if use_warmup and self.cfg.warmup_steps > 0:
            with torch.no_grad():
                S_t, S_prev, A_t = self.core.warmup(B, device, steps=self.cfg.warmup_steps)
        else:
            S_t, S_prev, A_t = self.core.init_state(B, device)

        H_t = self.plasticity.init_hebbian_state(B, device)
        h_last = torch.zeros((B, self.cfg.num_slots, self.cfg.d_sub), device=device)
        sparse_loss = torch.zeros((), device=device)
        prune_pct_tensor = torch.zeros((), device=device)
        last_aux: Dict[str, torch.Tensor] = {}

        ckpt_step = self.cfg.checkpoint_every
        use_ckpt = self.training and ckpt_step > 0 and T > ckpt_step

        if use_ckpt:
            for start in range(0, T, ckpt_step):
                end = min(T, start + ckpt_step)
                x_chunk = x_seq[:, start:end]
                S_t, S_prev, A_t, H_t, h_last, chunk_sparse, prune_pct_tensor = checkpoint(
                    lambda xc, st, sp, at, ht: self._run_chunk(
                        xc, st, sp, at, ht, tau_loc, beta_gate, lambda_prune
                    ),
                    x_chunk,
                    S_t,
                    S_prev,
                    A_t,
                    H_t,
                    use_reentrant=False,
                )
                sparse_loss = sparse_loss + chunk_sparse
                if T > self.cfg.tbptt_window * 4 and (end % self.cfg.tbptt_window == 0) and end < T:
                    S_t = S_t.detach()
                    S_prev = S_prev.detach()
                    A_t = A_t.detach()
                    H_t = H_t.detach()
        else:
            for t in range(T):
                P_t, U_t, p_prob = self.encoder(x_seq[:, t])
                S_next, A_next, wave_aux = self.core.step(S_t, S_prev, A_t, P_t, U_t)
                h_k, H_next, plast_aux = self.plasticity.step(
                    S_next,
                    A_next,
                    H_t,
                    tau_loc=tau_loc,
                    beta_gate=beta_gate,
                    lambda_prune=lambda_prune,
                )
                S_prev, S_t, A_t, H_t = S_t, S_next, A_next, H_next
                h_last = h_k
                sparse_loss = sparse_loss + p_prob.mean()
                last_aux = {**wave_aux, **plast_aux, "P_t": P_t, "U_t": U_t}
                with torch.no_grad():
                    prune_pct_tensor = 100.0 * (plast_aux["W_eff"] == 0.0).float().mean()

                if monitor is not None:
                    monitor.check_step(
                        t,
                        S_t,
                        S_prev=S_prev,
                        A_t=A_t,
                        P_t=P_t,
                        U_t=U_t,
                        g_k=plast_aux["g_k"],
                        c_sq=float(wave_aux["c_sq"].item()),
                        enforce_sparsity=True,
                        phase="train_forward" if self.training else "eval_forward",
                    )
                if telemetry is not None:
                    telemetry.record_step(
                        t,
                        S_t=S_t,
                        P_t=P_t,
                        A_t=A_t,
                        subcell_attn=plast_aux["pi_spatial"],
                        subcell_gates=plast_aux["g_k"],
                        synapse_map=plast_aux["synapse_norm_map"],
                        W_eff=plast_aux["W_eff"] if self.cfg.record_full_synapses else None,
                    )

        logits = self.readout(S_t, h_last)
        sparse_loss = sparse_loss / max(1, T)

        metrics = {
            "sparse_loss": sparse_loss,
            "prune_pct": prune_pct_tensor,
            "S_final": S_t,
            "A_final": A_t,
            "h_final": h_last,
            "g_k": last_aux.get("g_k"),
            "W_eff": last_aux.get("W_eff"),
            "P_t": last_aux.get("P_t"),
        }
        return logits, metrics


def make_delayed_match_dataset(
    num_samples: int,
    seq_len: int,
    cue_steps: int,
    delay_steps: int,
    input_dim: int = 16,
    num_classes: int = 8,
    seed: int = 42,
    proto_seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generate synthetic Delayed Match-to-Sample sequences offline with shared class prototypes."""
    proto_gen = torch.Generator().manual_seed(proto_seed)
    protos = torch.randn((num_classes, input_dim), generator=proto_gen)
    protos = F.normalize(protos, dim=-1) * 1.5

    gen = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, num_classes, (num_samples,), generator=gen)

    x = torch.zeros((num_samples, seq_len, input_dim), dtype=torch.float32)
    cue_end = min(cue_steps, seq_len)
    query_start = min(cue_end + delay_steps, max(cue_end, seq_len - 3))

    for i in range(num_samples):
        cls = int(labels[i].item())
        noise = torch.randn((cue_end, input_dim), generator=gen) * 0.25
        x[i, :cue_end] = protos[cls].unsqueeze(0) + noise
        if query_start < seq_len:
            # Small query pulse + low noise
            x[i, query_start:] = torch.randn((seq_len - query_start, input_dim), generator=gen) * 0.15
            x[i, query_start:, 0] += 0.5
    return x, labels
