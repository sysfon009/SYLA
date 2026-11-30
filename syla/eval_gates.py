"""Phase 2: Automated 3-Stage Selection Protocol (Gates 1, 2, and 3)."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ExperimentConfig
from .debug_utils import DebugMonitor
from .liquid_core import LiquidWaveCore


def _make_sparse_pattern(
    batch_size: int,
    channels: int,
    grid_size: int,
    sparsity: float,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Create binary switch mask P with exact active fraction per channel."""
    n_cells = grid_size * grid_size
    k = max(1, int(round(sparsity * n_cells)))
    scores = torch.rand((batch_size, channels, n_cells), device=device, generator=generator)
    _, idx = torch.topk(scores, k=k, dim=-1)
    mask = torch.zeros_like(scores)
    mask.scatter_(-1, idx, 1.0)
    return mask.reshape(batch_size, channels, grid_size, grid_size)


@torch.no_grad()
def run_gate1(
    core: LiquidWaveCore,
    cfg: ExperimentConfig,
    device: torch.device,
    monitor: Optional[DebugMonitor] = None,
    telemetry=None,
) -> Dict[str, Any]:
    """Gate 1: Phenomenology (energy stability in [0.05, 0.75]) and Kill-Switch (< 1e-4)."""
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 101)
    B, C, G = 8, cfg.channels, cfg.grid_size
    S_t, S_prev, A_t = core.init_state(B, device, dtype=torch.float32)

    P_on = _make_sparse_pattern(B, C, G, cfg.sparsity_ratio, device="cpu", generator=gen).to(device)
    U_on = torch.empty((B, C, G, G), dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen).to(device)
    P_off = torch.zeros_like(P_on)
    U_off = torch.zeros_like(U_on)

    total_steps = cfg.gate1_on_steps + cfg.gate1_off_steps + 1  # t = 0..60
    mean_abs_hist = []
    max_abs_hist = []
    finite_ok = True

    for t in range(total_steps):
        is_on = t <= cfg.gate1_on_steps
        P_t = P_on if is_on else P_off
        U_t = U_on if is_on else U_off

        S_next, A_next, aux = core.step(S_t, S_prev, A_t, P_t, U_t)
        S_prev, S_t, A_t = S_t, S_next, A_next

        if not torch.isfinite(S_t).all():
            finite_ok = False
        mean_abs = float(S_t.abs().mean().item())
        max_abs = float(S_t.abs().max().item())
        mean_abs_hist.append(mean_abs)
        max_abs_hist.append(max_abs)

        if monitor is not None:
            monitor.check_step(
                t,
                S_t,
                S_prev=S_prev,
                A_t=A_t,
                P_t=P_t,
                U_t=U_t,
                c_sq=float(aux["c_sq"].item()),
                phase="gate1",
            )
        if telemetry is not None:
            telemetry.record_step(t, S_t=S_t, P_t=P_t, A_t=A_t)

    on_slice = mean_abs_hist[10 : cfg.gate1_on_steps + 1]
    energy_in_range = all(0.05 <= e <= 0.75 for e in on_slice) if on_slice else False
    final_max_abs = max_abs_hist[-1]
    kill_switch_ok = final_max_abs < 1e-4
    passed = bool(finite_ok and energy_in_range and kill_switch_ok)

    return {
        "passed": passed,
        "finite_ok": finite_ok,
        "energy_in_range": energy_in_range,
        "kill_switch_ok": kill_switch_ok,
        "on_energy_min": min(on_slice) if on_slice else 0.0,
        "on_energy_max": max(on_slice) if on_slice else 0.0,
        "final_max_abs": final_max_abs,
        "kill_switch_t": cfg.gate1_on_steps + 1,
        "mean_abs_hist": mean_abs_hist,
        "max_abs_hist": max_abs_hist,
    }


@torch.no_grad()
def run_gate2(
    core: LiquidWaveCore,
    cfg: ExperimentConfig,
    device: torch.device,
    monitor: Optional[DebugMonitor] = None,
) -> Dict[str, Any]:
    """Gate 2: Input Separation (t <= 15) & Fading Memory envelope decay (t > 15)."""
    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 202)
    B, C, G = 4, cfg.channels, cfg.grid_size

    # Shared initial warmup state for both trajectories
    S1, S1_prev, A1 = core.warmup(B, device, steps=cfg.warmup_steps, generator=None, shared_across_batch=True)
    S2, S2_prev, A2 = S1.clone(), S1_prev.clone(), A1.clone()

    P1 = _make_sparse_pattern(B, C, G, cfg.sparsity_ratio, device="cpu", generator=gen).to(device)
    P2 = P1.clone()

    # Differ at exactly 2 coordinates where U is non-zero and identical for (1) and (2)
    U_pat = torch.empty((B, C, G, G), dtype=torch.float32).uniform_(-1.0, 1.0, generator=gen).to(device)
    diff_coords = [(4, 4), (11, 11)]
    for r, c in diff_coords:
        P1[:, :, r, c] = 0.0
        P2[:, :, r, c] = 1.0
        U_pat[:, :, r, c] = 0.9

    P_off = torch.zeros_like(P1)
    U_off = torch.zeros_like(U_pat)

    on_end = cfg.gate2_on_steps  # t = 0..15 (16 steps)
    total_steps = cfg.gate2_on_steps + cfg.gate2_off_steps + 1
    diff_norms = []
    ref_norms = []

    for t in range(total_steps):
        is_on = t <= on_end
        P_t1 = P1 if is_on else P_off
        P_t2 = P2 if is_on else P_off
        # Smooth ramp from 0 at t=0 -> 1 at t=on_end avoids t=0 step-shock overshoot
        ramp = (t / max(1, on_end)) if is_on else 0.0
        U_t = (U_pat * ramp) if is_on else U_off

        S1_next, A1_next, aux1 = core.step(S1, S1_prev, A1, P_t1, U_t)
        S2_next, A2_next, _ = core.step(S2, S2_prev, A2, P_t2, U_t)
        S1_prev, S1, A1 = S1, S1_next, A1_next
        S2_prev, S2, A2 = S2, S2_next, A2_next

        diff_l2 = float(torch.linalg.vector_norm((S1 - S2).reshape(B, -1), dim=-1).mean().item())
        ref_l2 = float(torch.linalg.vector_norm(S1.reshape(B, -1), dim=-1).mean().item())
        diff_norms.append(diff_l2)
        ref_norms.append(ref_l2)

        if monitor is not None:
            monitor.check_step(t, S1, S_prev=S1_prev, A_t=A1, P_t=P_t1, U_t=U_t, c_sq=float(aux1["c_sq"].item()), phase="gate2")

    peak_ref = max(ref_norms[: on_end + 1]) + 1e-8
    d_curve = [dn / peak_ref for dn in diff_norms]

    # Moving-window envelope (window=5) during fading memory phase to tolerate 2nd-order wave ripples
    off_curve = d_curve[on_end + 1 :]
    win = 5
    envelope = [
        float(np.mean(off_curve[i : i + win])) for i in range(max(1, len(off_curve) - win + 1))
    ]
    envelope_monotone = all(envelope[i + 1] <= envelope[i] + 1e-4 for i in range(len(envelope) - 1))

    sep_ok = d_curve[on_end] > d_curve[0] and d_curve[on_end] > 1e-3
    no_collapse_t16 = d_curve[on_end + 1] > 0.1 * d_curve[on_end]
    no_diverge = max(off_curve) <= d_curve[on_end] * 1.15
    final_decayed = d_curve[-1] < 1e-3
    passed = bool(sep_ok and no_collapse_t16 and no_diverge and envelope_monotone and final_decayed)

    return {
        "passed": passed,
        "sep_ok": sep_ok,
        "no_collapse_t16": no_collapse_t16,
        "no_diverge": no_diverge,
        "envelope_monotone": envelope_monotone,
        "final_decayed": final_decayed,
        "d_peak_stim": d_curve[on_end],
        "d_t16": d_curve[on_end + 1],
        "d_final": d_curve[-1],
        "stim_end_t": on_end,
        "d_curve": d_curve,
        "envelope": envelope,
    }


def _generate_gate3_patterns(
    num_samples: int,
    channels: int,
    grid_size: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Create 8 distinct spatial classes with intra-class jitter so EffRank > 12 & Probe > 90%."""
    gen = torch.Generator().manual_seed(seed)
    num_classes = 8
    labels = torch.arange(num_samples) % num_classes
    perm = torch.randperm(num_samples, generator=gen)
    labels = labels[perm]

    P = torch.zeros((num_samples, channels, grid_size, grid_size), dtype=torch.float32)
    U = torch.zeros((num_samples, channels, grid_size, grid_size), dtype=torch.float32)

    yy, xx = torch.meshgrid(torch.arange(grid_size), torch.arange(grid_size), indexing="ij")
    proto_masks = [
        (yy < 6) & (xx < 8),                           # 0: top-left block
        (yy < 6) & (xx >= 8),                          # 1: top-right block
        (yy >= 10) & (xx < 8),                         # 2: bottom-left block
        (yy >= 10) & (xx >= 8),                        # 3: bottom-right block
        ((yy - xx).abs() <= 2),                        # 4: main diagonal band
        ((yy + xx - (grid_size - 1)).abs() <= 2),      # 5: anti-diagonal band
        (((yy - 7.5) ** 2 + (xx - 7.5) ** 2) <= 16.0), # 6: center disk
        (((yy - 7.5) ** 2 + (xx - 7.5) ** 2) >= 42.0), # 7: outer border ring
    ]

    for i in range(num_samples):
        cls = int(labels[i].item())
        base = proto_masks[cls].float()
        for c in range(channels):
            # Per-sample & per-channel spatial subsampling + shift variation gives rich SVD rank
            shift_y = int(torch.randint(-1, 2, (1,), generator=gen).item())
            shift_x = int(torch.randint(-1, 2, (1,), generator=gen).item())
            shifted = torch.roll(base, shifts=(shift_y, shift_x), dims=(0, 1))
            # Keep ~65% of prototype mask + small random background sparsity
            drop = (torch.rand((grid_size, grid_size), generator=gen) < 0.65).float()
            bg = (torch.rand((grid_size, grid_size), generator=gen) < 0.03).float()
            mask = torch.clamp(shifted * drop + bg, 0.0, 1.0)
            P[i, c] = mask
            sign_bias = 1.0 if (c + cls) % 2 == 0 else -1.0
            u_vals = sign_bias * torch.empty((grid_size, grid_size)).uniform_(0.4, 1.0, generator=gen)
            # Zero-mean bipolar ripple inside background
            noise_u = torch.empty((grid_size, grid_size)).uniform_(-0.6, 0.6, generator=gen)
            U[i, c] = mask * (0.7 * u_vals + 0.3 * noise_u)

    return P, U, labels


def run_gate3(
    core: LiquidWaveCore,
    cfg: ExperimentConfig,
    device: torch.device,
) -> Dict[str, Any]:
    """Gate 3: Mean-Centered SVD Effective Rank >= 12 and held-out Linear Probe > 90%."""
    N = cfg.gate3_samples
    P_all, U_all, y_all = _generate_gate3_patterns(N, cfg.channels, cfg.grid_size, cfg.seed + 303)

    # Collect wave states at t = gate3_steps in mini-batches
    states = []
    bs = min(cfg.gate3_batch_size, N)
    with torch.no_grad():
        for start in range(0, N, bs):
            end = min(N, start + bs)
            P_b = P_all[start:end].to(device)
            U_b = U_all[start:end].to(device)
            S_t, S_prev, A_t = core.init_state(end - start, device, dtype=torch.float32)
            for _ in range(cfg.gate3_steps):
                S_next, A_next, _ = core.step(S_t, S_prev, A_t, P_b, U_b)
                S_prev, S_t, A_t = S_t, S_next, A_next
            states.append(S_t.reshape(end - start, -1).cpu())

    M = torch.cat(states, dim=0)  # [N, C * 256]

    # Mean-centered SVD Effective Rank
    M_centered = M - M.mean(dim=0, keepdim=True)
    singular_vals = torch.linalg.svdvals(M_centered)
    s_sum = singular_vals.sum().clamp(min=1e-12)
    p_sv = (singular_vals / s_sum).clamp(min=1e-12)
    eff_rank = float(torch.exp(-(p_sv * torch.log(p_sv)).sum()).item())

    # Stratified 75% train / 25% held-out validation split (critical when C*256 >= N)
    train_idx, val_idx = [], []
    for cls in range(8):
        cls_idx = torch.where(y_all == cls)[0]
        n_tr = max(1, int(0.75 * len(cls_idx)))
        train_idx.append(cls_idx[:n_tr])
        val_idx.append(cls_idx[n_tr:])
    tr_idx = torch.cat(train_idx)
    va_idx = torch.cat(val_idx)

    X_tr, y_tr = M[tr_idx].to(device), y_all[tr_idx].to(device)
    X_va, y_va = M[va_idx].to(device), y_all[va_idx].to(device)

    probe = nn.Linear(M.shape[1], 8).to(device)
    opt = torch.optim.AdamW(probe.parameters(), lr=cfg.gate3_lr, weight_decay=1e-2)
    probe.train()
    for _ in range(cfg.gate3_epochs):
        opt.zero_grad()
        logits = probe(X_tr)
        loss = F.cross_entropy(logits, y_tr)
        loss.backward()
        opt.step()

    probe.eval()
    with torch.no_grad():
        val_preds = probe(X_va).argmax(dim=-1)
        val_acc = float((val_preds == y_va).float().mean().item())
        tr_acc = float((probe(X_tr).argmax(dim=-1) == y_tr).float().mean().item())

        cm = np.zeros((8, 8), dtype=np.int64)
        for yt, yp in zip(y_va.cpu().numpy(), val_preds.cpu().numpy()):
            cm[int(yt), int(yp)] += 1

    eff_rank_ok = eff_rank >= 12.0
    probe_ok = val_acc > 0.90
    passed = bool(eff_rank_ok and probe_ok)

    return {
        "passed": passed,
        "eff_rank_ok": eff_rank_ok,
        "probe_ok": probe_ok,
        "eff_rank": eff_rank,
        "train_acc": tr_acc,
        "val_acc": val_acc,
        "singular_values": singular_vals.numpy(),
        "confusion_matrix": cm,
        "n_train": int(len(tr_idx)),
        "n_val": int(len(va_idx)),
    }
