"""Plasticity anatomy, Hebbian pruning statistics, and gradient flow health monitor."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_plasticity_report(
    gates_kt: np.ndarray,
    w_eff_sample: Optional[np.ndarray],
    epoch_history: List[Dict[str, Any]],
    grad_records: List[Dict[str, Any]],
    output_png_path: str | Path,
) -> Path:
    """Render 2x2 plasticity & gradient health PNG report."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), dpi=150)
    fig.patch.set_facecolor("#0f141d")
    for ax in axes.flat:
        ax.set_facecolor("#161d29")
        ax.tick_params(colors="#cbd5e1")
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    # Panel 1: K x T sub-cell gate raster
    ax1 = axes[0, 0]
    g_mat = np.asarray(gates_kt).T  # [K, T]
    im1 = ax1.imshow(g_mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.ax.tick_params(colors="#cbd5e1")
    ax1.set_title("Sub-Cell Slot Activation Raster (g_k over t)")
    ax1.set_xlabel("Timestep t")
    ax1.set_ylabel("Sub-Cell Slot k")

    # Panel 2: W_eff histogram
    ax2 = axes[0, 1]
    if w_eff_sample is not None and w_eff_sample.size > 0:
        flat_w = w_eff_sample.reshape(-1)
        zero_pct = 100.0 * float(np.mean(flat_w == 0.0))
        ax2.hist(flat_w, bins=45, color="#38bdf8", alpha=0.85)
        ax2.set_title(f"Hebbian Effective Weights W_eff (Pruned={zero_pct:.1f}%)")
    else:
        ax2.set_title("Hebbian Effective Weights W_eff")
    ax2.set_xlabel("Weight Value")
    ax2.set_ylabel("Count")
    ax2.grid(True, alpha=0.2)

    # Panel 3: Epoch training loss, accuracy & pruning ratio
    ax3 = axes[1, 0]
    if epoch_history:
        ep = [h["epoch"] for h in epoch_history]
        loss = [h["loss"] for h in epoch_history]
        prune = [h.get("prune_pct", 0.0) for h in epoch_history]
        ax3.plot(ep, loss, color="#f59e0b", lw=2, label="Train Loss")
        ax3.set_xlabel("Epoch")
        ax3.set_ylabel("Loss", color="#f59e0b")
        ax3_r = ax3.twinx()
        ax3_r.plot(ep, prune, color="#4ade80", lw=1.8, ls="--", label="Pruned %")
        ax3_r.set_ylabel("Pruned %", color="#4ade80")
        ax3_r.tick_params(colors="#4ade80")
    ax3.set_title("Training Loss & Soft-Pruning Trajectory")
    ax3.grid(True, alpha=0.2)

    # Panel 4: Gradient Flow Health Monitor (log scale)
    ax4 = axes[1, 1]
    if grad_records:
        names = [r["name"].replace("plasticity.", "plast.").replace("encoder.", "enc.") for r in grad_records]
        norms = [max(float(r["grad_norm"]), 1e-12) if np.isfinite(r["grad_norm"]) else 1e-12 for r in grad_records]
        colors = ["#ef4444" if r["status"] != "OK" else "#38bdf8" for r in grad_records]
        y_pos = np.arange(len(names))
        ax4.barh(y_pos, norms, color=colors, alpha=0.9)
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels(names, fontsize=7)
        ax4.set_xscale("log")
    ax4.set_title("Gradient Flow Health Monitor (Log |grad|)")
    ax4.set_xlabel("Gradient L2 Norm")
    ax4.grid(True, axis="x", alpha=0.2)

    plt.tight_layout()
    out = Path(output_png_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
