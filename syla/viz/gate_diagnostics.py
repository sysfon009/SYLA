"""Static diagnostic sheet for the 3-Stage Selection Protocol (Gates 1, 2, 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_gate_diagnostics(
    gate1: Dict[str, Any],
    gate2: Dict[str, Any],
    gate3: Dict[str, Any],
    output_png_path: str | Path,
) -> Path:
    """Render a 2x2 high-resolution diagnostic PNG summarizing Gates 1, 2, and 3."""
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

    # Panel 1: Gate 1 Energy & Kill-Switch
    ax1 = axes[0, 0]
    t1 = np.arange(len(gate1["mean_abs_hist"]))
    ax1.plot(t1, gate1["mean_abs_hist"], label="mean(|S_t|)", color="#38bdf8", lw=2)
    ax1.plot(t1, gate1["max_abs_hist"], label="max(|S_t|)", color="#f59e0b", lw=1.6, alpha=0.9)
    ax1.axvline(gate1["kill_switch_t"], color="#ef4444", ls="--", lw=1.4, label="Kill-Switch (P=0)")
    ax1.axhline(1e-4, color="#22c55e", ls=":", lw=1.4, label="Target < 1e-4")
    ax1.set_yscale("symlog", linthresh=1e-5)
    ax1.set_title(f"Gate 1: Energy & Kill-Switch [{'PASS' if gate1['passed'] else 'FAIL'}]")
    ax1.set_xlabel("Timestep t")
    ax1.set_ylabel("Amplitude (symlog)")
    ax1.legend(facecolor="#0f141d", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    ax1.grid(True, alpha=0.2)

    # Panel 2: Gate 2 Separation & Fading Memory
    ax2 = axes[0, 1]
    d_curve = gate2["d_curve"]
    t2 = np.arange(len(d_curve))
    ax2.plot(t2, d_curve, label="d(t) fixed-scale L2", color="#a78bfa", lw=2)
    env = gate2["envelope"]
    if env:
        env_t = np.arange(gate2["stim_end_t"] + 1, gate2["stim_end_t"] + 1 + len(env))
        ax2.plot(env_t, env, label="Moving-window envelope", color="#4ade80", ls="--", lw=1.8)
    ax2.axvline(gate2["stim_end_t"], color="#ef4444", ls="--", lw=1.4, label="Stimulus OFF")
    ax2.set_title(f"Gate 2: Separation & Fading Memory [{'PASS' if gate2['passed'] else 'FAIL'}]")
    ax2.set_xlabel("Timestep t")
    ax2.set_ylabel("Normalized d(t)")
    ax2.legend(facecolor="#0f141d", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)
    ax2.grid(True, alpha=0.2)

    # Panel 3: Gate 3 Mean-Centered SVD Spectrum
    ax3 = axes[1, 0]
    sv = np.asarray(gate3["singular_values"])[:40]
    ax3.bar(np.arange(1, len(sv) + 1), sv, color="#38bdf8", alpha=0.85)
    eff = gate3["eff_rank"]
    badge_color = "#22c55e" if eff >= 12.0 else "#ef4444"
    ax3.text(
        0.96,
        0.90,
        f"EffRank = {eff:.2f} (target >= 12)",
        transform=ax3.transAxes,
        ha="right",
        va="top",
        color="#0b0e14",
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor=badge_color, edgecolor="none"),
    )
    ax3.set_title(f"Gate 3a: Mean-Centered SVD Spectrum [{'PASS' if gate3['eff_rank_ok'] else 'FAIL'}]")
    ax3.set_xlabel("Singular Value Index (Top 40)")
    ax3.set_ylabel("Singular Value")
    ax3.grid(True, axis="y", alpha=0.2)

    # Panel 4: Gate 3 Held-Out Validation Confusion Matrix
    ax4 = axes[1, 1]
    cm = np.asarray(gate3["confusion_matrix"])
    im = ax4.imshow(cm, cmap="magma", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#cbd5e1")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax4.text(j, i, str(cm[i, j]), ha="center", va="center", color="#f8fafc", fontsize=8)
    ax4.set_title(
        f"Gate 3b: Val Linear Probe Acc = {gate3['val_acc']*100:.1f}% [{'PASS' if gate3['probe_ok'] else 'FAIL'}]"
    )
    ax4.set_xlabel("Predicted Class")
    ax4.set_ylabel("True Class")

    plt.tight_layout()
    out = Path(output_png_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out
