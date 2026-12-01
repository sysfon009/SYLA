"""Main CLI entrypoint for SYLA-Liquid phased calibration, gate evaluation, and training."""

from __future__ import annotations

import argparse
import random
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO

import numpy as np
import torch
import torch.nn.functional as F

from .config import ExperimentConfig
from .debug_utils import DebugMonitor
from .eval_gates import run_gate1, run_gate2, run_gate3
from .liquid_core import LiquidWaveCore
from .model import SYLALiquidModel, make_delayed_match_dataset
from .plasticity import OrganicPlasticity
from .tracker import (
    append_index_csv,
    create_run_dir,
    get_device_info,
    get_git_commit,
    save_config,
    save_metrics,
)
from .viz.gate_diagnostics import plot_gate_diagnostics
from .viz.plasticity_view import plot_plasticity_report
from .viz.replay_player import generate_replay_html
from .viz.telemetry import TelemetryRecorder


class _TeeStream:
    """Mirror stdout prints to both terminal/Colab and <run_dir>/run.log."""

    def __init__(self, primary: TextIO, log_file: TextIO) -> None:
        self.primary = primary
        self.log_file = log_file

    def write(self, data: str) -> int:
        self.primary.write(data)
        self.log_file.write(data)
        self.log_file.flush()
        return len(data)

    def flush(self) -> None:
        self.primary.flush()
        self.log_file.flush()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _lerp(start: float, end: float, frac: float) -> float:
    return start + (end - start) * max(0.0, min(1.0, frac))


def run_phase1(
    cfg: ExperimentConfig,
    device: torch.device,
    run_dir: Path,
    monitor: DebugMonitor,
) -> Dict[str, Any]:
    print("\n=== [Phase 1] Wave Core Calibration & Kill-Switch ===")
    core = LiquidWaveCore(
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
    ).to(device)

    total_steps = cfg.gate1_on_steps + cfg.gate1_off_steps + 1
    rec = TelemetryRecorder(
        total_steps=total_steps,
        channels=cfg.channels,
        grid_size=cfg.grid_size,
        device=device,
        high_precision_main=cfg.debug,
        record_plasticity=False,
        phase_markers={"killswitch_off": cfg.gate1_on_steps + 1},
        physics_meta={
            "c": float(core.wave_speed.item()),
            "gamma_on": float(core.gamma_on.item()),
            "gamma_off": cfg.gamma_off,
            "alpha": float(core.alpha.item()),
        },
    )
    g1 = run_gate1(core, cfg, device, monitor=monitor, telemetry=rec)
    npz_path, meta_path = rec.finalize_and_save(run_dir, prefix="telemetry_gate1")
    html_path = generate_replay_html(
        npz_path,
        meta_path,
        run_dir / "replay_gate1.html",
        title="SYLA Phase 1 — Gate 1 & Kill-Switch Replay",
    )
    print(
        f"Phase 1 Gate1={'PASS' if g1['passed'] else 'FAIL'} | "
        f"ON mean|S|=[{g1['on_energy_min']:.4f}, {g1['on_energy_max']:.4f}] | "
        f"max|S_60|={g1['final_max_abs']:.3e} | Replay: {html_path}"
    )
    return {"core": core, "gate1": g1, "replay_gate1": html_path}


def run_phase2(
    cfg: ExperimentConfig,
    device: torch.device,
    run_dir: Path,
    monitor: DebugMonitor,
    core: Optional[LiquidWaveCore] = None,
) -> Dict[str, Any]:
    print("\n=== [Phase 2] 3-Stage Selection Protocol (Gates 1, 2, 3) ===")
    if core is None:
        core = LiquidWaveCore(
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
        ).to(device)

    g1 = run_gate1(core, cfg, device, monitor=monitor)
    g2 = run_gate2(core, cfg, device, monitor=monitor)
    g3 = run_gate3(core, cfg, device)

    png_path = plot_gate_diagnostics(g1, g2, g3, run_dir / "gates_report.png")
    print(f"Gate 1: {'PASS' if g1['passed'] else 'FAIL'} (max|S_60|={g1['final_max_abs']:.3e})")
    print(
        f"Gate 2: {'PASS' if g2['passed'] else 'FAIL'} "
        f"(d_stim={g2['d_peak_stim']:.4f}, d_t16={g2['d_t16']:.4f}, d_end={g2['d_final']:.3e})"
    )
    print(
        f"Gate 3: {'PASS' if g3['passed'] else 'FAIL'} "
        f"(EffRank={g3['eff_rank']:.2f}, ValAcc={g3['val_acc']*100:.1f}%, "
        f"TrainAcc={g3['train_acc']*100:.1f}%)"
    )
    print(f"Gate diagnostics saved to: {png_path}")
    return {"gate1": g1, "gate2": g2, "gate3": g3, "gates_png": png_path}


def run_phase3(
    cfg: ExperimentConfig,
    device: torch.device,
    monitor: DebugMonitor,
) -> Dict[str, Any]:
    print("\n=== [Phase 3] Organic Plasticity & Gradient Flow Verification ===")
    core = LiquidWaveCore(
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
    ).to(device)
    plast = OrganicPlasticity(
        channels=cfg.channels,
        grid_size=cfg.grid_size,
        num_slots=cfg.num_slots,
        d_sub=cfg.d_sub,
        theta_thresh_min=cfg.theta_thresh_min,
        theta_thresh_max=cfg.theta_thresh_max,
        hebbian_eta=cfg.hebbian_eta,
        hebbian_gamma=cfg.hebbian_gamma,
    ).to(device)

    B = min(8, cfg.batch_size)
    S_t, S_prev, A_t = core.warmup(B, device, steps=cfg.warmup_steps, monitor=monitor)
    H_t = plast.init_hebbian_state(B, device)

    gen = torch.Generator(device="cpu").manual_seed(cfg.seed + 404)
    P_t = (torch.rand((B, cfg.channels, cfg.grid_size, cfg.grid_size), generator=gen) < cfg.sparsity_ratio).float().to(device)
    U_t = torch.empty((B, cfg.channels, cfg.grid_size, cfg.grid_size)).uniform_(-1.0, 1.0, generator=gen).to(device)

    with torch.no_grad():
        S_probe, S_probe_prev, A_probe = S_t.clone(), S_prev.clone(), A_t.clone()
        for _ in range(5):
            S_probe, A_probe, _ = core.step(S_probe, S_probe_prev, A_probe, P_t, U_t)
            S_probe_prev = S_probe
        plast.calibrate_thresholds(A_probe, quantile=0.70)

    h_list = []
    last_g = None
    for t in range(10):
        S_next, A_next, aux_w = core.step(S_t, S_prev, A_t, P_t, U_t)
        h_k, H_next, aux_p = plast.step(
            S_next,
            A_next,
            H_t,
            tau_loc=cfg.tau_loc_start,
            beta_gate=cfg.beta_gate_start,
            lambda_prune=cfg.lambda_prune_start,
        )
        S_prev, S_t, A_t, H_t = S_t, S_next, A_next, H_next
        h_list.append(h_k)
        last_g = aux_p["g_k"]
        monitor.check_step(
            t,
            S_t,
            S_prev=S_prev,
            A_t=A_t,
            P_t=P_t,
            U_t=U_t,
            g_k=last_g,
            c_sq=float(aux_w["c_sq"].item()),
            phase="phase3",
        )

    loss = torch.stack(h_list).pow(2).mean() + S_t.pow(2).mean()
    loss.backward()

    audit_core = monitor.audit_gradients(core, epoch=0, step=0, print_table=cfg.debug)
    audit_plast = monitor.audit_gradients(plast, epoch=0, step=0, print_table=cfg.debug)
    dead_count = len(audit_core["dead_params"]) + len(audit_plast["dead_params"])
    active_slots = float((last_g > 0.5).float().sum(dim=-1).mean().item())
    passed = not audit_core["has_issues"] and not audit_plast["has_issues"] and active_slots >= 1.0
    print(
        f"Phase 3 Plasticity={'PASS' if passed else 'WARN'} | "
        f"Avg active slots={active_slots:.2f}/{cfg.num_slots} | "
        f"Dead grads={dead_count}"
    )
    return {"passed": passed, "active_slots": active_slots, "dead_grads": dead_count}


def run_phase4(
    cfg: ExperimentConfig,
    device: torch.device,
    run_dir: Path,
    monitor: DebugMonitor,
) -> Dict[str, Any]:
    print("\n=== [Phase 4] End-to-End Sequential Training & Replay ===")
    model = SYLALiquidModel(cfg).to(device)
    x_tr, y_tr = make_delayed_match_dataset(
        cfg.train_samples,
        cfg.seq_len,
        cfg.cue_steps,
        cfg.delay_steps,
        input_dim=cfg.input_dim,
        num_classes=cfg.num_classes,
        seed=cfg.seed + 501,
        proto_seed=cfg.seed,
    )
    x_va, y_va = make_delayed_match_dataset(
        cfg.val_samples,
        cfg.seq_len,
        cfg.cue_steps,
        cfg.delay_steps,
        input_dim=cfg.input_dim,
        num_classes=cfg.num_classes,
        seed=cfg.seed + 502,
        proto_seed=cfg.seed,
    )

    model.calibrate_from_batch(x_tr[: min(16, cfg.train_samples)].to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    epoch_history: List[Dict[str, Any]] = []
    last_grad_records: List[Dict[str, Any]] = []
    step1_dead_grads = 0
    final_loss = 0.0
    val_acc = 0.0

    wandb_run = None
    if cfg.use_wandb:
        try:
            import wandb  # type: ignore

            wandb_run = wandb.init(project="syla-liquid", name=cfg.exp_name, config=cfg.to_dict())
        except Exception as exc:
            print(f"[WARN] wandb unavailable ({exc}); continuing with local tracking.")

    for epoch in range(1, cfg.epochs + 1):
        frac = (epoch - 1) / max(1, cfg.epochs - 1)
        tau_loc = _lerp(cfg.tau_loc_start, cfg.tau_loc_end, frac)
        beta_gate = _lerp(cfg.beta_gate_start, cfg.beta_gate_end, frac)
        lambda_prune = _lerp(cfg.lambda_prune_start, cfg.lambda_prune_end, frac)

        model.train()
        perm = torch.randperm(cfg.train_samples)
        opt.zero_grad()
        running_loss = 0.0
        n_batches = 0
        prune_pcts = []

        for step_idx, start in enumerate(range(0, cfg.train_samples, cfg.batch_size)):
            idx = perm[start : start + cfg.batch_size]
            xb = x_tr[idx].to(device)
            yb = y_tr[idx].to(device)

            logits, metrics = model(
                xb,
                tau_loc=tau_loc,
                beta_gate=beta_gate,
                lambda_prune=lambda_prune,
                monitor=monitor if (epoch == 1 and step_idx == 0) else None,
            )
            ce_loss = F.cross_entropy(logits, yb)
            total_loss = (ce_loss + cfg.lambda_sparse * metrics["sparse_loss"]) / max(1, cfg.grad_accum)
            total_loss.backward()

            if epoch == 1 and step_idx == 0:
                audit = monitor.audit_gradients(model, epoch=epoch, step=step_idx, print_table=cfg.debug)
                last_grad_records = audit["records"]
                step1_dead_grads = len(audit["dead_params"])
                if audit["nan_params"]:
                    raise RuntimeError(f"NaN/Inf gradients on step 1: {audit['nan_params']}")

            is_accum_boundary = ((step_idx + 1) % max(1, cfg.grad_accum) == 0) or (
                start + cfg.batch_size >= cfg.train_samples
            )
            if is_accum_boundary:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=cfg.grad_clip)
                opt.step()
                opt.zero_grad()

            running_loss += float(ce_loss.item())
            n_batches += 1
            if metrics.get("prune_pct") is not None:
                prune_pcts.append(float(metrics["prune_pct"].item()))

        model.eval()
        correct = 0
        with torch.no_grad():
            for start in range(0, cfg.val_samples, cfg.batch_size):
                xb = x_va[start : start + cfg.batch_size].to(device)
                yb = y_va[start : start + cfg.batch_size].to(device)
                logits, _ = model(xb, tau_loc=tau_loc, beta_gate=beta_gate, lambda_prune=lambda_prune)
                correct += int((logits.argmax(dim=-1) == yb).sum().item())
        val_acc = correct / max(1, cfg.val_samples)
        final_loss = running_loss / max(1, n_batches)
        mean_prune = float(np.mean(prune_pcts)) if prune_pcts else 0.0

        epoch_history.append(
            {
                "epoch": epoch,
                "loss": round(final_loss, 6),
                "val_acc": round(val_acc, 4),
                "prune_pct": round(mean_prune, 2),
                "tau_loc": round(tau_loc, 4),
                "beta_gate": round(beta_gate, 2),
                "lambda_prune": round(lambda_prune, 6),
            }
        )
        print(
            f"Epoch {epoch:02d}/{cfg.epochs:02d} | loss={final_loss:.4f} | "
            f"val_acc={val_acc*100:.1f}% | pruned={mean_prune:.1f}% | "
            f"tau={tau_loc:.2f} beta={beta_gate:.1f}"
        )
        if wandb_run is not None:
            wandb_run.log({"epoch": epoch, "loss": final_loss, "val_acc": val_acc, "prune_pct": mean_prune})

    model.eval()
    rec = TelemetryRecorder(
        total_steps=cfg.seq_len,
        channels=cfg.channels,
        grid_size=cfg.grid_size,
        num_slots=cfg.num_slots,
        device=device,
        high_precision_main=cfg.debug,
        record_plasticity=True,
        phase_markers={"cue_end": cfg.cue_steps, "delay_end": min(cfg.cue_steps + cfg.delay_steps, cfg.seq_len)},
        physics_meta={
            "c": float(model.core.wave_speed.item()),
            "gamma_on": float(model.core.gamma_on.item()),
            "gamma_off": cfg.gamma_off,
            "alpha": float(model.core.alpha.item()),
        },
    )
    with torch.no_grad():
        xb = x_va[: min(cfg.batch_size, cfg.val_samples)].to(device)
        _, final_metrics = model(
            xb,
            tau_loc=cfg.tau_loc_end,
            beta_gate=cfg.beta_gate_end,
            lambda_prune=cfg.lambda_prune_end,
            monitor=monitor,
            telemetry=rec,
        )

    npz_path, meta_path = rec.finalize_and_save(run_dir, prefix="telemetry")
    replay_path = generate_replay_html(npz_path, meta_path, run_dir / "replay.html")

    w_eff_np = final_metrics["W_eff"][0].detach().cpu().numpy() if final_metrics.get("W_eff") is not None else None
    gates_kt = rec.subcell_gates[: rec.recorded_steps].cpu().numpy() if rec.subcell_gates is not None else np.zeros((1, cfg.num_slots))
    plast_png = plot_plasticity_report(
        gates_kt=gates_kt,
        w_eff_sample=w_eff_np,
        epoch_history=epoch_history,
        grad_records=last_grad_records,
        output_png_path=run_dir / "plasticity_report.png",
    )

    if wandb_run is not None:
        wandb_run.finish()

    print(f"Replay HTML: {replay_path}")
    print(f"Plasticity report: {plast_png}")
    return {
        "final_loss": final_loss,
        "val_acc": val_acc,
        "dead_grads": step1_dead_grads,
        "epoch_history": epoch_history,
        "replay_html": replay_path,
        "plasticity_png": plast_png,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SYLA-Liquid Experiment Runner")
    parser.add_argument("--profile", choices=["cpu_smoke", "colab_t4", "local_gpu_light"], default="cpu_smoke")
    parser.add_argument("--phase", choices=["1", "2", "3", "4", "all"], default="all")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    parser.add_argument("--channels", type=int, default=None)
    parser.add_argument("--out-dir", type=str, default="runs")
    parser.add_argument("--exp-name", type=str, default="syla_exp")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--debug-level", choices=["off", "basic", "trace", "anomaly"], default="off")
    parser.add_argument("--open-replay", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args(argv)

    cfg = ExperimentConfig.from_profile(
        args.profile,
        device=args.device,
        channels=args.channels,
        out_dir=args.out_dir,
        exp_name=args.exp_name,
        seed=args.seed,
        debug=args.debug,
        debug_level=args.debug_level,
        use_wandb=args.wandb,
    )

    set_seed(cfg.seed)
    from .tracker import resolve_device

    device = resolve_device(cfg.device)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    run_dir = create_run_dir(cfg.out_dir, cfg.exp_name)
    git_commit = get_git_commit()
    dev_info = get_device_info(device)
    save_config(run_dir, cfg, dev_info, git_commit)

    monitor = DebugMonitor(run_dir=run_dir, level=cfg.debug_level, sparsity_limit=cfg.sparsity_ratio)

    summary_row: Dict[str, Any] = {
        "timestamp": run_dir.name.split("_")[0],
        "exp_name": cfg.exp_name,
        "git_commit": git_commit,
        "profile": cfg.profile,
        "device": str(device),
        "channels": cfg.channels,
        "epochs": cfg.epochs,
        "seed": cfg.seed,
        "status": "FAILED",
        "run_dir": str(run_dir),
    }
    detailed_metrics: Dict[str, Any] = {"summary": summary_row}

    last_replay: Optional[Path] = None
    orig_stdout = sys.stdout
    log_handle = open(run_dir / "run.log", "w", encoding="utf-8")
    sys.stdout = _TeeStream(orig_stdout, log_handle)  # type: ignore[assignment]
    t_start = time.perf_counter()

    try:
        print(f"SYLA Run Dir: {run_dir} | profile={cfg.profile} | device={device} | debug={cfg.debug_level}")
        core = None
        if args.phase in ("1", "all"):
            r1 = run_phase1(cfg, device, run_dir, monitor)
            core = r1["core"]
            g1 = r1["gate1"]
            summary_row["gate1_pass"] = g1["passed"]
            summary_row["gate1_max_abs_off"] = f"{g1['final_max_abs']:.3e}"
            detailed_metrics["gate1"] = {
                "passed": g1["passed"],
                "on_energy_min": g1["on_energy_min"],
                "on_energy_max": g1["on_energy_max"],
                "final_max_abs": g1["final_max_abs"],
            }
            last_replay = r1["replay_gate1"]

        if args.phase in ("2", "all"):
            r2 = run_phase2(cfg, device, run_dir, monitor, core=core)
            g1, g2, g3 = r2["gate1"], r2["gate2"], r2["gate3"]
            summary_row["gate1_pass"] = g1["passed"]
            summary_row["gate1_max_abs_off"] = f"{g1['final_max_abs']:.3e}"
            summary_row["gate2_pass"] = g2["passed"]
            summary_row["gate2_d_end"] = f"{g2['d_final']:.3e}"
            summary_row["gate3_effrank"] = round(g3["eff_rank"], 3)
            summary_row["gate3_val_acc"] = round(g3["val_acc"], 4)
            detailed_metrics["gate1"] = {
                "passed": g1["passed"],
                "on_energy_min": g1["on_energy_min"],
                "on_energy_max": g1["on_energy_max"],
                "final_max_abs": g1["final_max_abs"],
            }
            detailed_metrics["gate2"] = {
                "passed": g2["passed"],
                "d_peak_stim": g2["d_peak_stim"],
                "d_t16": g2["d_t16"],
                "d_final": g2["d_final"],
            }
            detailed_metrics["gate3"] = {
                "passed": g3["passed"],
                "eff_rank": g3["eff_rank"],
                "train_acc": g3["train_acc"],
                "val_acc": g3["val_acc"],
            }

        if args.phase in ("3", "all"):
            r3 = run_phase3(cfg, device, monitor)
            summary_row["phase3_pass"] = r3["passed"]
            summary_row["phase3_active_slots"] = round(r3["active_slots"], 2)
            summary_row["dead_grads"] = r3["dead_grads"]
            detailed_metrics["phase3"] = r3

        if args.phase in ("4", "all"):
            r4 = run_phase4(cfg, device, run_dir, monitor)
            summary_row["final_loss"] = round(r4["final_loss"], 5)
            summary_row["val_acc"] = round(r4["val_acc"], 4)
            summary_row["dead_grads"] = int(summary_row.get("dead_grads", 0)) + int(r4["dead_grads"])
            detailed_metrics["phase4"] = {
                "final_loss": r4["final_loss"],
                "val_acc": r4["val_acc"],
                "dead_grads": r4["dead_grads"],
                "epoch_history": r4["epoch_history"],
            }
            last_replay = r4["replay_html"]

        summary_row["status"] = "OK"
    finally:
        summary_row["duration_sec"] = round(time.perf_counter() - t_start, 2)
        if device.type == "cuda" and torch.cuda.is_available():
            summary_row["vram_peak_mb"] = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 2)
        else:
            summary_row["vram_peak_mb"] = 0.0
        save_metrics(run_dir, detailed_metrics)
        monitor.close()
        idx_path = append_index_csv(cfg.out_dir, summary_row)
        print(f"Metrics saved: {run_dir / 'metrics.json'}")
        print(f"Experiment index updated: {idx_path} (status={summary_row['status']})")
        sys.stdout = orig_stdout
        log_handle.close()

    if args.open_replay and last_replay is not None:
        webbrowser.open(last_replay.resolve().as_uri())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
