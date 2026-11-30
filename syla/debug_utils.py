"""Debugging, invariant assertions, gradient auditing, and CLI ASCII grid inspection."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn


class DebugMonitor:
    """Runtime invariant checker, crash dumper, trace logger, and gradient auditor."""

    def __init__(
        self,
        run_dir: Optional[Path] = None,
        level: str = "off",
        sparsity_limit: float = 0.15,
    ) -> None:
        self.level = level
        self.enabled = level != "off"
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.sparsity_limit = sparsity_limit
        self._trace_file = None
        self._logger = logging.getLogger(f"syla.debug.{id(self)}")
        self._logger.setLevel(logging.DEBUG if self.enabled else logging.WARNING)
        self._logger.propagate = False

        if self.enabled and self.run_dir is not None:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            if not self._logger.handlers:
                fh = logging.FileHandler(self.run_dir / "debug.log", encoding="utf-8")
                fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
                self._logger.addHandler(fh)
            if self.level in ("trace", "anomaly"):
                self._trace_file = open(self.run_dir / "trace.jsonl", "a", encoding="utf-8")

        if self.level == "anomaly":
            torch.autograd.set_detect_anomaly(True)
            self.log("Autograd anomaly detection ENABLED.")

    def close(self) -> None:
        if self.level == "anomaly":
            torch.autograd.set_detect_anomaly(False)
        if self._trace_file is not None:
            self._trace_file.close()
            self._trace_file = None
        for h in list(self._logger.handlers):
            h.close()
            self._logger.removeHandler(h)

    def log(self, msg: str, level: str = "info") -> None:
        if not self.enabled:
            return
        getattr(self._logger, level, self._logger.info)(msg)

    def _dump_crash(self, step_idx: int, reason: str, arrays: Dict[str, Any]) -> Optional[Path]:
        if self.run_dir is None:
            return None
        dump_path = self.run_dir / f"crash_dump_t{step_idx}.npz"
        np_arrays = {}
        for k, v in arrays.items():
            if isinstance(v, torch.Tensor):
                np_arrays[k] = v.detach().cpu().numpy()
            elif v is not None:
                np_arrays[k] = np.asarray(v)
        np_arrays["reason"] = np.asarray(reason)
        np.savez_compressed(dump_path, **np_arrays)
        self.log(f"CRASH DUMP saved to {dump_path} | reason={reason}", level="error")
        return dump_path

    def _fail(self, step_idx: int, reason: str, arrays: Dict[str, Any]) -> None:
        dump_path = self._dump_crash(step_idx, reason, arrays)
        extra = f" Crash dump: {dump_path}" if dump_path else ""
        raise RuntimeError(f"[DebugMonitor t={step_idx}] {reason}.{extra}")

    @torch.no_grad()
    def check_step(
        self,
        step_idx: int,
        S_t: torch.Tensor,
        S_prev: Optional[torch.Tensor] = None,
        A_t: Optional[torch.Tensor] = None,
        P_t: Optional[torch.Tensor] = None,
        U_t: Optional[torch.Tensor] = None,
        g_k: Optional[torch.Tensor] = None,
        c_sq: Optional[float] = None,
        enforce_sparsity: bool = False,
        phase: str = "step",
    ) -> None:
        """Verify finiteness and physics/sparsity invariants; dump and abort on failure."""
        if not self.enabled:
            return

        payload = {"S_t": S_t, "S_prev": S_prev, "A_t": A_t, "P_t": P_t, "U_t": U_t, "g_k": g_k}

        for name, tensor in (("S_t", S_t), ("A_t", A_t), ("P_t", P_t), ("U_t", U_t), ("g_k", g_k)):
            if tensor is not None and not torch.isfinite(tensor).all():
                self._fail(step_idx, f"Non-finite (NaN/Inf) detected in {name} during {phase}", payload)

        if c_sq is not None and not (0.0 <= float(c_sq) < 0.5):
            self._fail(step_idx, f"CFL condition violated: c^2={c_sq:.6f} >= 0.5", payload)

        if P_t is not None:
            p_min, p_max = float(P_t.min().item()), float(P_t.max().item())
            if p_min < -1e-5 or p_max > 1.0 + 1e-5:
                self._fail(step_idx, f"P_t out of bounds [0, 1]: min={p_min:.4f}, max={p_max:.4f}", payload)
            if enforce_sparsity:
                active_frac = float((P_t > 1e-6).float().mean().item())
                if active_frac > self.sparsity_limit + 1e-3:
                    self._fail(
                        step_idx,
                        f"Sparsity limit exceeded: {active_frac:.4f} > {self.sparsity_limit:.4f}",
                        payload,
                    )

        if U_t is not None:
            u_min, u_max = float(U_t.min().item()), float(U_t.max().item())
            if u_min < -1.0 - 1e-5 or u_max > 1.0 + 1e-5:
                self._fail(step_idx, f"U_t out of bounds [-1, 1]: min={u_min:.4f}, max={u_max:.4f}", payload)

        if g_k is not None:
            g_min, g_max = float(g_k.min().item()), float(g_k.max().item())
            if g_min < -1e-5 or g_max > 1.0 + 1e-5:
                self._fail(step_idx, f"Sub-cell gate g_k out of bounds [0, 1]: [{g_min:.4f}, {g_max:.4f}]", payload)

        if self._trace_file is not None:
            record = {
                "phase": phase,
                "t": int(step_idx),
                "S_mean_abs": float(S_t.abs().mean().item()),
                "S_max_abs": float(S_t.abs().max().item()),
            }
            if A_t is not None:
                record["A_mean"] = float(A_t.mean().item())
                record["A_p70"] = float(torch.quantile(A_t.flatten(), 0.70).item())
            if P_t is not None:
                record["P_sparsity"] = float((P_t > 1e-6).float().mean().item())
            if g_k is not None:
                record["g_active_slots"] = float((g_k > 0.5).float().sum(dim=-1).mean().item())
                record["g_mean"] = float(g_k.mean().item())
            self._trace_file.write(json.dumps(record) + "\n")
            self._trace_file.flush()

    @torch.no_grad()
    def audit_gradients(
        self,
        model: nn.Module,
        epoch: int = 0,
        step: int = 0,
        print_table: bool = True,
    ) -> Dict[str, Any]:
        """Inspect gradients for None, exact zero, or NaN/Inf across all trainable parameters."""
        records: List[Dict[str, Any]] = []
        dead_params: List[str] = []
        nan_params: List[str] = []

        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            p_norm = float(param.norm().item())
            if param.grad is None:
                status = "NONE"
                g_norm = 0.0
                ratio = 0.0
                dead_params.append(name)
            elif not torch.isfinite(param.grad).all():
                status = "NAN_INF"
                g_norm = float("nan")
                ratio = float("nan")
                nan_params.append(name)
            else:
                g_norm = float(param.grad.norm().item())
                ratio = g_norm / (p_norm + 1e-8)
                if g_norm == 0.0:
                    status = "ZERO_GRAD"
                    dead_params.append(name)
                else:
                    status = "OK"
            records.append(
                {
                    "name": name,
                    "shape": list(param.shape),
                    "param_norm": p_norm,
                    "grad_norm": g_norm,
                    "ratio": ratio,
                    "status": status,
                }
            )

        if print_table and self.enabled:
            lines = [f"--- Gradient Audit (epoch={epoch}, step={step}) ---"]
            for r in records:
                lines.append(
                    f"  {r['name']:<38} {str(r['shape']):<18} "
                    f"|p|={r['param_norm']:.3e} |g|={r['grad_norm']:.3e} "
                    f"ratio={r['ratio']:.2e} [{r['status']}]"
                )
            text = "\n".join(lines)
            self.log(text)
            print(text)

        return {
            "records": records,
            "dead_params": dead_params,
            "nan_params": nan_params,
            "has_issues": bool(dead_params or nan_params),
        }


def inspect_npz_ascii(
    npz_path: str | Path,
    t: int = 0,
    channel: int = 0,
    field: str = "main_grid",
) -> str:
    """Render a 16x16 grid slice from a telemetry or crash-dump .npz file as ASCII."""
    with np.load(npz_path, allow_pickle=False) as data:
        if field not in data:
            available = [k for k in data.files]
            raise KeyError(f"Field '{field}' not found in {npz_path}. Available: {available}")
        arr = np.array(data[field])

    if arr.ndim == 4:  # [T, C, H, W]
        t_clamped = max(0, min(t, arr.shape[0] - 1))
        c_clamped = max(0, min(channel, arr.shape[1] - 1))
        grid = arr[t_clamped, c_clamped].astype(np.float32)
    elif arr.ndim == 3:  # [C, H, W] or [T, H, W]
        idx = max(0, min(channel if arr.shape[0] <= 8 else t, arr.shape[0] - 1))
        grid = arr[idx].astype(np.float32)
    else:
        grid = arr.astype(np.float32)

    finite_vals = grid[np.isfinite(grid)]
    if finite_vals.size > 0:
        q25, q50, q75 = np.percentile(finite_vals, [25, 50, 75])
        g_min, g_max, g_mean_abs = float(finite_vals.min()), float(finite_vals.max()), float(np.abs(finite_vals).mean())
        scale = max(float(np.abs(finite_vals).max()), 1e-8)
        signed = g_min < -1e-6
    else:
        q25 = q50 = q75 = g_min = g_max = g_mean_abs = float("nan")
        scale = 1.0
        signed = False

    n_bad = int((~np.isfinite(grid)).sum())
    header = (
        f"Inspect {Path(npz_path).name} | field={field} t={t} c={channel} | "
        f"min={g_min:.4e} q50={q50:.4e} max={g_max:.4e} mean|x|={g_mean_abs:.4e} nonfinite={n_bad}"
    )

    pos_chars = " .:-=+*#%@"
    neg_chars = " .,:;oO0@#"

    rows: List[str] = [header, "+" + "-" * (grid.shape[1] * 2) + "+"]
    for r in range(grid.shape[0]):
        cells = []
        for val in grid[r]:
            fval = float(val)
            if not np.isfinite(fval):
                cells.append(" !")
                continue
            norm = abs(fval) / scale
            idx = min(int(norm * (len(pos_chars) - 1)), len(pos_chars) - 1)
            if signed and fval < -scale * 0.02:
                cells.append(f"-{neg_chars[idx]}")
            elif signed and fval > scale * 0.02:
                cells.append(f"+{pos_chars[idx]}")
            else:
                cells.append(f" {pos_chars[idx]}")
        rows.append("|" + "".join(cells) + "|")
    rows.append("+" + "-" * (grid.shape[1] * 2) + "+")
    rows.append(f"Quartiles: q25={q25:.4e}, q50={q50:.4e}, q75={q75:.4e}")
    return "\n".join(rows)


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Inspect SYLA telemetry or crash_dump .npz in ASCII.")
    parser.add_argument("--inspect", required=True, help="Path to telemetry.npz or crash_dump.npz")
    parser.add_argument("--t", type=int, default=0, help="Timestep index")
    parser.add_argument("--channel", type=int, default=0, help="Channel index")
    parser.add_argument("--field", type=str, default="main_grid", help="Array key inside .npz")
    args = parser.parse_args()
    print(inspect_npz_ascii(args.inspect, t=args.t, channel=args.channel, field=args.field))


if __name__ == "__main__":
    _cli()
