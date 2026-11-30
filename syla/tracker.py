"""Persistent experiment tracking: run directories, config snapshots, and index.csv."""

from __future__ import annotations

import csv
import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any, Dict

import torch

from .config import ExperimentConfig

INDEX_COLUMNS = [
    "timestamp",
    "exp_name",
    "git_commit",
    "profile",
    "device",
    "seed",
    "gate1_pass",
    "gate2_pass",
    "gate3_effrank",
    "gate3_val_acc",
    "final_loss",
    "val_acc",
    "vram_peak_mb",
    "status",
    "run_dir",
]


def get_git_commit(cwd: Path | None = None) -> str:
    """Return short git commit hash if available, otherwise 'unknown'."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        )
        return out.strip() or "unknown"
    except Exception:
        return "unknown"


def create_run_dir(out_dir: str | Path, exp_name: str) -> Path:
    """Create timestamped run folder inside root out_dir."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in exp_name)
    run_dir = root / f"{ts}_{safe_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def resolve_device(device_spec: str) -> torch.device:
    if device_spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_spec)


def get_device_info(device: torch.device) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index or 0
        props = torch.cuda.get_device_properties(idx)
        info["gpu_name"] = props.name
        info["vram_total_mb"] = round(props.total_memory / (1024 * 1024), 1)
    return info


def save_config(run_dir: Path, cfg: ExperimentConfig, device_info: Dict[str, Any], git_commit: str) -> Path:
    payload = {
        "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "device_info": device_info,
        "config": cfg.to_dict(),
    }
    path = run_dir / "config.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def append_index_csv(root_out_dir: str | Path, row: Dict[str, Any]) -> Path:
    """Append a single summary row to <root_out_dir>/index.csv."""
    root = Path(root_out_dir)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "index.csv"
    write_header = not csv_path.exists()
    normalized = {col: row.get(col, "") for col in INDEX_COLUMNS}
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(normalized)
    return csv_path
