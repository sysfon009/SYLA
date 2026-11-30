"""Persistent experiment tracking: run directories, config/metrics snapshots, and index.csv."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import torch

from .config import ExperimentConfig

INDEX_COLUMNS = [
    "timestamp",
    "exp_name",
    "git_commit",
    "profile",
    "device",
    "channels",
    "epochs",
    "seed",
    "gate1_pass",
    "gate1_max_abs_off",
    "gate2_pass",
    "gate2_d_end",
    "gate3_effrank",
    "gate3_val_acc",
    "phase3_pass",
    "phase3_active_slots",
    "dead_grads",
    "final_loss",
    "val_acc",
    "vram_peak_mb",
    "duration_sec",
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


def save_metrics(run_dir: Path, metrics_payload: Dict[str, Any]) -> Path:
    """Persist structured per-gate and per-epoch metrics inside the run folder."""
    path = run_dir / "metrics.json"
    path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return path


def append_index_csv(root_out_dir: str | Path, row: Dict[str, Any]) -> Path:
    """Append a summary row to <root_out_dir>/index.csv, upgrading schema if columns changed."""
    root = Path(root_out_dir)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "index.csv"

    existing_rows: List[Dict[str, Any]] = []
    rewrite_needed = not csv_path.exists()
    if csv_path.exists():
        with open(csv_path, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            existing_fields = list(reader.fieldnames or [])
            if existing_fields != INDEX_COLUMNS:
                rewrite_needed = True
                existing_rows = list(reader)

    normalized = {col: row.get(col, "") for col in INDEX_COLUMNS}
    if rewrite_needed:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
            writer.writeheader()
            for old in existing_rows:
                writer.writerow({col: old.get(col, "") for col in INDEX_COLUMNS})
            writer.writerow(normalized)
    else:
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
            writer.writerow(normalized)
    return csv_path


def rebuild_index_csv(root_out_dir: str | Path) -> Path:
    """Scan all run subfolders containing config.json/metrics.json and rebuild index.csv."""
    root = Path(root_out_dir)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / "index.csv"

    rows: List[Dict[str, Any]] = []
    for run_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        cfg_file = run_dir / "config.json"
        met_file = run_dir / "metrics.json"
        if not cfg_file.exists() and not met_file.exists():
            continue
        cfg_data = json.loads(cfg_file.read_text(encoding="utf-8")) if cfg_file.exists() else {}
        met_data = json.loads(met_file.read_text(encoding="utf-8")) if met_file.exists() else {}
        summary = met_data.get("summary", {})
        c_dict = cfg_data.get("config", {})
        row = {
            "timestamp": summary.get("timestamp", run_dir.name.split("_")[0]),
            "exp_name": summary.get("exp_name", c_dict.get("exp_name", run_dir.name)),
            "git_commit": summary.get("git_commit", cfg_data.get("git_commit", "")),
            "profile": summary.get("profile", c_dict.get("profile", "")),
            "device": summary.get("device", cfg_data.get("device_info", {}).get("device", "")),
            "channels": summary.get("channels", c_dict.get("channels", "")),
            "epochs": summary.get("epochs", c_dict.get("epochs", "")),
            "seed": summary.get("seed", c_dict.get("seed", "")),
            "gate1_pass": summary.get("gate1_pass", ""),
            "gate1_max_abs_off": summary.get("gate1_max_abs_off", ""),
            "gate2_pass": summary.get("gate2_pass", ""),
            "gate2_d_end": summary.get("gate2_d_end", ""),
            "gate3_effrank": summary.get("gate3_effrank", ""),
            "gate3_val_acc": summary.get("gate3_val_acc", ""),
            "phase3_pass": summary.get("phase3_pass", ""),
            "phase3_active_slots": summary.get("phase3_active_slots", ""),
            "dead_grads": summary.get("dead_grads", ""),
            "final_loss": summary.get("final_loss", ""),
            "val_acc": summary.get("val_acc", ""),
            "vram_peak_mb": summary.get("vram_peak_mb", ""),
            "duration_sec": summary.get("duration_sec", ""),
            "status": summary.get("status", "UNKNOWN"),
            "run_dir": str(run_dir),
        }
        rows.append(row)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=INDEX_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({col: r.get(col, "") for col in INDEX_COLUMNS})
    return csv_path


def _cli() -> None:
    parser = argparse.ArgumentParser(description="SYLA experiment tracker utilities.")
    parser.add_argument("--rebuild", type=str, required=True, help="Rebuild index.csv from run folders in dir")
    args = parser.parse_args()
    out = rebuild_index_csv(args.rebuild)
    print(f"Rebuilt {out}")


if __name__ == "__main__":
    _cli()
