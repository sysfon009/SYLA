"""Visualization utilities decoupled from PyTorch autograd graph."""

from .gate_diagnostics import plot_gate_diagnostics
from .plasticity_view import plot_plasticity_report
from .replay_player import generate_replay_html
from .telemetry import TelemetryRecorder

__all__ = [
    "TelemetryRecorder",
    "generate_replay_html",
    "plot_gate_diagnostics",
    "plot_plasticity_report",
]
