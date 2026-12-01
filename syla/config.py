"""Configuration dataclasses and hardware presets for SYLA-Liquid."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

ProfileName = Literal["cpu_smoke", "colab_t4", "local_gpu_light"]
DebugLevel = Literal["off", "basic", "trace", "anomaly"]


@dataclass
class ExperimentConfig:
    """Central configuration for wave physics, plasticity, training, and debugging."""

    # Preset & execution environment
    profile: str = "cpu_smoke"
    device: str = "auto"  # "auto", "cpu", "cuda"
    seed: int = 42
    out_dir: str = "runs"
    exp_name: str = "syla_exp"
    use_wandb: bool = False

    # Grid & channel dimensions
    grid_size: int = 16
    channels: int = 1

    # Wave physics (Phase 1)
    c_max: float = 0.65
    theta_c_init: float = 1.0  # c ~= 0.475, c^2 ~= 0.226 < 0.4225 < 0.5
    gamma_on_min: float = 0.80
    gamma_on_range: float = 0.19
    theta_gamma_init: float = 1.5  # gamma_on ~= 0.955
    gamma_off: float = 0.50
    alpha_init: float = 0.85
    learnable_alpha: bool = True
    gamma_a: float = 0.90
    warmup_steps: int = 10
    idle_sparsity: float = 0.05

    # Gate evaluation (Phase 2)
    gate1_on_steps: int = 30
    gate1_off_steps: int = 30
    gate2_on_steps: int = 15
    gate2_off_steps: int = 30
    gate3_steps: int = 25
    gate3_samples: int = 512
    gate3_epochs: int = 120
    gate3_batch_size: int = 64
    gate3_lr: float = 5e-2

    # Organic plasticity (Phase 3)
    num_slots: int = 8  # K
    d_sub: int = 32  # D_sub
    tau_loc_start: float = 1.0
    tau_loc_end: float = 0.2
    beta_gate_start: float = 5.0
    beta_gate_end: float = 40.0
    theta_thresh_min: float = 0.5
    theta_thresh_max: float = 1.5
    hebbian_eta: float = 0.50
    hebbian_gamma: float = 0.96
    lambda_prune_start: float = 1e-3
    lambda_prune_end: float = 1e-2

    # Encoder & End-to-End training (Phase 4)
    input_dim: int = 16
    num_classes: int = 8
    sparsity_ratio: float = 0.15
    lambda_sparse: float = 1e-2
    seq_len: int = 30
    cue_steps: int = 8
    delay_steps: int = 16
    batch_size: int = 16
    grad_accum: int = 1
    epochs: int = 10
    train_samples: int = 128
    val_samples: int = 32
    lr: float = 3e-3
    weight_decay: float = 1e-3
    grad_clip: float = 1.0
    checkpoint_every: int = 10
    tbptt_window: int = 25

    # Debugging & telemetry
    debug: bool = False
    debug_level: str = "off"  # "off", "basic", "trace", "anomaly"
    record_full_synapses: bool = False

    @property
    def d_flat(self) -> int:
        return self.channels * self.grid_size * self.grid_size

    @property
    def k_active(self) -> int:
        return max(1, int(self.sparsity_ratio * (self.grid_size * self.grid_size)))

    @classmethod
    def from_profile(cls, profile: str = "cpu_smoke", **overrides) -> "ExperimentConfig":
        """Build a preset configuration and apply any explicit overrides."""
        presets = {
            "cpu_smoke": dict(
                profile="cpu_smoke",
                device="cpu",
                channels=1,
                num_slots=4,
                d_sub=16,
                seq_len=15,
                cue_steps=5,
                delay_steps=6,
                batch_size=4,
                grad_accum=1,
                epochs=2,
                train_samples=32,
                val_samples=16,
                gate3_samples=64,
                gate3_epochs=60,
                checkpoint_every=0,
            ),
            "colab_t4": dict(
                profile="colab_t4",
                device="auto",
                channels=4,
                num_slots=8,
                d_sub=32,
                seq_len=45,
                cue_steps=10,
                delay_steps=25,
                batch_size=32,
                grad_accum=1,
                epochs=20,
                train_samples=1024,
                val_samples=256,
                gate3_samples=1024,
                gate3_epochs=150,
                checkpoint_every=10,
            ),
            "local_gpu_light": dict(
                profile="local_gpu_light",
                device="auto",
                channels=4,
                num_slots=8,
                d_sub=32,
                seq_len=35,
                cue_steps=8,
                delay_steps=18,
                batch_size=16,
                grad_accum=2,
                epochs=10,
                train_samples=128,
                val_samples=32,
                gate3_samples=512,
                gate3_epochs=120,
                checkpoint_every=5,
            ),
        }
        if profile not in presets:
            raise ValueError(f"Unknown profile '{profile}'. Choose from {list(presets.keys())}.")
        params = presets[profile]
        for k, v in overrides.items():
            if v is not None:
                params[k] = v
        cfg = cls(**params)
        if cfg.debug and cfg.debug_level == "off":
            cfg.debug_level = "basic"
        if cfg.debug_level != "off":
            cfg.debug = True
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)
