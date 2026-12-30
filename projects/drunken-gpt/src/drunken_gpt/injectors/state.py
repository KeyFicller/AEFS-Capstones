"""Runtime state and per-step telemetry shared between engine, cache, and injectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import torch

from ..config import DrunkConfig


@dataclass
class StepProbe:
    """Telemetry collected during a single forward pass (Prefill or one Decode step)."""

    phase: Literal["prefill", "decode"] = "prefill"
    skipped_layers: list[int] = field(default_factory=list)
    attn_kept_ratios: list[float] = field(default_factory=list)
    attn_entropies: list[float] = field(default_factory=list)
    dropped_heads_count: int = 0
    kv_seq_len: int = 0
    kv_evicted_total: int = 0

    def summary(self) -> dict[str, object]:
        """Serialize aggregated step probe metrics into a JSON-friendly dictionary."""
        mean_kept = (
            round(sum(self.attn_kept_ratios) / len(self.attn_kept_ratios), 3)
            if self.attn_kept_ratios
            else 1.0
        )
        mean_attn_ent = (
            round(sum(self.attn_entropies) / len(self.attn_entropies), 3)
            if self.attn_entropies
            else 0.0
        )
        return {
            "phase": self.phase,
            "skipped_layers": self.skipped_layers,
            "skipped_count": len(self.skipped_layers),
            "attn_kept_ratio_actual": mean_kept,
            "attn_entropy": mean_attn_ent,
            "dropped_heads_count": self.dropped_heads_count,
            "kv_seq_len": self.kv_seq_len,
            "kv_evicted_total": self.kv_evicted_total,
        }


class DrunkRuntimeState:
    """Active state read by registered attention and forward hook functions."""

    def __init__(self, config: DrunkConfig, num_layers: int, device: torch.device) -> None:
        self.config = config
        self.num_layers = max(1, num_layers)
        self.device = device
        self.phase: Literal["prefill", "decode"] = "prefill"
        self.probe = StepProbe(phase="prefill")

        self.cpu_gen = torch.Generator(device="cpu")
        if config.seed is not None:
            self.cpu_gen.manual_seed(config.seed)
        else:
            self.cpu_gen.seed()

    def begin_step(self, phase: Literal["prefill", "decode"]) -> None:
        """Reset step-level probe counters before a forward pass."""
        self.phase = phase
        self.probe = StepProbe(phase=phase)

    def is_active_in_phase(self) -> bool:
        """Return True if perturbations are enabled for the current inference phase."""
        if self.config.phase_mode == "both":
            return True
        if self.config.phase_mode == "prefill_only":
            return self.phase == "prefill"
        if self.config.phase_mode == "decode_only":
            return self.phase == "decode"
        return True

    def layer_in_range(self, layer_idx: int, start_frac: float, end_frac: float) -> bool:
        """Check whether `layer_idx` falls inside the normalized [start_frac, end_frac) window."""
        lo = int(start_frac * self.num_layers)
        hi = int(end_frac * self.num_layers)
        if end_frac >= 1.0:
            hi = self.num_layers
        return lo <= layer_idx < max(lo + 1, hi)

    def rand_float(self) -> float:
        """Sample a deterministic uniform scalar in [0, 1)."""
        return float(torch.rand(1, generator=self.cpu_gen).item())

    def randn_like(self, tensor: torch.Tensor) -> torch.Tensor:
        """Sample standard normal noise matching `tensor` shape, device, and dtype."""
        noise = torch.randn(tensor.shape, generator=self.cpu_gen, dtype=torch.float32)
        return noise.to(device=tensor.device, dtype=tensor.dtype)

    def rand_shape(self, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        """Sample uniform [0, 1) tensor on CPU generator and move to target `device`."""
        return torch.rand(shape, generator=self.cpu_gen, dtype=torch.float32).to(device=device)


_ACTIVE_STATE: DrunkRuntimeState | None = None


def set_active_state(state: DrunkRuntimeState | None) -> None:
    """Bind or clear the active single-process runtime state."""
    global _ACTIVE_STATE
    _ACTIVE_STATE = state


def get_active_state() -> DrunkRuntimeState | None:
    """Return the active runtime state if inside a `DrunkInjectorContext`."""
    return _ACTIVE_STATE
