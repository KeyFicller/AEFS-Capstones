"""DrunkenCache: Educational subclass of HuggingFace DynamicCache.

Demonstrates how LLM inference engines store, update, corrupt, and evict KV Cache
tensors of shape [batch_size, num_kv_heads, seq_len, head_dim], including the
difference between pure FIFO sliding-window eviction and Sink-preserving eviction
(StreamingLLM).
"""

from __future__ import annotations

import torch
from transformers import DynamicCache

from .injectors.state import DrunkRuntimeState


class DrunkenCache(DynamicCache):
    """DynamicCache with optional KV eviction (FIFO vs StreamingLLM) and cumulative KV noise."""

    def __init__(self, state: DrunkRuntimeState, *, defer_eviction: bool = False) -> None:
        super().__init__()
        self.state = state
        self.defer_eviction = defer_eviction
        self.evicted_tokens_total: int = 0

    def _evict_tensor_pair(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int]:
        cfg = self.state.config
        if cfg.kv_max_len <= 0 or keys.shape[-2] <= cfg.kv_max_len:
            return keys, values, 0

        overflow = int(keys.shape[-2] - cfg.kv_max_len)
        if cfg.kv_protect_sink and 0 < cfg.kv_sink_tokens < cfg.kv_max_len:
            sink = cfg.kv_sink_tokens
            recent = cfg.kv_max_len - sink
            new_k = torch.cat([keys[:, :, :sink, :], keys[:, :, -recent:, :]], dim=-2)
            new_v = torch.cat([values[:, :, :sink, :], values[:, :, -recent:, :]], dim=-2)
        else:
            new_k = keys[:, :, -cfg.kv_max_len :, :]
            new_v = values[:, :, -cfg.kv_max_len :, :]
        return new_k, new_v, overflow

    def apply_eviction(self) -> None:
        """Trim all populated cache layers to `kv_max_len` after a multi-token prefill pass."""
        if not self.state.is_active_in_phase():
            return
        for layer_idx, layer in enumerate(self.layers):
            keys = getattr(layer, "keys", None)
            values = getattr(layer, "values", None)
            if not isinstance(keys, torch.Tensor) or not isinstance(values, torch.Tensor):
                continue
            new_k, new_v, overflow = self._evict_tensor_pair(keys, values)
            if overflow > 0:
                layer.keys = new_k
                layer.values = new_v
                if layer_idx == 0:
                    self.evicted_tokens_total += overflow
            if layer_idx == 0:
                self.state.probe.kv_seq_len = int(layer.keys.shape[-2])
                self.state.probe.kv_evicted_total = self.evicted_tokens_total

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        *args: object,
        **kwargs: object,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append new KV states, then optionally apply historical KV drift and window eviction."""
        incoming_len = int(key_states.shape[-2])
        keys, values = super().update(key_states, value_states, layer_idx, *args, **kwargs)

        cfg = self.state.config
        if self.state.is_active_in_phase():
            # 1. Cumulative KV Noise on single-token decode steps
            if cfg.kv_noise_std > 0.0 and incoming_len == 1 and keys.shape[-2] > 1:
                k_hist = keys[:, :, :-1, :]
                v_hist = values[:, :, :-1, :]
                k_scale = k_hist.detach().float().std().clamp(min=1e-4).to(keys.dtype)
                v_scale = v_hist.detach().float().std().clamp(min=1e-4).to(values.dtype)
                step_factor = cfg.kv_noise_std * 0.15
                k_noise = self.state.randn_like(k_hist) * (step_factor * k_scale)
                v_noise = self.state.randn_like(v_hist) * (step_factor * v_scale)
                keys = torch.cat([k_hist + k_noise, keys[:, :, -1:, :]], dim=-2)
                values = torch.cat([v_hist + v_noise, values[:, :, -1:, :]], dim=-2)
                self.layers[layer_idx].keys = keys
                self.layers[layer_idx].values = values

            # 2. KV Cache Eviction (deferred during prefill when requested by DrunkenEngine)
            if not self.defer_eviction:
                keys, values, overflow = self._evict_tensor_pair(keys, values)
                if overflow > 0:
                    self.layers[layer_idx].keys = keys
                    self.layers[layer_idx].values = values
                    if layer_idx == 0:
                        self.evicted_tokens_total += overflow

        if layer_idx == 0:
            self.state.probe.kv_seq_len = int(keys.shape[-2])
            self.state.probe.kv_evicted_total = self.evicted_tokens_total

        return keys, values
