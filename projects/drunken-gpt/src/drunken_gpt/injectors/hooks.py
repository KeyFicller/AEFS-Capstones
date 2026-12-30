"""PyTorch hook-based injectors for Embedding, RoPE, Residual Layer Skipping, and FFN.

Works cleanly across Qwen2 / Qwen2.5 / Qwen3 / Llama / Mistral / Gemma architectures
via a context manager that restores the model to 100% sober state upon exit.
"""

from __future__ import annotations

from collections.abc import Callable
from types import TracebackType

import torch
import torch.nn as nn
from torch.utils.hooks import RemovableHandle

from .attention import DRUNKEN_ATTN_NAME, register_drunken_attention
from .state import DrunkRuntimeState, set_active_state


def _get_backbone(model: nn.Module) -> nn.Module:
    """Return the inner transformer backbone (model.model for Qwen/Llama, model.transformer for GPT2)."""
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module):
        return inner
    transformer = getattr(model, "transformer", None)
    if isinstance(transformer, nn.Module):
        return transformer
    return model


def _get_layers(backbone: nn.Module) -> nn.ModuleList:
    layers = getattr(backbone, "layers", None)
    if isinstance(layers, nn.ModuleList):
        return layers
    blocks = getattr(backbone, "h", None)
    if isinstance(blocks, nn.ModuleList):
        return blocks
    return nn.ModuleList()


class DrunkInjectorContext:
    """Context manager that attaches all configured white-box hooks and drunken attention."""

    def __init__(self, model: nn.Module, state: DrunkRuntimeState) -> None:
        self.model = model
        self.state = state
        self._handles: list[RemovableHandle] = []
        self._orig_attn_impl: str | None = None

    def __enter__(self) -> DrunkInjectorContext:
        register_drunken_attention()
        set_active_state(self.state)

        model_cfg = getattr(self.model, "config", None)
        if model_cfg is not None and hasattr(model_cfg, "_attn_implementation"):
            self._orig_attn_impl = model_cfg._attn_implementation
            model_cfg._attn_implementation = DRUNKEN_ATTN_NAME

        backbone = _get_backbone(self.model)
        cfg = self.state.config

        # 2. Embedding noise hook (sensory blur / semantic drift)
        embed_mod = getattr(backbone, "embed_tokens", None) or getattr(backbone, "wte", None)
        if isinstance(embed_mod, nn.Module) and cfg.embedding_noise_std > 0.0:

            def _embed_hook(
                _module: nn.Module,
                _inp: tuple[object, ...],
                output: torch.Tensor,
            ) -> torch.Tensor:
                if not self.state.is_active_in_phase():
                    return output
                scale = output.detach().float().std().clamp(min=1e-4).to(output.dtype)
                noise = self.state.randn_like(output) * (cfg.embedding_noise_std * scale)
                return output + noise

            self._handles.append(embed_mod.register_forward_hook(_embed_hook))

        # 3. RoPE phase jitter hook (disoriented positional encoding)
        rotary_mod = getattr(backbone, "rotary_emb", None)
        if isinstance(rotary_mod, nn.Module) and cfg.rope_jitter_std > 0.0:

            def _rope_hook(
                _module: nn.Module,
                _inp: tuple[object, ...],
                output: object,
            ) -> object:
                if not self.state.is_active_in_phase():
                    return output
                if (
                    isinstance(output, tuple)
                    and len(output) == 2
                    and isinstance(output[0], torch.Tensor)
                    and isinstance(output[1], torch.Tensor)
                ):
                    cos, sin = output
                    delta = self.state.randn_like(cos) * cfg.rope_jitter_std
                    cos_d = torch.cos(delta)
                    sin_d = torch.sin(delta)
                    new_cos = cos * cos_d - sin * sin_d
                    new_sin = sin * cos_d + cos * sin_d
                    return (new_cos, new_sin)
                return output

            self._handles.append(rotary_mod.register_forward_hook(_rope_hook))

        # 4. Per-layer hooks: Residual Layer Skipping & FFN Perturbation
        layers = _get_layers(backbone)
        for idx, layer in enumerate(layers):
            if cfg.layer_skip_prob > 0.0 and self.state.layer_in_range(
                idx, cfg.skip_layer_start, cfg.skip_layer_end
            ):

                def _make_skip_hook(
                    layer_idx: int,
                ) -> Callable[[nn.Module, tuple[object, ...], object], object]:
                    def _skip_hook(
                        _module: nn.Module,
                        args: tuple[object, ...],
                        output: object,
                    ) -> object:
                        if not self.state.is_active_in_phase():
                            return output
                        if args and self.state.rand_float() < cfg.layer_skip_prob:
                            self.state.probe.skipped_layers.append(layer_idx)
                            residual_in = args[0]
                            if isinstance(output, tuple):
                                return (residual_in, *output[1:])
                            return residual_in
                        return output

                    return _skip_hook

                self._handles.append(layer.register_forward_hook(_make_skip_hook(idx)))

            mlp = getattr(layer, "mlp", None)
            if isinstance(mlp, nn.Module) and (cfg.ffn_dropout > 0.0 or cfg.ffn_noise_std > 0.0):

                def _ffn_hook(
                    _module: nn.Module,
                    _inp: tuple[object, ...],
                    output: torch.Tensor,
                ) -> torch.Tensor:
                    if not self.state.is_active_in_phase():
                        return output
                    out = output
                    if cfg.ffn_dropout > 0.0:
                        mask = (
                            self.state.rand_shape(out.shape, device=out.device) >= cfg.ffn_dropout
                        )
                        scale = max(1.0 - cfg.ffn_dropout, 0.1)
                        out = out * mask.to(out.dtype) / scale
                    if cfg.ffn_noise_std > 0.0:
                        std = out.detach().float().std().clamp(min=1e-4).to(out.dtype)
                        out = out + self.state.randn_like(out) * (cfg.ffn_noise_std * std)
                    return out

                self._handles.append(mlp.register_forward_hook(_ffn_hook))

        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        del exc_type, exc_val, exc_tb
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        model_cfg = getattr(self.model, "config", None)
        if self._orig_attn_impl is not None and model_cfg is not None:
            model_cfg._attn_implementation = self._orig_attn_impl
        set_active_state(None)
