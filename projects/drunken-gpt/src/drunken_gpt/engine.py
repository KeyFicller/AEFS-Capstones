"""DrunkenEngine: Transparent Prefill -> Decode inference engine for local HF models."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Generator
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from .cache import DrunkenCache
from .config import DrunkConfig
from .injectors import DrunkInjectorContext, DrunkRuntimeState
from .sampler import sample_next_token


@dataclass
class LocalModelInfo:
    """Metadata summary of a locally cached Hugging Face CausalLM checkpoint."""

    model_id: str
    architecture: str
    num_layers: int
    num_heads: int
    num_kv_heads: int
    hidden_size: int
    has_chat_template: bool


def _hf_hub_cache_dir() -> Path:
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def discover_local_models() -> list[LocalModelInfo]:
    """Scan local Hugging Face cache for CausalLM models ready to run offline."""
    hub_dir = _hf_hub_cache_dir()
    if not hub_dir.exists():
        return []

    found: list[LocalModelInfo] = []
    for entry in sorted(hub_dir.iterdir()):
        if not entry.is_dir() or not entry.name.startswith("models--"):
            continue
        snapshots_dir = entry / "snapshots"
        if not snapshots_dir.exists():
            continue

        snapshots = sorted(
            [p for p in snapshots_dir.iterdir() if p.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for snap in snapshots:
            cfg_path = snap / "config.json"
            if not cfg_path.exists():
                continue
            has_weights = any(
                any(snap.glob(pat)) for pat in ("*.safetensors", "*.bin", "model*.safetensors*")
            )
            if not has_weights:
                continue
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                continue

            archs = cfg.get("architectures") or []
            arch = str(archs[0] if archs else cfg.get("model_type", "unknown"))
            if not any(tag in arch for tag in ("ForCausalLM", "LMHeadModel")):
                continue

            model_id = entry.name.removeprefix("models--").replace("--", "/", 1)
            tok_cfg_path = snap / "tokenizer_config.json"
            has_chat = False
            if tok_cfg_path.exists():
                try:
                    tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
                    has_chat = bool(tok_cfg.get("chat_template"))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                    has_chat = False

            num_layers = int(cfg.get("num_hidden_layers") or cfg.get("n_layer") or 0)
            num_heads = int(cfg.get("num_attention_heads") or cfg.get("n_head") or 0)
            num_kv_heads = int(cfg.get("num_key_value_heads") or num_heads)
            hidden_size = int(cfg.get("hidden_size") or cfg.get("n_embd") or 0)

            found.append(
                LocalModelInfo(
                    model_id=model_id,
                    architecture=arch,
                    num_layers=num_layers,
                    num_heads=num_heads,
                    num_kv_heads=num_kv_heads,
                    hidden_size=hidden_size,
                    has_chat_template=has_chat,
                )
            )
            break

    def _sort_key(item: LocalModelInfo) -> tuple[int, str]:
        mid = item.model_id.lower()
        score = 0
        if "instruct" in mid or item.has_chat_template:
            score -= 10
        if "qwen2.5" in mid:
            score -= 6
        elif "qwen" in mid or "llama" in mid:
            score -= 4
        if "tiny-random" in mid:
            score += 20
        return (score, item.model_id)

    found.sort(key=_sort_key)
    return found


_DTYPE_ALIASES: dict[str, torch.dtype] = {
    "fp32": torch.float32,
    "float32": torch.float32,
    "fp16": torch.float16,
    "float16": torch.float16,
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
}


def _select_device_and_dtype() -> tuple[torch.device, torch.dtype]:
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def _resolve_dtype(
    dtype: str | torch.dtype | None,
    device: torch.device,
    default_dtype: torch.dtype,
) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, str):
        key = dtype.strip().lower()
        if key not in _DTYPE_ALIASES:
            raise ValueError(f"Unsupported dtype {dtype!r}; choose from {sorted(_DTYPE_ALIASES)}")
        return _DTYPE_ALIASES[key]
    return default_dtype if device.type != "cpu" else torch.float32


class DrunkenEngine:
    """Loads a locally cached HuggingFace CausalLM and runs transparent Prefill -> Decode."""

    def __init__(
        self,
        model_id: str,
        device: str | torch.device | None = None,
        dtype: str | torch.dtype | None = None,
        *,
        _preloaded: tuple[nn.Module, PreTrainedTokenizerBase] | None = None,
    ) -> None:
        self.model_id = model_id
        default_dev, default_dtype = _select_device_and_dtype()
        self.device = torch.device(device) if device is not None else default_dev
        self.dtype = _resolve_dtype(dtype, self.device, default_dtype)

        if _preloaded is not None:
            self.model, self.tokenizer = _preloaded
            self.model.to(device=self.device, dtype=self.dtype)
            self.model.eval()
        else:
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                dtype=self.dtype,
                local_files_only=True,
            )
            self.model.to(self.device)
            self.model.eval()

        cfg = self.model.config
        self.num_layers = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 12)))
        self.num_heads = int(getattr(cfg, "num_attention_heads", getattr(cfg, "n_head", 12)))
        self.num_kv_heads = int(getattr(cfg, "num_key_value_heads", self.num_heads))
        self.hidden_size = int(getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 768)))
        archs = getattr(cfg, "architectures", None) or [getattr(cfg, "model_type", "unknown")]
        self.architecture = str(archs[0])

    @classmethod
    def from_loaded(
        cls,
        model: nn.Module,
        tokenizer: PreTrainedTokenizerBase,
        model_id: str = "in-memory",
        device: str | torch.device = "cpu",
        dtype: str | torch.dtype = torch.float32,
    ) -> DrunkenEngine:
        """Wrap an already-instantiated model and tokenizer (useful for fast unit tests)."""
        return cls(
            model_id=model_id,
            device=device,
            dtype=dtype,
            _preloaded=(model, tokenizer),
        )

    def metadata(self) -> dict[str, object]:
        """Return model architecture and runtime device/dtype metadata."""
        return {
            "model_id": self.model_id,
            "architecture": self.architecture,
            "device": str(self.device),
            "dtype": str(self.dtype).removeprefix("torch."),
            "num_layers": self.num_layers,
            "num_heads": self.num_heads,
            "num_kv_heads": self.num_kv_heads,
            "hidden_size": self.hidden_size,
        }

    def format_prompt(self, prompt: str, system_prompt: str | None = None) -> str:
        """Apply chat template for Instruct models; keep raw text for base models like GPT-2."""
        if getattr(self.tokenizer, "chat_template", None):
            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            except TypeError:
                return str(
                    self.tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
        return prompt

    @torch.inference_mode()
    def stream_generate(
        self,
        prompt: str,
        config: DrunkConfig,
        max_new_tokens: int = 128,
        system_prompt: str | None = None,
    ) -> Generator[dict[str, object], None, None]:
        """Explicit Prefill -> Decode generation loop yielding per-step telemetry events."""
        formatted = self.format_prompt(prompt, system_prompt=system_prompt)
        inputs = self.tokenizer(formatted, return_tensors="pt")
        input_ids = inputs["input_ids"].to(self.device)
        prompt_len = int(input_ids.shape[1])

        state = DrunkRuntimeState(config=config, num_layers=self.num_layers, device=self.device)
        cache = DrunkenCache(state=state)

        # Keep sampling PRNG on CPU so a given seed produces identical token choices across CPU/MPS/CUDA.
        sample_gen = torch.Generator(device="cpu")
        if config.seed is not None:
            sample_gen.manual_seed(config.seed)
        else:
            sample_gen.seed()

        eos_ids = self.tokenizer.eos_token_id
        if isinstance(eos_ids, int):
            eos_set = {eos_ids}
        elif isinstance(eos_ids, (list, tuple, set)):
            eos_set = {int(x) for x in eos_ids}
        else:
            eos_set = set()

        generated_ids: list[int] = []
        prev_decoded = ""

        with DrunkInjectorContext(self.model, state):
            # PHASE 1: PREFILL (process entire prompt in parallel, then apply KV window eviction)
            t0 = time.perf_counter()
            state.begin_step("prefill")
            prefill_pos = torch.arange(
                0, prompt_len, device=self.device, dtype=torch.long
            ).unsqueeze(0)
            cache.defer_eviction = True
            outputs = self.model(
                input_ids=input_ids,
                position_ids=prefill_pos,
                past_key_values=cache,
                use_cache=True,
            )
            cache.defer_eviction = False
            cache.apply_eviction()
            prefill_ms = round((time.perf_counter() - t0) * 1000, 1)

            next_token, sample_tel = sample_next_token(
                logits=outputs.logits[0, -1, :],
                generated_ids=generated_ids,
                config=config,
                tokenizer=self.tokenizer,
                generator=sample_gen,
            )

            if next_token in eos_set:
                yield {
                    "type": "done",
                    "text": "",
                    "total_tokens": 0,
                    "prefill_ms": prefill_ms,
                    "prompt_tokens": prompt_len,
                }
                return

            generated_ids.append(next_token)
            full_decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
            stable_decoded = full_decoded.rstrip("\ufffd")
            delta = stable_decoded[len(prev_decoded) :]
            prev_decoded = stable_decoded

            yield {
                "type": "token",
                "step": 0,
                "phase": "prefill",
                "delta": delta,
                "token_id": next_token,
                "latency_ms": prefill_ms,
                "prompt_tokens": prompt_len,
                "probe": state.probe.summary(),
                "sampling": {
                    "selected_prob": sample_tel.selected_prob,
                    "entropy": sample_tel.entropy,
                    "top_candidates": [asdict(c) for c in sample_tel.top_candidates],
                },
            }

            # PHASE 2: DECODE (autoregressive token-by-token generation)
            for step in range(1, max_new_tokens):
                t_step = time.perf_counter()
                state.begin_step("decode")

                step_input = torch.tensor([[next_token]], device=self.device, dtype=torch.long)
                logical_pos = torch.tensor(
                    [[prompt_len + step - 1]],
                    device=self.device,
                    dtype=torch.long,
                )

                outputs = self.model(
                    input_ids=step_input,
                    position_ids=logical_pos,
                    past_key_values=cache,
                    use_cache=True,
                )
                step_ms = round((time.perf_counter() - t_step) * 1000, 1)

                next_token, sample_tel = sample_next_token(
                    logits=outputs.logits[0, -1, :],
                    generated_ids=generated_ids,
                    config=config,
                    tokenizer=self.tokenizer,
                    generator=sample_gen,
                )

                if next_token in eos_set:
                    break

                generated_ids.append(next_token)
                full_decoded = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                stable_decoded = full_decoded.rstrip("\ufffd")
                delta = stable_decoded[len(prev_decoded) :]
                prev_decoded = stable_decoded

                yield {
                    "type": "token",
                    "step": step,
                    "phase": "decode",
                    "delta": delta,
                    "token_id": next_token,
                    "latency_ms": step_ms,
                    "prompt_tokens": prompt_len,
                    "probe": state.probe.summary(),
                    "sampling": {
                        "selected_prob": sample_tel.selected_prob,
                        "entropy": sample_tel.entropy,
                        "top_candidates": [asdict(c) for c in sample_tel.top_candidates],
                    },
                }

        yield {
            "type": "done",
            "text": prev_decoded,
            "total_tokens": len(generated_ids),
            "prefill_ms": prefill_ms,
            "prompt_tokens": prompt_len,
        }

    def generate(
        self,
        prompt: str,
        config: DrunkConfig | None = None,
        max_new_tokens: int = 128,
        system_prompt: str | None = None,
    ) -> str:
        """Run generation to completion and return the decoded string."""
        cfg = config or DrunkConfig()
        final_text = ""
        for event in self.stream_generate(
            prompt,
            cfg,
            max_new_tokens=max_new_tokens,
            system_prompt=system_prompt,
        ):
            if event["type"] == "done":
                final_text = str(event["text"])
        return final_text
