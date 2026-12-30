"""Unit tests for DrunkenCache, custom attention, forward hooks, and in-memory DrunkenEngine."""

from __future__ import annotations

import torch
from drunken_gpt import DrunkConfig, DrunkenCache, DrunkenEngine
from drunken_gpt.injectors import DrunkInjectorContext, DrunkRuntimeState
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerBase


class _TinyCharTokenizer:
    """Minimal PreTrainedTokenizerBase-compatible stub for synthetic Llama tests."""

    eos_token_id = 0
    chat_template = None

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        del return_tensors
        ids = [1 + (ord(ch) % 30) for ch in text[:16]] or [1]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(chr(97 + (tid % 26)) for tid in token_ids if tid != 0)


def _make_tiny_llama() -> LlamaForCausalLM:
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


def test_drunken_cache_fifo_vs_sink_preserving_eviction() -> None:
    fifo_state = DrunkRuntimeState(
        DrunkConfig(kv_max_len=4, kv_protect_sink=False, kv_sink_tokens=0),
        num_layers=1,
        device=torch.device("cpu"),
    )
    fifo_cache = DrunkenCache(fifo_state)

    sink_state = DrunkRuntimeState(
        DrunkConfig(kv_max_len=4, kv_protect_sink=True, kv_sink_tokens=2),
        num_layers=1,
        device=torch.device("cpu"),
    )
    sink_cache = DrunkenCache(sink_state)

    # Prefill 6 distinct token positions encoded along the feature axis
    k_init = torch.arange(6, dtype=torch.float32).view(1, 1, 6, 1).expand(1, 2, 6, 4).clone()
    v_init = k_init.clone()

    k_fifo, _ = fifo_cache.update(k_init, v_init, 0)
    k_sink, _ = sink_cache.update(k_init, v_init, 0)

    assert k_fifo.shape[-2] == 4
    assert k_fifo[0, 0, :, 0].tolist() == [2.0, 3.0, 4.0, 5.0]
    assert fifo_state.probe.kv_evicted_total == 2

    assert k_sink.shape[-2] == 4
    assert k_sink[0, 0, :, 0].tolist() == [0.0, 1.0, 4.0, 5.0]
    assert sink_state.probe.kv_evicted_total == 2


def test_injector_context_perturbs_forward_and_restores_sober_model() -> None:
    model = _make_tiny_llama()
    orig_impl = model.config._attn_implementation
    x = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long)

    with torch.inference_mode():
        sober_before = model(input_ids=x).logits.clone()

        drunk_cfg = DrunkConfig(
            seed=42,
            embedding_noise_std=0.25,
            rope_jitter_std=0.1,
            attn_keep_ratio=0.4,
            attn_protect_sink=True,
            attn_protect_recent=1,
            attn_temperature=1.8,
            attn_head_dropout=0.25,
            layer_skip_prob=0.5,
            skip_layer_start=0.0,
            skip_layer_end=1.0,
            ffn_dropout=0.2,
            ffn_noise_std=0.1,
        )
        state = DrunkRuntimeState(drunk_cfg, num_layers=4, device=torch.device("cpu"))
        with DrunkInjectorContext(model, state):
            drunk_out = model(input_ids=x).logits.clone()

        sober_after = model(input_ids=x).logits.clone()

    assert model.config._attn_implementation == orig_impl
    assert not torch.allclose(sober_before, drunk_out)
    assert torch.allclose(sober_before, sober_after, atol=1e-6)
    assert len(state.probe.attn_kept_ratios) > 0


def test_engine_stream_generate_phase_gating_and_reproducibility() -> None:
    model = _make_tiny_llama()
    tok: PreTrainedTokenizerBase = _TinyCharTokenizer()  # type: ignore[assignment]
    engine = DrunkenEngine.from_loaded(model, tok, model_id="tiny-synthetic")

    cfg = DrunkConfig(
        seed=11,
        phase_mode="decode_only",
        attn_keep_ratio=0.35,
        attn_protect_recent=1,
        kv_max_len=6,
    )
    events = list(engine.stream_generate("hello world", cfg, max_new_tokens=6))
    token_events = [e for e in events if e["type"] == "token"]
    assert events[-1]["type"] == "done"
    assert len(token_events) >= 1

    # Prefill should stay sober when phase_mode == 'decode_only'
    prefill_probe = token_events[0]["probe"]
    assert isinstance(prefill_probe, dict)
    assert prefill_probe["phase"] == "prefill"
    assert prefill_probe["attn_kept_ratio_actual"] == 1.0

    # Identical seed yields identical output
    out1 = engine.generate("hello world", cfg, max_new_tokens=6)
    out2 = engine.generate("hello world", cfg, max_new_tokens=6)
    assert out1 == out2


def test_engine_handles_prefill_longer_than_kv_max_len_without_nan() -> None:
    model = _make_tiny_llama()
    tok: PreTrainedTokenizerBase = _TinyCharTokenizer()  # type: ignore[assignment]
    engine = DrunkenEngine.from_loaded(model, tok, model_id="tiny-synthetic")

    # Prompt tokenizes to 16 tokens while kv_max_len is 4 (pure FIFO without sink)
    cfg = DrunkConfig(seed=42, kv_max_len=4, kv_protect_sink=False, kv_sink_tokens=0)
    events = list(engine.stream_generate("abcdefghijklmnop", cfg, max_new_tokens=5))
    token_events = [e for e in events if e["type"] == "token"]
    assert len(token_events) == 5
    first_probe = token_events[0]["probe"]
    assert isinstance(first_probe, dict)
    assert first_probe["kv_seq_len"] == 4
    assert first_probe["kv_evicted_total"] == 12
