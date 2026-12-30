"""Unit tests for FastAPI routes, five-pair scoring, sweep JSONL writer, and diagram export."""

from __future__ import annotations

import json
from pathlib import Path

from drunken_gpt import DrunkenEngine
from drunken_gpt.evaluate import (
    FIVE_PAIR_PROMPT,
    fourgram_repeat_rate,
    run_drink_sweep,
    score_five_pairs,
)
from drunken_gpt.viz import write_flow
from drunken_gpt.web.server import app
from fastapi.testclient import TestClient
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerBase


class _StubTokenizer:
    eos_token_id = 0
    chat_template = None

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, object]:
        import torch

        del return_tensors
        ids = [1 + (i % 15) for i in range(max(1, min(len(text), 8)))]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "Apple-17 " * max(1, len(token_ids) // 3)


def test_five_pair_scoring_and_fourgram_repeat() -> None:
    full = "Apple-17, Banana-42, Grape-83, Melon-26, Orange-59."
    assert score_five_pairs(FIVE_PAIR_PROMPT, full) == (5, 5)

    partial_dup = "Orange-59, Apple-17, Apple-17, Wrong-99"
    assert score_five_pairs(FIVE_PAIR_PROMPT, partial_dup) == (2, 5)
    assert score_five_pairs("No pairs here", "Apple-17") == (0, 0)

    assert fourgram_repeat_rate("abc") == 0.0
    assert fourgram_repeat_rate("abcdefgh") == 0.0
    assert fourgram_repeat_rate("abababababab") > 0.5


def test_run_drink_sweep_writes_valid_jsonl_and_viz_writes_png(tmp_path: Path) -> None:
    cfg = LlamaConfig(
        vocab_size=24,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
    )
    model = LlamaForCausalLM(cfg).eval()
    tok: PreTrainedTokenizerBase = _StubTokenizer()  # type: ignore[assignment]
    engine = DrunkenEngine.from_loaded(model, tok, model_id="stub-llama")

    out_jsonl = tmp_path / "results.jsonl"
    records = run_drink_sweep(
        engine=engine,
        profiles=["embedding", "attn_sparse_mid"],
        out_path=out_jsonl,
        seed=42,
        max_new_tokens=6,
    )
    assert len(records) == 12
    rows = [json.loads(line) for line in out_jsonl.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["kind"] == "run"
    assert rows[-1]["kind"] == "summary"
    assert rows[-1]["total_trials"] == 12

    png_path = write_flow(tmp_path / "graph.png")
    assert png_path.exists()
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_fastapi_endpoints_serve_ui_locales_and_presets() -> None:
    client = TestClient(app)

    res_index = client.get("/")
    assert res_index.status_code == 200
    assert "text/html" in res_index.headers["content-type"]

    for lang in ("en", "zh"):
        res_loc = client.get(f"/locales/{lang}.json")
        assert res_loc.status_code == 200
        assert "title" in res_loc.json()

    assert client.get("/locales/fr.json").status_code == 404

    res_presets = client.get("/api/presets")
    assert res_presets.status_code == 200
    assert len(res_presets.json()["presets"]) == 9
