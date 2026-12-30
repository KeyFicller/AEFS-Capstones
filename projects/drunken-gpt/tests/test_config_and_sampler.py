"""Unit tests for DrunkConfig, calibrated 0-5 drink profiles, and sampling pipeline."""

from __future__ import annotations

import pytest
import torch
from drunken_gpt import (
    DRINK_PROFILES,
    MAX_DRINKS,
    PRESETS,
    DrunkConfig,
    drink_config,
    get_preset,
)
from drunken_gpt.sampler import sample_next_token


class _DummyTokenizer:
    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return "".join(f"<{tid}>" for tid in token_ids)


def test_default_config_is_sober_and_scaling_behaves_monotonically() -> None:
    sober = DrunkConfig(seed=7)
    assert sober.is_sober()

    preset = get_preset("long_island_cocktail")
    assert not preset.config.is_sober()
    assert preset.config.scaled(0.0).is_sober()
    assert preset.config.scaled(0.0).seed == preset.config.seed

    mild = preset.config.scaled(0.5)
    heavy = preset.config.scaled(1.6)
    assert mild.embedding_noise_std < preset.config.embedding_noise_std < heavy.embedding_noise_std
    assert mild.attn_keep_ratio > preset.config.attn_keep_ratio > heavy.attn_keep_ratio
    assert mild.layer_skip_prob < preset.config.layer_skip_prob < heavy.layer_skip_prob


def test_unknown_preset_raises_key_error() -> None:
    assert len(PRESETS) == 9
    with pytest.raises(KeyError):
        get_preset("nonexistent_drink")


def test_all_drink_profiles_progress_strictly_across_five_levels() -> None:
    strength_keys = {
        "embedding": ("embedding_noise_std", False),
        "rope": ("rope_jitter_std", False),
        "attn_sparse_mid": ("attn_keep_ratio", True),
        "attn_no_sink": ("attn_keep_ratio", True),
        "attn_blur": ("attn_temperature", False),
        "layer_skip": ("layer_skip_prob", False),
        "ffn": ("ffn_dropout", False),
        "kv_cache": ("kv_max_len", True),
        "phase": ("kv_noise_std", False),
        "sampling": ("temperature", False),
        "cocktail": ("layer_skip_prob", False),
    }
    assert set(strength_keys) == set(DRINK_PROFILES)

    for profile_id, (attr, decreases) in strength_keys.items():
        lvl0 = drink_config(profile_id, 0, seed=99)
        assert lvl0.is_sober()
        prev = float("inf") if attr == "kv_max_len" else float(getattr(lvl0, attr))
        for level in range(1, MAX_DRINKS + 1):
            cfg = drink_config(profile_id, level, seed=99)
            cur = float(getattr(cfg, attr))
            if decreases:
                assert cur < prev, f"{profile_id} level {level}: {cur} not < {prev}"
            else:
                assert cur > prev, f"{profile_id} level {level}: {cur} not > {prev}"
            prev = cur

    with pytest.raises(ValueError):
        drink_config("embedding", 6)
    with pytest.raises(ValueError):
        drink_config("unknown_profile", 1)


def test_sampler_determinism_and_repetition_penalty_direction() -> None:
    tok = _DummyTokenizer()
    logits = torch.tensor([1.0, 2.0, 2.0, 0.5], dtype=torch.float32)

    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    cfg = DrunkConfig(temperature=0.8, top_k=3, top_p=0.95, logits_noise_std=0.2)
    t1, tel1 = sample_next_token(logits, [1], cfg, tok, generator=g1)
    t2, tel2 = sample_next_token(logits, [1], cfg, tok, generator=g2)
    assert t1 == t2
    assert tel1.selected_prob == tel2.selected_prob
    assert len(tel1.top_candidates) == 4

    # Repetition penalty > 1 suppresses repeated token 1; < 1 boosts repeated token 1
    penalize_cfg = DrunkConfig(temperature=0.05, top_k=0, top_p=1.0, repetition_penalty=1.8)
    _, pen_tel = sample_next_token(
        logits, [1], penalize_cfg, tok, generator=torch.Generator().manual_seed(0)
    )
    assert pen_tel.selected_id == 2

    loop_cfg = DrunkConfig(temperature=0.05, top_k=0, top_p=1.0, repetition_penalty=0.65)
    _, loop_tel = sample_next_token(
        logits, [1], loop_cfg, tok, generator=torch.Generator().manual_seed(0)
    )
    assert loop_tel.selected_id == 1
