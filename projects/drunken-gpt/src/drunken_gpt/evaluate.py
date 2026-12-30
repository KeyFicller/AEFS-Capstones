"""Deterministic 0-5 drinks evaluation suite writing `eval/results.jsonl`."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from .config import MAX_DRINKS, DrunkConfig, drink_config
from .engine import DrunkenEngine

FIVE_PAIR_PROMPT = (
    "Copy this line exactly. Output only the line:\n"
    "Apple-17, Banana-42, Grape-83, Melon-26, Orange-59."
)

_PAIR_RE = re.compile(r"[A-Za-z\u4e00-\u9fa5]+-\d+")


@dataclass
class LevelEvalRecord:
    """Measured telemetry and accuracy for one (profile, drink_level) trial."""

    profile_id: str
    drink_level: int
    seed: int | None
    pairs_matched: int
    pairs_total: int
    total_tokens: int
    repeat_4: float
    mean_entropy: float
    mean_attn_kept: float
    kv_evicted_total: int
    text: str


def extract_pairs(text: str) -> list[str]:
    """Extract ordered `<Word>-<Digits>` pairs from text."""
    return _PAIR_RE.findall(text)


def score_five_pairs(prompt: str, output: str) -> tuple[int, int]:
    """Count how many expected pairs from the prompt's target line appear in `output`."""
    lines = prompt.splitlines()
    target_line = lines[1] if len(lines) > 1 else prompt
    expected = extract_pairs(target_line)
    if not expected:
        return 0, 0
    actual = set(extract_pairs(output))
    matched = sum(1 for pair in expected if pair in actual)
    return matched, len(expected)


def fourgram_repeat_rate(text: str) -> float:
    """Compute character 4-gram repetition fraction in [0.0, 1.0]."""
    cleaned = "".join(text.split())
    if len(cleaned) < 4:
        return 0.0
    grams = [cleaned[i : i + 4] for i in range(len(cleaned) - 3)]
    return round(1.0 - (len(set(grams)) / len(grams)), 4)


def evaluate_config(
    engine: DrunkenEngine,
    prompt: str,
    config: DrunkConfig,
    profile_id: str,
    drink_level: int,
    max_new_tokens: int = 80,
) -> LevelEvalRecord:
    """Run one generation under `config` and aggregate accuracy and runtime probes."""
    entropies: list[float] = []
    kept_ratios: list[float] = []
    kv_evicted = 0
    final_text = ""
    total_tokens = 0

    for event in engine.stream_generate(prompt, config=config, max_new_tokens=max_new_tokens):
        if event["type"] == "token":
            sampling = event.get("sampling")
            if isinstance(sampling, dict) and isinstance(sampling.get("entropy"), (int, float)):
                entropies.append(float(sampling["entropy"]))
            probe = event.get("probe")
            if isinstance(probe, dict):
                kept = probe.get("attn_kept_ratio_actual")
                if isinstance(kept, (int, float)):
                    kept_ratios.append(float(kept))
                ev = probe.get("kv_evicted_total")
                if isinstance(ev, int):
                    kv_evicted = ev
        elif event["type"] == "done":
            final_text = str(event.get("text", ""))
            total_tokens = int(event.get("total_tokens", 0))  # type: ignore[call-overload]

    matched, total_pairs = score_five_pairs(prompt, final_text)
    mean_ent = round(sum(entropies) / len(entropies), 3) if entropies else 0.0
    mean_kept = round(sum(kept_ratios) / len(kept_ratios), 3) if kept_ratios else 1.0

    return LevelEvalRecord(
        profile_id=profile_id,
        drink_level=drink_level,
        seed=config.seed,
        pairs_matched=matched,
        pairs_total=total_pairs,
        total_tokens=total_tokens,
        repeat_4=fourgram_repeat_rate(final_text),
        mean_entropy=mean_ent,
        mean_attn_kept=mean_kept,
        kv_evicted_total=kv_evicted,
        text=final_text,
    )


def run_drink_sweep(
    engine: DrunkenEngine,
    profiles: list[str],
    out_path: Path | str,
    prompt: str = FIVE_PAIR_PROMPT,
    seed: int = 42,
    max_new_tokens: int = 80,
) -> list[LevelEvalRecord]:
    """Sweep drink levels 0..5 across `profiles` and write JSONL records to `out_path`."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    records: list[LevelEvalRecord] = []
    sober_record: LevelEvalRecord | None = None

    for profile_id in profiles:
        for level in range(0, MAX_DRINKS + 1):
            if level == 0 and sober_record is not None:
                rec = LevelEvalRecord(
                    profile_id=profile_id,
                    drink_level=0,
                    seed=sober_record.seed,
                    pairs_matched=sober_record.pairs_matched,
                    pairs_total=sober_record.pairs_total,
                    total_tokens=sober_record.total_tokens,
                    repeat_4=sober_record.repeat_4,
                    mean_entropy=sober_record.mean_entropy,
                    mean_attn_kept=sober_record.mean_attn_kept,
                    kv_evicted_total=sober_record.kv_evicted_total,
                    text=sober_record.text,
                )
            else:
                cfg = drink_config(profile_id, level, seed=seed)
                rec = evaluate_config(
                    engine=engine,
                    prompt=prompt,
                    config=cfg,
                    profile_id=profile_id,
                    drink_level=level,
                    max_new_tokens=max_new_tokens,
                )
                if level == 0:
                    sober_record = rec
            records.append(rec)

    lines: list[str] = [
        json.dumps(
            {
                "kind": "run",
                "timestamp": datetime.now(UTC).isoformat(),
                "model": engine.metadata(),
                "prompt": prompt,
                "seed": seed,
                "max_new_tokens": max_new_tokens,
                "profiles": profiles,
            },
            ensure_ascii=False,
        )
    ]
    for rec in records:
        lines.append(json.dumps({"kind": "item", **asdict(rec)}, ensure_ascii=False))

    by_profile: dict[str, list[int]] = {}
    for rec in records:
        by_profile.setdefault(rec.profile_id, []).append(rec.pairs_matched)

    lines.append(
        json.dumps(
            {
                "kind": "summary",
                "pairs_by_profile_0_to_5": by_profile,
                "total_trials": len(records),
            },
            ensure_ascii=False,
        )
    )
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return records
