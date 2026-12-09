"""Read an agentic eval run, score each answer's grounding, append a score jsonl.

Grounding is measured against the OCR text of the pages the agent loop actually pulled, not
against the citation list: cited pages are the answerer's own choice, so scoring only those
inflates the number.
"""

from __future__ import annotations

import json
import logging
import math
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from subprocess import SubprocessError, run

from multimodal_doc_qa.schemas import split_page_id

logger = logging.getLogger(__name__)

FaithfulnessScorer = Callable[[str, str, list[str]], Awaitable[float]]


def git_commit(root: Path) -> str | None:
    """Short HEAD under ``root``, or ``None`` outside a work tree. Never raises.

    Local on purpose: the module must not import from ``multimodal_doc_qa.eval``, so this
    duplicates the pipeline's provenance helper rather than reaching into a private one.
    """
    try:
        done = run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def page_texts(index_path: Path) -> dict[tuple[str, int], str]:
    """One text blob per page from the OCR index, keyed by ``(doc_id, page)``."""
    import torch

    grouped: dict[tuple[str, int], list[str]] = {}
    for doc_id, payload in torch.load(index_path, weights_only=True).items():
        for text, page in payload["chunks"]:
            grouped.setdefault((doc_id, int(page)), []).append(text)
    return {key: "\n".join(parts) for key, parts in grouped.items()}


def build_contexts(
    pool: list[str], texts: dict[tuple[str, int], str]
) -> tuple[list[str], list[str]]:
    """Context strings for ``pool`` page ids, plus the ids that had no text.

    A page with no text contributes an empty context rather than being dropped: "this page
    yielded nothing" is what the judge has to see. Dropping it would hide the gap.
    """
    contexts: list[str] = []
    missing: list[str] = []
    for pid in pool:
        doc_id, page = split_page_id(pid)
        body = texts.get((doc_id, page))
        if body is None:
            missing.append(pid)
            contexts.append("")
        else:
            contexts.append(body)
    return contexts, missing


def load_answered_rows(run_path: Path) -> tuple[dict, list[dict]]:
    """Header and answered question rows of a run file.

    A retrieval-only run is rejected rather than yielding an empty file: no answer was
    generated, so a score file would read as a run that scored nothing.
    """
    header: dict | None = None
    rows: list[dict] = []
    for line in run_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        kind = item.get("kind")
        if kind == "run":
            header = item
        elif kind == "question" and item.get("answer") is not None:
            rows.append(item)
    if header is None:
        raise ValueError(f"no run header in {run_path}")
    if header.get("retrieval_only"):
        raise ValueError(f"{run_path} is a retrieval-only run: there are no answers to score")
    logger.info("loaded %d answered rows from %s", len(rows), run_path.name)
    return header, rows


def load_question_texts(questions_path: Path) -> dict[str, str]:
    """``qid -> question text``. Run rows carry the gold answer but not the question."""
    items = json.loads(questions_path.read_text(encoding="utf-8"))
    return {item["qid"]: item["text"] for item in items}


def _ragas_version() -> str | None:
    """Installed ``ragas`` version, or ``None`` when the optional judge is absent.

    Read from metadata rather than importing: importing ``ragas`` pulls in
    ``langchain-community`` and its deprecation warning for a one-line field.
    """
    try:
        return version("ragas")
    except PackageNotFoundError:
        return None


def _finite(value: float) -> float | None:
    """``None`` for NaN/inf: ``json.dumps`` would emit a bare ``NaN``, which is not JSON."""
    return value if math.isfinite(value) else None


async def score_run(
    run_path: Path,
    questions_path: Path,
    index_path: Path,
    out_path: Path,
    scorer: FaithfulnessScorer,
    *,
    judge_model: str,
    max_seconds: float | None = None,
) -> dict:
    """Score every answered question, appending header, rows and summary to ``out_path``.

    Rows are flushed as written: a mid-run failure must not drop questions already paid for.
    ``max_seconds`` stops the suite and keeps the rows so far; ``stopped_after`` names the
    first question that was not scored.
    """
    _, rows = load_answered_rows(run_path)
    questions = load_question_texts(questions_path)
    texts = page_texts(index_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    scores: list[float] = []
    stopped_after: str | None = None
    started = time.perf_counter()

    with out_path.open("a") as handle:
        handle.write(
            json.dumps(
                {
                    "kind": "score",
                    "source_run": run_path.name,
                    "judge_model": judge_model,
                    "metric": "faithfulness",
                    "context_source": "ocr_index",
                    "n_questions": len(rows),
                    "ragas_version": _ragas_version(),
                    "commit": git_commit(run_path.parent),
                    "date": datetime.now(UTC).isoformat(timespec="seconds"),
                }
            )
            + "\n"
        )
        handle.flush()

        for row in rows:
            qid = str(row["qid"])
            if max_seconds is not None and time.perf_counter() - started >= max_seconds:
                stopped_after = qid
                break

            contexts, missing = build_contexts(row.get("pool") or [], texts)
            question = questions.get(qid)
            if question is None:
                raise KeyError(f"no question text for qid {qid!r} in {questions_path.name}")
            begin = time.perf_counter()
            value = await scorer(question, str(row["answer"]), contexts)
            latency = time.perf_counter() - begin

            score = _finite(value)
            handle.write(
                json.dumps(
                    {
                        "kind": "question",
                        "qid": qid,
                        "faithfulness": score,
                        "contexts_missing_pages": missing,
                        "context_chars": sum(len(text) for text in contexts),
                        "latency_s": round(latency, 3),
                    }
                )
                + "\n"
            )
            handle.flush()
            if score is not None:
                scores.append(score)

        summary = {
            "kind": "summary",
            "n_done": len(scores),
            "n_questions": len(rows),
            "faithfulness": round(sum(scores) / len(scores), 4) if scores else None,
            "stopped_after": stopped_after,
            "elapsed_s": round(time.perf_counter() - started, 3),
        }
        handle.write(json.dumps(summary) + "\n")

    logger.info("scored %d questions into %s", len(scores), out_path)
    return summary
