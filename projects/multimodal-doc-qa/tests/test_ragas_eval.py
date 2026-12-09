"""Contract tests for ``multimodal_doc_qa.ragas_eval``. No model, no network, no ragas import."""

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from multimodal_doc_qa.ragas_eval import (
    RagasSettings,
    build_contexts,
    load_answered_rows,
    page_texts,
    score_run,
)


def _write_run(
    path: Path,
    *,
    retrieval_only: bool = False,
    answers: list[str | None] | None = None,
    pool: list[str] | None = None,
) -> None:
    answers = answers if answers is not None else ["an answer"]
    lines: list[dict] = [
        {
            "kind": "run",
            "retrieval_only": retrieval_only,
            "mode": "maxsim",
            "top_k": 5,
            "answerer_model": "deepseek:deepseek-flash",
        }
    ]
    for index, answer in enumerate(answers):
        lines.append(
            {
                "kind": "question",
                "qid": f"doc#1{index}",
                "gold_answer": "gold",
                "answer": answer,
                "pool": pool if pool is not None else ["doc/p000", "doc/p001"],
            }
        )
    lines.append({"kind": "summary", "n_done": len(answers)})
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n")


def _write_questions(path: Path, qids: list[str]) -> None:
    path.write_text(json.dumps([{"qid": qid, "text": f"question {qid}"} for qid in qids]))


def _write_index(path: Path) -> None:
    torch.save(
        {
            "doc": {
                "chunks": [
                    ["first chunk of page one", 0],
                    ["second chunk of page one", 0],
                    ["only chunk of page two", 1],
                ]
            }
        },
        path,
    )


async def _constant_scorer(question: str, answer: str, contexts: list[str]) -> float:
    return 0.5


def _run_score(
    run: Path,
    questions: Path,
    index: Path,
    out: Path,
    *,
    max_seconds: float | None = None,
    scorer=_constant_scorer,
) -> dict:
    return asyncio.run(
        score_run(
            run,
            questions,
            index,
            out,
            scorer,
            judge_model="deepseek-flash",
            max_seconds=max_seconds,
        )
    )


def _out(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    return (
        tmp_path / "run.jsonl",
        tmp_path / "questions.json",
        tmp_path / "index.pt",
        tmp_path / "score.jsonl",
    )


def test_page_texts_joins_the_chunks_of_one_page(tmp_path: Path) -> None:
    index = tmp_path / "index.pt"
    _write_index(index)

    texts = page_texts(index)

    assert texts[("doc", 0)] == "first chunk of page one\nsecond chunk of page one"
    assert texts[("doc", 1)] == "only chunk of page two"


def test_build_contexts_reports_pages_without_text() -> None:
    contexts, missing = build_contexts(["doc/p000", "doc/p007"], {("doc", 0): "page zero"})

    assert contexts == ["page zero", ""]
    assert missing == ["doc/p007"]


def test_load_answered_rows_skips_rows_without_an_answer(tmp_path: Path) -> None:
    run, _, _, _ = _out(tmp_path)
    _write_run(run, answers=["answered", None])

    header, rows = load_answered_rows(run)

    assert header["retrieval_only"] is False
    assert [row["answer"] for row in rows] == ["answered"]


def test_load_answered_rows_rejects_a_retrieval_only_run(tmp_path: Path) -> None:
    run, _, _, _ = _out(tmp_path)
    _write_run(run, retrieval_only=True, answers=[None])

    with pytest.raises(ValueError, match="retrieval-only"):
        load_answered_rows(run)


def test_score_run_writes_header_rows_and_summary(tmp_path: Path) -> None:
    run, questions, index, out = _out(tmp_path)
    _write_run(run, answers=["answer one", "answer two"])
    _write_questions(questions, ["doc#10", "doc#11"])
    _write_index(index)

    summary = _run_score(run, questions, index, out)

    lines = [json.loads(line) for line in out.read_text().splitlines()]
    texts = page_texts(index)
    assert [line["kind"] for line in lines] == ["score", "question", "question", "summary"]
    assert lines[0]["context_source"] == "ocr_index"
    assert lines[0]["metric"] == "faithfulness"
    assert lines[0]["ragas_version"] is not None
    assert lines[1]["faithfulness"] == 0.5
    assert lines[1]["contexts_missing_pages"] == []
    assert lines[1]["context_chars"] == len(texts[("doc", 0)]) + len(texts[("doc", 1)])
    assert summary["n_done"] == 2
    assert summary["faithfulness"] == 0.5


def test_score_run_records_pages_whose_text_is_missing(tmp_path: Path) -> None:
    run, questions, index, out = _out(tmp_path)
    _write_run(run, pool=["doc/p000", "doc/p002"])
    _write_questions(questions, ["doc#10"])
    _write_index(index)

    _run_score(run, questions, index, out)

    scored = json.loads(out.read_text().splitlines()[1])
    assert scored["contexts_missing_pages"] == ["doc/p002"]
    assert scored["context_chars"] == len(page_texts(index)[("doc", 0)])


def test_score_run_appends_instead_of_overwriting(tmp_path: Path) -> None:
    run, questions, index, out = _out(tmp_path)
    _write_run(run)
    _write_questions(questions, ["doc#10"])
    _write_index(index)
    out.write_text('{"kind": "earlier"}\n')

    _run_score(run, questions, index, out)

    assert out.read_text().splitlines()[0] == '{"kind": "earlier"}'


def test_score_run_stops_before_the_first_question_when_time_is_already_spent(
    tmp_path: Path,
) -> None:
    run, questions, index, out = _out(tmp_path)
    _write_run(run)
    _write_questions(questions, ["doc#10"])
    _write_index(index)

    summary = _run_score(run, questions, index, out, max_seconds=0.0)

    assert summary["n_done"] == 0
    assert summary["stopped_after"] == "doc#10"
    assert summary["faithfulness"] is None


def test_score_run_writes_null_when_the_judge_returns_nan(tmp_path: Path) -> None:
    run, questions, index, out = _out(tmp_path)
    _write_run(run)
    _write_questions(questions, ["doc#10"])
    _write_index(index)

    async def nan_scorer(question: str, answer: str, contexts: list[str]) -> float:
        return float("nan")

    _run_score(run, questions, index, out, scorer=nan_scorer)

    scored = json.loads(out.read_text().splitlines()[1])
    assert scored["faithfulness"] is None
    assert "NaN" not in out.read_text()


def test_score_run_names_the_qid_it_cannot_look_up(tmp_path: Path) -> None:
    run, questions, index, out = _out(tmp_path)
    _write_run(run)
    _write_questions(questions, ["doc#99"])
    _write_index(index)

    with pytest.raises(KeyError, match="doc#10"):
        _run_score(run, questions, index, out)


def test_importing_the_package_does_not_import_ragas() -> None:
    """The module is import-only and must stay cheap: no judge is loaded until one is built."""
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, multimodal_doc_qa.ragas_eval; print('ragas' in sys.modules)",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert done.stdout.strip() == "False"


def test_api_key_names_the_variable_when_it_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        RagasSettings().api_key()


def test_settings_use_their_own_environment_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MDQ_RAGAS_JUDGE_MODEL", "some-judge")
    # A pipeline knob must not leak into the judge's settings.
    monkeypatch.setenv("MDQ_JUDGE_MODEL", "wrong-judge")

    assert RagasSettings().judge_model == "some-judge"
