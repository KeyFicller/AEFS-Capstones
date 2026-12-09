"""RAGAS grounding scoring for agentic eval runs.

An offline, import-only module: nothing in ingest / ask / eval depends on it, and importing
the package does not import ``ragas`` (the judge adapters load it lazily). Read a run jsonl
written by ``eval --agentic``, score each answer against the OCR text of the pages the loop
actually pulled, write a ``kind="score"`` jsonl next to it::

    from multimodal_doc_qa.ragas_eval import RagasSettings, deepseek_scorer, score_run

    settings = RagasSettings()

    async def main() -> None:
        summary = await score_run(
            run_path,
            questions_path,
            index_path,  # <artifacts>/ocr_index.pt
            out_path,
            deepseek_scorer(settings),
            judge_model=settings.judge_model,
        )

    asyncio.run(main())

The scorer owns an async client bound to the running event loop, so build it inside the
same ``asyncio.run`` that awaits ``score_run`` and score every run there; reusing one scorer
across two ``asyncio.run`` calls fails with ``Event loop is closed``.

``RagasSettings`` reads plain environment variables (``MDQ_RAGAS_*`` and the key named by
``api_key_env``, default ``DEEPSEEK_API_KEY``). This module never loads ``local.env``; a
caller running from a shell where it is not exported must load it first.

The score is a text proxy: a chart's colour encoding cannot be recovered from OCR, so a low
score needs the page text read before it is a verdict on the model.
"""

from multimodal_doc_qa.ragas_eval.judge import (
    deepseek_judge,
    deepseek_scorer,
    faithfulness_scorer,
)
from multimodal_doc_qa.ragas_eval.score import (
    FaithfulnessScorer,
    build_contexts,
    git_commit,
    load_answered_rows,
    load_question_texts,
    page_texts,
    score_run,
)
from multimodal_doc_qa.ragas_eval.settings import RagasSettings

__all__ = [
    "FaithfulnessScorer",
    "RagasSettings",
    "build_contexts",
    "deepseek_judge",
    "deepseek_scorer",
    "faithfulness_scorer",
    "git_commit",
    "load_answered_rows",
    "load_question_texts",
    "page_texts",
    "score_run",
]
