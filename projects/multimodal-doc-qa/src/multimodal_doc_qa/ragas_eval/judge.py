"""Judge adapters: the only place in the package that imports ragas / instructor.

The imports are lazy so that importing :mod:`multimodal_doc_qa.ragas_eval` stays cheap and
works in an environment where the optional judge is not installed. ``score_run`` itself never
needs ragas; it takes any callable with the same shape.
"""

from __future__ import annotations

from multimodal_doc_qa.ragas_eval.score import FaithfulnessScorer
from multimodal_doc_qa.ragas_eval.settings import RagasSettings


def deepseek_judge(model: str, *, api_key: str, base_url: str) -> object:
    """A RAGAS judge over DeepSeek's OpenAI-compatible endpoint.

    JSON mode with thinking disabled: RAGAS defaults to instructor's ``TOOLS`` mode, which
    forces ``tool_choice``, and DeepSeek's thinking mode rejects that with a 400.

    ``temperature=0`` is pinned from measurement, not taste: one smoke sample scored
    0.5 / 0.0 / 0.5 / 1.0 across four fresh processes with the default sampling, and
    0.5 four times out of four with it pinned. A judge whose answer moves by half a point
    per run cannot be compared between retrieval arms.
    """
    import instructor
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    client = AsyncOpenAI(api_key=api_key, base_url=base_url)
    return llm_factory(
        model,
        provider="openai",
        client=client,
        mode=instructor.Mode.JSON,
        temperature=0.0,
        extra_body={"thinking": {"type": "disabled"}},
    )


def faithfulness_scorer(judge: object) -> FaithfulnessScorer:
    """Bind RAGAS ``Faithfulness`` to ``judge`` and expose one awaitable per question."""
    from ragas.metrics.collections import Faithfulness

    metric = Faithfulness(llm=judge)

    async def score(question: str, answer: str, contexts: list[str]) -> float:
        result = await metric.ascore(
            user_input=question, response=answer, retrieved_contexts=contexts
        )
        return float(result.value)

    return score


def deepseek_scorer(settings: RagasSettings | None = None) -> FaithfulnessScorer:
    """The default scorer: a Faithfulness metric judged by DeepSeek.

    Same-family judging (the answerer also runs DeepSeek) is a known bias; it is why the
    judge model is recorded in every score header.
    """
    resolved = settings or RagasSettings()
    judge = deepseek_judge(
        resolved.judge_model, api_key=resolved.api_key(), base_url=resolved.judge_base_url
    )
    return faithfulness_scorer(judge)
