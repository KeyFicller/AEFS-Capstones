from budget import Budget
from in_context_harness_rl.model import MeteredModel, _R1Chat
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.outputs import Generation, LLMResult


class CompletionStub:
    def generate(self, prompts: list[str], **options: object) -> LLMResult:
        assert len(prompts) == 1
        assert "instruction" in prompts[0] and "task" in prompts[0]
        assert options["raw"] is True
        assert options["reasoning"] is False
        return LLMResult(
            generations=[
                [
                    Generation(
                        text='{"answer":"value"}',
                        generation_info={"prompt_eval_count": 40, "eval_count": 23},
                    )
                ]
            ]
        )


def test_r1_scores_only_final_answer_and_charges_full_generation() -> None:
    budget = Budget(max_tokens=100)
    model = MeteredModel(_R1Chat(CompletionStub()), provider="ollama")
    messages = [SystemMessage(content="instruction"), HumanMessage(content="task")]

    assert model.invoke(messages, (budget,), max_output_tokens=30) == "value"
    assert budget.tokens == 63
    assert budget.output_tokens == 23
