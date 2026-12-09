from collections import deque
from collections.abc import Sequence

import pytest
from in_context_harness_rl.experiment import run_experiment
from in_context_harness_rl.model import MeteredModel
from in_context_harness_rl.schema import Edit, Harness, Settings, Step, Task
from langchain_core.messages import AIMessage, BaseMessage


class ScriptedChat:
    def __init__(self, responses: list[tuple[str, int]]) -> None:
        self.responses = deque(responses)
        self.messages: list[list[str]] = []

    def invoke(self, messages: Sequence[BaseMessage], **options: object) -> AIMessage:
        self.messages.append([str(message.text) for message in messages])
        text, spend = self.responses.popleft()
        return AIMessage(
            content=text,
            usage_metadata={"input_tokens": spend - 1, "output_tokens": 1, "total_tokens": spend},
        )


TRAIN = (Task(id="train", prompt="Train question", answer="blue"),)
HOLDOUT = (Task(id="test", prompt="Held-out question", answer="green"),)
SEED = Harness(steps=(Step(name="answer", prompt="Answer clearly."),))
CANDIDATE = Harness(
    steps=(Step(name="answer", prompt="Only print the answer."),),
    editor_prompt="Prefer direct answers and stop when the harness is sufficient.",
)
EDIT = Edit(harness=CANDIDATE).model_dump_json()


def test_reward_is_in_context_and_failed_edits_cost_tokens() -> None:
    chat = ScriptedChat(
        [
            ("blue", 20),
            ("{}", 6),
            (EDIT, 10),
            ("blue", 11),
            ('{"harness":null}', 5),
            ("green", 21),
            ("green", 12),
        ]
    )
    report = run_experiment(
        MeteredModel(chat, provider="ollama"), TRAIN, HOLDOUT, SEED, Settings(rounds=3)
    )

    assert report.selected_round == 2
    assert report.training_usage.total == 52
    assert report.stop_reason == "agent_stop"
    assert [round_.status for round_ in report.rounds] == [
        "baseline",
        "invalid",
        "accepted",
        "stop",
    ]
    assert "invalid" in chat.messages[2][-1]
    assert CANDIDATE.editor_prompt in chat.messages[4][0]
    assert all("Held-out question" not in str(messages) for messages in chat.messages[:5])
    assert sum(pair.baseline.passed for pair in report.holdout) == 1
    assert report.holdout[0].token_delta == -9
    assert "Only print the answer." in chat.messages[-1][0]
    assert not chat.responses


def test_completion_beats_cheaper_wrong_answer() -> None:
    chat = ScriptedChat([("blue", 20), (EDIT, 7), ("wrong", 4), ("green", 20), ("green", 20)])
    report = run_experiment(
        MeteredModel(chat, provider="ollama"), TRAIN, HOLDOUT, SEED, Settings(rounds=1)
    )

    assert report.selected_round == 0
    assert report.rounds[-1].status == "rejected"


def test_over_budget_candidate_is_charged_and_never_promoted() -> None:
    chat = ScriptedChat([("blue", 12), (EDIT, 10), ("blue", 12), ("green", 12), ("green", 12)])
    report = run_experiment(
        MeteredModel(chat, provider="ollama"),
        TRAIN,
        HOLDOUT,
        SEED,
        Settings(rounds=3, train_tokens=30),
    )

    assert report.training_usage.total == 34
    assert report.stop_reason == "budget"
    assert report.selected_round == 0
    assert report.rounds[-1].status == "budget"
    assert not chat.responses


def test_split_is_checked_before_model_calls() -> None:
    chat = ScriptedChat([])
    with pytest.raises(ValueError, match="disjoint"):
        run_experiment(
            MeteredModel(chat, provider="ollama"),
            TRAIN,
            (Task(id="different", prompt="  Train  question ", answer="blue"),),
            SEED,
            Settings(rounds=1),
        )


def test_invalid_stage_reference_is_rejected() -> None:
    with pytest.raises(ValueError, match="earlier"):
        Harness(steps=(Step(name="answer", prompt="Answer.", reads=("later",)),))


def test_selected_version_executes_its_own_context_wiring() -> None:
    candidate = Harness(
        steps=(
            Step(name="draft", prompt="Draft the answer."),
            Step(name="final", prompt="Return the checked output.", reads=("draft",)),
        )
    )
    chat = ScriptedChat(
        [
            ("wrong", 4),
            (Edit(harness=candidate).model_dump_json(), 7),
            ("training draft", 5),
            ("blue", 6),
            ("green", 9),
            ("held-out draft", 8),
            ("green", 9),
        ]
    )
    report = run_experiment(
        MeteredModel(chat, provider="ollama"), TRAIN, HOLDOUT, SEED, Settings(rounds=1)
    )

    assert report.selected_round == 1
    assert "training draft" in chat.messages[3][-1]
    assert "held-out draft" in chat.messages[6][-1]
    assert report.holdout[0].candidate.usage.total == 17
