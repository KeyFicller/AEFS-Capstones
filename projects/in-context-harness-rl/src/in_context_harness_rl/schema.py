"""Schemas for tasks, editable harnesses, and experiment reports."""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    computed_field,
    model_validator,
)

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Prompt = Annotated[Text, StringConstraints(max_length=1200)]
StepName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
Positive = Annotated[int, Field(gt=0)]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Task(Record):
    id: Text
    prompt: Text
    answer: Text


class Step(Record):
    name: StepName
    prompt: Prompt
    reads: tuple[StepName, ...] = ()
    max_output_tokens: int = Field(default=128, ge=1, le=1024)


class Harness(Record):
    steps: tuple[Step, ...] = Field(min_length=1, max_length=4)
    editor_prompt: Prompt = (
        "Diagnose errors and remove token waste. Prefer reusable changes that help new tasks."
    )

    @model_validator(mode="after")
    def validate_connections(self) -> Self:
        earlier: set[str] = set()
        for step in self.steps:
            if step.name in earlier:
                raise ValueError(f"Duplicate stage name: {step.name}")
            if not set(step.reads) <= earlier or len(set(step.reads)) != len(step.reads):
                raise ValueError(f"{step.name} must read distinct, earlier stages")
            earlier.add(step.name)
        return self


BASE_HARNESS = Harness(
    steps=(Step(name="answer", prompt="Solve the task. Return only the requested final answer."),)
)


class Edit(Record):
    harness: Harness | None


class Settings(Record):
    rounds: int = Field(default=3, ge=0, le=100)
    train_tokens: Positive = 16_000
    task_tokens: Positive = 768
    edit_output_tokens: Positive = 512


class Usage(Record):
    input_tokens: int = 0
    output_tokens: int = 0

    @computed_field
    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class Trial(Record):
    task_id: str
    passed: bool = False
    status: Literal["scored", "task_budget", "shared_budget"]
    answer: str = ""
    usage: Usage = Usage()


class Round(Record):
    number: int
    status: Literal["baseline", "accepted", "rejected", "invalid", "unchanged", "stop", "budget"]
    candidate: Harness | None = None
    trials: tuple[Trial, ...] = ()
    edit_usage: Usage = Usage()
    detail: str = ""

    @computed_field
    @property
    def passed(self) -> int:
        return sum(trial.passed for trial in self.trials)

    @computed_field
    @property
    def solve_tokens(self) -> int:
        return sum(trial.usage.total for trial in self.trials)


class Pair(Record):
    baseline: Trial
    candidate: Trial

    @computed_field
    @property
    def completion_delta(self) -> int:
        return int(self.candidate.passed) - int(self.baseline.passed)

    @computed_field
    @property
    def token_delta(self) -> int:
        return self.candidate.usage.total - self.baseline.usage.total


class Report(Record):
    settings: Settings
    selected_round: int
    final_harness: Harness
    rounds: tuple[Round, ...]
    training_usage: Usage
    stop_reason: Literal["budget", "agent_stop", "round_limit"]
    holdout: tuple[Pair, ...]
