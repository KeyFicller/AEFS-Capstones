"""Run feedback-driven harness evolution and paired held-out evaluation."""

import json
from typing import Literal, TypedDict

from budget import Budget
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from in_context_harness_rl.model import BudgetExhaustedError, MeteredModel, usage
from in_context_harness_rl.schema import Edit, Harness, Pair, Report, Round, Settings, Task, Trial


class TrainingState(TypedDict):
    incumbent: Harness
    selected_round: int
    rounds: tuple[Round, ...]


def _check_split(train: tuple[Task, ...], holdout: tuple[Task, ...]) -> None:
    if not train or not holdout:
        raise ValueError("Training and held-out splits must both contain tasks")

    tasks = train + holdout
    ids = {task.id for task in tasks}
    prompts = {" ".join(task.prompt.split()).casefold() for task in tasks}
    if len(ids) != len(tasks) or len(prompts) != len(tasks):
        raise ValueError("Training and held-out tasks must be unique and disjoint by ID and prompt")


def _solve(
    model: MeteredModel,
    harness: Harness,
    task: Task,
    task_tokens: int,
    shared: Budget | None,
) -> Trial:
    budget = Budget(max_tokens=task_tokens)
    budgets = (budget,) if shared is None else (shared, budget)
    outputs: dict[str, str] = {}
    answer = ""
    try:
        for step in harness.steps:
            prompt = task.prompt
            if step.reads:
                prompt = json.dumps(
                    {
                        "task": task.prompt,
                        "previous_outputs": {source: outputs[source] for source in step.reads},
                    },
                    ensure_ascii=False,
                )
            answer = model.invoke(
                (SystemMessage(content=step.prompt), HumanMessage(content=prompt)),
                budgets,
                max_output_tokens=step.max_output_tokens,
            )
            outputs[step.name] = answer
    except BudgetExhaustedError as exc:
        return Trial(
            task_id=task.id,
            status="shared_budget" if exc.budget is shared else "task_budget",
            usage=usage(budget),
        )

    return Trial(
        task_id=task.id,
        status="scored",
        passed=answer == task.answer,
        answer=answer,
        usage=usage(budget),
    )


def _evaluate(
    model: MeteredModel,
    harness: Harness,
    tasks: tuple[Task, ...],
    task_tokens: int,
    shared: Budget | None = None,
) -> tuple[Trial, ...]:
    return tuple(_solve(model, harness, task, task_tokens, shared) for task in tasks)


def _feedback(
    state: TrainingState, tasks: dict[str, Task], remaining_tokens: int
) -> dict[str, object]:
    recent: list[dict[str, object]] = []
    for round_ in state["rounds"][-3:]:
        failures = [trial for trial in round_.trials if not trial.passed][:3]
        recent.append(
            {
                "round": round_.number,
                "status": round_.status,
                "detail": round_.detail[:240],
                "candidate": round_.candidate.model_dump_json()[:800] if round_.candidate else None,
                "reward": {
                    "completed": round_.passed,
                    "attempted": len(round_.trials),
                    "solve_tokens": round_.solve_tokens,
                    "edit_tokens": round_.edit_usage.total,
                },
                "failures": [
                    {
                        "prompt": tasks[trial.task_id].prompt[:200],
                        "expected": tasks[trial.task_id].answer[:160],
                        "actual": trial.answer[:160],
                        "status": trial.status,
                        "tokens": trial.usage.total,
                    }
                    for trial in failures
                ],
            }
        )
    incumbent = state["rounds"][state["selected_round"]]
    return {
        "remaining_training_tokens": remaining_tokens,
        "incumbent": state["incumbent"].model_dump(),
        "incumbent_reward": {
            "completed": incumbent.passed,
            "solve_tokens": incumbent.solve_tokens,
        },
        "recent_rounds": recent,
    }


def _rank(round_: Round) -> tuple[int, int]:
    return round_.passed, -round_.solve_tokens


def _stop_reason(
    state: TrainingState, budget: Budget, settings: Settings
) -> Literal["budget", "agent_stop", "round_limit"] | None:
    latest = state["rounds"][-1]
    if budget.exhausted() or latest.status == "budget":
        return "budget"
    if latest.status == "stop":
        return "agent_stop"
    if latest.number >= settings.rounds:
        return "round_limit"
    return None


def _train(
    model: MeteredModel,
    tasks: tuple[Task, ...],
    initial: Harness,
    settings: Settings,
    budget: Budget,
) -> TrainingState:
    by_id = {task.id: task for task in tasks}

    def baseline(state: TrainingState) -> dict[str, tuple[Round, ...]]:
        trials = _evaluate(model, state["incumbent"], tasks, settings.task_tokens, budget)
        return {"rounds": (Round(number=0, status="baseline", candidate=initial, trials=trials),)}

    def improve(state: TrainingState) -> TrainingState:
        incumbent = state["incumbent"]
        number = len(state["rounds"])
        edit_budget = Budget()
        content = _feedback(state, by_id, settings.train_tokens - budget.tokens)
        instructions = (
            f"{incumbent.editor_prompt}\n\n"
            "You edit your own task-solving harness. Maximize solved tasks first, then reduce "
            "token use. Return a JSON object with a complete replacement harness, or "
            '{"harness":null} to stop. Each step reads the task and any named earlier outputs. '
            "A harness has steps and editor_prompt. Each step has name, prompt, reads "
            "(a list of earlier step names), and max_output_tokens. The last step supplies "
            "the answer. Each name must be unique. Use as few steps as possible. For a "
            "prompt-only change, keep the existing steps and names. Use generic rules."
        )
        messages = (
            SystemMessage(content=instructions),
            HumanMessage(content=json.dumps(content, ensure_ascii=False)),
        )
        try:
            raw = model.invoke(
                messages,
                (budget, edit_budget),
                max_output_tokens=settings.edit_output_tokens,
                edit=True,
            )
            edit = Edit.model_validate_json(raw)
        except BudgetExhaustedError:
            result = Round(number=number, status="budget", edit_usage=usage(edit_budget))
        except ValidationError as exc:
            result = Round(
                number=number,
                status="invalid",
                edit_usage=usage(edit_budget),
                detail=exc.errors(include_input=False)[0]["msg"],
            )
        else:
            if edit.harness is None:
                result = Round(number=number, status="stop", edit_usage=usage(edit_budget))
            elif edit.harness == incumbent:
                result = Round(
                    number=number,
                    status="unchanged",
                    candidate=incumbent,
                    edit_usage=usage(edit_budget),
                )
            else:
                trials = _evaluate(model, edit.harness, tasks, settings.task_tokens, budget)
                complete = all(trial.status != "shared_budget" for trial in trials)
                result = Round(
                    number=number,
                    status="rejected" if complete else "budget",
                    candidate=edit.harness,
                    trials=trials,
                    edit_usage=usage(edit_budget),
                )
                if complete and _rank(result) > _rank(state["rounds"][state["selected_round"]]):
                    result = result.model_copy(update={"status": "accepted"})
        if result.status == "accepted" and result.candidate is not None:
            incumbent = result.candidate
        return {
            "incumbent": incumbent,
            "selected_round": number if result.status == "accepted" else state["selected_round"],
            "rounds": (*state["rounds"], result),
        }

    def next_node(state: TrainingState) -> Literal["improve", "__end__"]:
        return "improve" if _stop_reason(state, budget, settings) is None else END

    graph = StateGraph(TrainingState)
    graph.add_node("baseline", baseline)
    graph.add_node("improve", improve)
    graph.add_edge(START, "baseline")
    graph.add_conditional_edges("baseline", next_node)
    graph.add_conditional_edges("improve", next_node)
    return graph.compile().invoke(
        {"incumbent": initial, "selected_round": 0, "rounds": ()},
        config={"recursion_limit": settings.rounds + 4},
    )


def run_experiment(
    model: MeteredModel,
    train: tuple[Task, ...],
    holdout: tuple[Task, ...],
    initial: Harness,
    settings: Settings,
) -> Report:
    """Select on training feedback, then compare frozen harnesses on the held-out tasks."""
    _check_split(train, holdout)
    budget = Budget(max_tokens=settings.train_tokens)
    state = _train(model, train, initial, settings, budget)
    original = _evaluate(model, initial, holdout, settings.task_tokens)
    evolved = _evaluate(model, state["incumbent"], holdout, settings.task_tokens)
    return Report(
        settings=settings,
        selected_round=state["selected_round"],
        final_harness=state["incumbent"],
        rounds=state["rounds"],
        training_usage=usage(budget),
        stop_reason=_stop_reason(state, budget, settings) or "round_limit",
        holdout=tuple(
            Pair(baseline=base, candidate=new) for base, new in zip(original, evolved, strict=True)
        ),
    )
