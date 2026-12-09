"""Console entry point for the harness evolution experiment."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import ValidationError

from in_context_harness_rl.experiment import run_experiment
from in_context_harness_rl.model import DEFAULT_MODEL, build_model
from in_context_harness_rl.schema import BASE_HARNESS, Harness, Settings, Task


def _tasks(path: Path) -> tuple[Task, ...]:
    tasks = []
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                try:
                    tasks.append(Task.model_validate_json(line))
                except ValidationError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
    return tuple(tasks)


def _write_report(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
        temp_path = Path(file.name)
    try:
        temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf-8")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="in-context-harness-rl",
        description="In-context reinforcement learning for self-editing agent harnesses.",
    )
    commands = parser.add_subparsers(dest="command")
    run = commands.add_parser(
        "run", help="Train a harness and evaluate both versions on held-out tasks"
    )
    run.add_argument("--train", type=Path, required=True, help="Training tasks in JSONL format")
    run.add_argument("--holdout", type=Path, required=True, help="Held-out tasks in JSONL format")
    run.add_argument("--output", type=Path, required=True, help="Path for the JSON report")
    run.add_argument("--harness", type=Path, help="Use a custom seed harness JSON")
    run.add_argument("--model", default=DEFAULT_MODEL, help="Model name with provider prefix")
    run.add_argument("--seed", type=int, default=7, help="Sampling seed for Ollama")
    run.add_argument("--rounds", type=int, default=3, help="Maximum number of edit attempts")
    run.add_argument("--train-tokens", type=int, default=16_000)
    run.add_argument("--task-tokens", type=int, default=768)
    run.add_argument("--edit-output-tokens", type=int, default=512)
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0

    inputs = [args.train, args.holdout]
    if args.harness:
        inputs.append(args.harness)
    if args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error("Report path must be different from all input paths")

    try:
        settings = Settings(
            rounds=args.rounds,
            train_tokens=args.train_tokens,
            task_tokens=args.task_tokens,
            edit_output_tokens=args.edit_output_tokens,
        )
        train, holdout = _tasks(args.train), _tasks(args.holdout)
        initial = (
            Harness.model_validate_json(args.harness.read_text(encoding="utf-8"))
            if args.harness
            else BASE_HARNESS
        )
        report = run_experiment(
            build_model(args.model, seed=args.seed), train, holdout, initial, settings
        )
        _write_report(
            args.output, {"model": args.model, "seed": args.seed, **report.model_dump(mode="json")}
        )
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    count = len(report.holdout)
    baseline = sum(pair.baseline.passed for pair in report.holdout)
    evolved = sum(pair.candidate.passed for pair in report.holdout)
    delta = sum(pair.token_delta for pair in report.holdout)
    print(
        f"Round {report.selected_round} selected after {report.training_usage.total} training tokens."
    )
    print(f"Held-out pass: {baseline}/{count} → {evolved}/{count}; token delta: {delta:+d}.")
    print(f"Report: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
