"""Caller-defined label routing. One structured call; no graph, no state."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import Field, create_model

DEFAULT_WINDOW = 3
DEFAULT_PER_TURN_CHARS = 200

_TURN_LABELS = {"human": "User", "ai": "Assistant"}


def _text(content: Any) -> str:
    """Plain text of a message's content: a str, or the text parts of a block list."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text") or "")
    return "\n".join(parts)


def _render(messages: Sequence[BaseMessage], window: int, per_turn_chars: int) -> str:
    """The trailing `window` turns that carry text a human wrote, as a labeled transcript.

    Tool turns and structured parts (images, tool calls) carry no human text and are
    skipped, so they can never reach the structured-output call or consume the window.
    """
    turns: list[tuple[str, str]] = []
    for message in messages:
        label = _TURN_LABELS.get(message.type)
        text = _text(message.content).strip()
        if label and text:
            turns.append((label, text))
    lines = []
    for label, text in turns[-window:]:
        if len(text) > per_turn_chars:
            text = text[:per_turn_chars] + "..."
        lines.append(f"{label}: {text}")
    return "\n\n".join(lines)


@dataclass(frozen=True)
class Category:
    """One caller-defined label: what it means, plus optional few-shot turns."""

    label: str
    description: str
    examples: tuple[str, ...] = ()


@dataclass(frozen=True)
class Rule:
    """A deterministic pre-check on the rendered transcript. The first match wins."""

    label: str
    matches: Callable[[str], bool]


@dataclass(frozen=True)
class Routing:
    """The chosen label and where it came from. `raw` is None on a rule hit."""

    label: str
    raw: Any | None
    source: Literal["rule", "llm"]


def _render_categories(
    categories: Sequence[Category], fallback: str | None, guidance: str | None
) -> str:
    """The label list as prompt text, in the caller's order (so output stays deterministic)."""
    lines = []
    for category in categories:
        line = f'- "{category.label}": {category.description}'
        if category.examples:
            examples = " / ".join(f'"{example}"' for example in category.examples)
            line += f"\n  e.g. {examples}"
        lines.append(line)
    prompt = "Route one user turn into exactly one of these labels.\n\n" + "\n".join(lines)
    if guidance is not None:
        prompt += f"\n\n{guidance}"
    if fallback is not None:
        prompt += f'\n\nChoose a single label. If unsure, choose "{fallback}".'
    return prompt


def _validate(
    categories: Sequence[Category], rules: Sequence[Rule], fallback: str | None
) -> list[str]:
    """Reject a router that could only fail later, at construction time."""
    labels = [category.label for category in categories]
    if not labels:
        raise ValueError("at least one category is required")
    if any(not label.strip() for label in labels):
        raise ValueError("blank category label")
    duplicates = sorted({label for label in labels if labels.count(label) > 1})
    if duplicates:
        raise ValueError(f"duplicate category labels: {duplicates}")
    unknown = [rule.label for rule in rules if rule.label not in labels]
    if unknown:
        raise ValueError(f"rule with unknown label: {unknown}")
    if fallback is not None and fallback not in labels:
        raise ValueError(f"fallback with unknown label: {fallback!r}")
    return labels


class Router:
    """A caller-defined label router. The model is injected; the caller owns it.

    Labels, their criteria, few-shot examples, deterministic rules, the fallback and the
    caller's guidance all come from the caller, so a new routing shape needs no change here.
    """

    def __init__(
        self,
        model: BaseChatModel,
        categories: Sequence[Category],
        *,
        rules: Sequence[Rule] = (),
        fallback: str | None = None,
        guidance: str | None = None,
        window: int = DEFAULT_WINDOW,
        per_turn_chars: int = DEFAULT_PER_TURN_CHARS,
    ) -> None:
        self._labels = _validate(categories, rules, fallback)
        self._prompt = _render_categories(categories, fallback, guidance)
        self._rules = tuple(rules)
        self._window = window
        self._per_turn_chars = per_turn_chars
        schema = create_model(
            "RoutingVerdict",
            label=(
                Literal[tuple(self._labels)],
                Field(description=f"one of: {', '.join(self._labels)}"),
            ),
        )
        self._structured = model.with_structured_output(schema, include_raw=True)

    def route(self, messages: Sequence[BaseMessage]) -> Routing:
        """Rules first (first match wins), else one structured call. Raises on empty input."""
        payload = _render(messages, self._window, self._per_turn_chars)
        if not payload:
            raise ValueError("no human-authored turn to classify")
        for rule in self._rules:
            if rule.matches(payload):
                return Routing(label=rule.label, raw=None, source="rule")
        response = self._structured.invoke(
            [SystemMessage(content=self._prompt), HumanMessage(content=payload)]
        )
        parsed = response["parsed"]
        if parsed is None:
            raise ValueError(f"route parse failed: {response['parsing_error']}")
        return Routing(label=parsed.label, raw=response["raw"], source="llm")
