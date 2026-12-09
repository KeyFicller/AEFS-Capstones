"""LangChain adapter that charges every provider response to the active budgets."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

from budget import Budget, usage_from_message
from langchain.chat_models import init_chat_model
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import LLMResult
from langchain_ollama import OllamaLLM
from pydantic import ValidationError

from in_context_harness_rl.schema import Edit, Record, Usage

DEFAULT_MODEL = "ollama:deepseek-r1-distill:1.5b-q3-k-m"
Provider = Literal["ollama", "deepseek"]


class Chat(Protocol):
    def invoke(self, messages: Sequence[BaseMessage], **kwargs: object) -> AIMessage: ...


class _Completion(Protocol):
    def generate(self, prompts: list[str], **kwargs: object) -> LLMResult: ...


class _R1Answer(Record):
    answer: str


@dataclass(frozen=True)
class _R1Chat:
    model: _Completion

    def invoke(self, messages: Sequence[BaseMessage], **kwargs: object) -> AIMessage:
        content = "\n\n".join(str(message.text) for message in messages)
        schema = kwargs.get("format")
        if schema is None:
            content += '\n\nReturn JSON with one key "answer". Its value must be just the answer.'
        prompt = f"<｜User｜>{content}<｜Assistant｜><think>\n\n</think>\n\n"
        requested_options = kwargs.get("options", {})
        if not isinstance(requested_options, dict):
            raise TypeError("Ollama options must be a dictionary")
        options = requested_options.copy()
        options.update(temperature=0.6, stop=["<｜end▁of▁sentence｜>", "<｜User｜>"])
        result = self.model.generate(
            [prompt],
            raw=True,
            reasoning=False,
            format=schema if schema is not None else _R1Answer.model_json_schema(),
            options=options,
        ).generations[0][0]
        counts = result.generation_info or {}
        inputs, outputs = counts.get("prompt_eval_count"), counts.get("eval_count")
        if not isinstance(inputs, int) or not isinstance(outputs, int):
            raise RuntimeError("Ollama completion did not report input/output token usage")
        text = result.text
        if schema is None:
            try:
                text = _R1Answer.model_validate_json(text).answer
            except ValidationError:
                text = ""
        return AIMessage(
            content=text,
            usage_metadata={
                "input_tokens": inputs,
                "output_tokens": outputs,
                "total_tokens": inputs + outputs,
            },
        )


class BudgetExhaustedError(RuntimeError):
    def __init__(self, budget: Budget) -> None:
        super().__init__("Token budget exhausted")
        self.budget = budget


def usage(budget: Budget) -> Usage:
    return Usage(input_tokens=budget.input_tokens, output_tokens=budget.output_tokens)


@dataclass(frozen=True)
class MeteredModel:
    chat: Chat
    provider: Provider
    seed: int = 7

    def invoke(
        self,
        messages: Sequence[BaseMessage],
        budgets: tuple[Budget, ...],
        *,
        max_output_tokens: int,
        edit: bool = False,
    ) -> str:
        for budget in budgets:
            if budget.exhausted():
                raise BudgetExhaustedError(budget)
            if budget.max_tokens is not None:
                max_output_tokens = min(max_output_tokens, budget.max_tokens - budget.tokens)

        options: dict[str, object]
        if self.provider == "ollama":
            options = {
                "options": {
                    "num_predict": max_output_tokens,
                    "num_ctx": 8192,
                    "num_gpu": 0,
                    "seed": self.seed,
                    "temperature": 0,
                },
                "stream": False,
            }
            if edit:
                options["format"] = Edit.model_json_schema()
        else:
            options = {"max_tokens": max_output_tokens}
            if edit:
                options["response_format"] = {"type": "json_object"}

        try:
            response = self.chat.invoke(messages, **options)
        except Exception as exc:
            raise RuntimeError(
                f"{self.provider} request failed without auditable token usage: {exc}"
            ) from exc
        if response.usage_metadata is None or not {"input_tokens", "output_tokens"} <= (
            response.usage_metadata.keys()
        ):
            raise RuntimeError("Model response is missing input/output token usage")
        inputs, outputs, cached = usage_from_message(response)
        if inputs < 1 or outputs < 0:
            raise RuntimeError("Model returned invalid token usage")
        for budget in budgets:
            budget.spend_call()
            budget.apply_usage(input_tokens=inputs, output_tokens=outputs, cache_read_tokens=cached)
        for budget in budgets:
            if budget.max_tokens is not None and budget.tokens > budget.max_tokens:
                raise BudgetExhaustedError(budget)
        return str(response.text).strip()


def build_model(model_id: str, *, seed: int) -> MeteredModel:
    provider, separator, name = model_id.partition(":")
    if not separator or not name:
        raise ValueError("Model must be specified as ollama:<tag> or deepseek:<name>")
    if provider == "ollama":
        if model_id == DEFAULT_MODEL:
            model = OllamaLLM(model=name, cache=False, client_kwargs={"timeout": 90.0})
            return MeteredModel(_R1Chat(model), provider, seed)
        model = init_chat_model(model_id, cache=False, client_kwargs={"timeout": 90.0})
        return MeteredModel(model, provider, seed)
    if provider == "deepseek":
        model = init_chat_model(
            model_id,
            cache=False,
            temperature=0,
            max_retries=0,
            timeout=90,
            extra_body={"thinking": {"type": "disabled"}},
        )
        return MeteredModel(model, provider, seed)
    raise ValueError(f"Unsupported model provider: {provider}")
