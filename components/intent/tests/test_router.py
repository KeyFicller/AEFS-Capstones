import pytest
from intent import Category, Router, Rule
from langchain_core.messages import AIMessage, HumanMessage


class _StubModel:
    """Records the bound schema and messages, and answers with one canned label."""

    def __init__(self, label: str | None = "chat") -> None:
        self.label = label
        self.schema = None
        self.messages = None
        self.calls = 0

    def with_structured_output(self, schema, include_raw=False):  # noqa: ARG002
        self.schema = schema
        outer = self

        class _Structured:
            def invoke(self, messages):
                outer.calls += 1
                outer.messages = list(messages)
                if outer.label is None:
                    return {"raw": None, "parsed": None, "parsing_error": ValueError("nope")}
                return {
                    "raw": AIMessage(
                        content="",
                        usage_metadata={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
                    ),
                    "parsed": outer.schema(label=outer.label),
                    "parsing_error": None,
                }

        return _Structured()


def _categories() -> list:
    return [Category("chat", "a direct reply suffices"), Category("work", "the tree must change")]


def test_a_blank_category_set_is_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="at least one category"):
        Router(_StubModel(), [])


def test_duplicate_labels_are_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        Router(_StubModel(), [Category("chat", "x"), Category("chat", "y")])


def test_a_blank_label_is_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="blank"):
        Router(_StubModel(), [Category("   ", "x")])


def test_a_rule_with_an_unknown_label_is_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="unknown label"):
        Router(_StubModel(), _categories(), rules=[Rule("typo", lambda payload: True)])


def test_a_fallback_with_an_unknown_label_is_rejected_at_construction() -> None:
    with pytest.raises(ValueError, match="unknown label"):
        Router(_StubModel(), _categories(), fallback="typo")


def test_categories_examples_and_fallback_reach_the_system_prompt() -> None:
    model = _StubModel("work")
    router = Router(
        model,
        [
            Category("chat", "a direct reply suffices", examples=("hi", "thanks")),
            Category("work", "the worktree must change"),
        ],
        fallback="work",
    )

    router.route([HumanMessage(content="?")])

    prompt = model.messages[0].content
    assert prompt.startswith("Route one user turn into exactly one of these labels.")
    assert '"chat": a direct reply suffices' in prompt
    assert 'e.g. "hi" / "thanks"' in prompt
    assert '"work": the worktree must change' in prompt
    assert prompt.endswith('If unsure, choose "work".')


def test_no_fallback_leaves_the_last_sentence_out() -> None:
    model = _StubModel("chat")

    Router(model, _categories()).route([HumanMessage(content="?")])

    assert "If unsure" not in model.messages[0].content


def test_guidance_reaches_the_prompt_before_the_fallback_sentence() -> None:
    model = _StubModel("work")
    router = Router(
        model,
        _categories(),
        fallback="work",
        guidance='A wrong "chat" skips work that was needed.',
    )

    router.route([HumanMessage(content="?")])

    prompt = model.messages[0].content
    assert 'A wrong "chat" skips work that was needed.' in prompt
    assert prompt.index('A wrong "chat"') < prompt.index("If unsure, choose")
    assert "guidance" not in prompt


def test_no_guidance_or_fallback_leaves_only_the_label_list() -> None:
    model = _StubModel("chat")

    Router(model, _categories()).route([HumanMessage(content="?")])

    assert model.messages[0].content.count("\n\n") == 1


def test_the_injected_labels_become_the_output_schema() -> None:
    model = _StubModel("work")

    Router(model, _categories()).route([HumanMessage(content="?")])

    enum = model.schema.model_json_schema()["properties"]["label"]["enum"]
    assert enum == ["chat", "work"]


def test_a_rule_hit_skips_the_model_call_and_carries_no_raw() -> None:
    model = _StubModel("work")
    rules = [Rule("chat", lambda payload: payload.endswith("谢谢"))]

    result = Router(model, _categories(), rules=rules).route([HumanMessage(content="谢谢")])

    assert result.label == "chat"
    assert result.raw is None
    assert result.source == "rule"
    assert model.calls == 0


def test_the_first_matching_rule_wins() -> None:
    rules = [Rule("chat", lambda payload: True), Rule("work", lambda payload: True)]

    result = Router(_StubModel("work"), _categories(), rules=rules).route(
        [HumanMessage(content="?")]
    )

    assert result.label == "chat"


def test_a_miss_falls_through_to_the_model_and_keeps_the_label() -> None:
    model = _StubModel("work")
    rules = [Rule("chat", lambda payload: payload.startswith("hello"))]

    result = Router(model, _categories(), rules=rules).route(
        [HumanMessage(content="fix the parser")]
    )

    assert (result.label, result.source) == ("work", "llm")
    assert result.raw.usage_metadata["total_tokens"] == 3
    assert model.calls == 1


def test_the_rendered_window_is_what_rules_and_the_model_see() -> None:
    model = _StubModel("work")

    Router(model, _categories(), window=1).route(
        [HumanMessage(content="old"), HumanMessage(content="new")]
    )

    assert model.messages[0].type == "system"
    assert model.messages[-1].content == "User: new"


def test_no_human_text_raises_before_any_rule_runs() -> None:
    seen = []
    rules = [Rule("chat", lambda payload: seen.append(payload) or True)]

    with pytest.raises(ValueError, match="no human-authored turn"):
        Router(_StubModel(), _categories(), rules=rules).route([AIMessage(content="")])

    assert seen == []


def test_a_parse_failure_raises_so_the_caller_can_degrade() -> None:
    with pytest.raises(ValueError, match="route parse failed"):
        Router(_StubModel(None), _categories()).route([HumanMessage(content="?")])


# ------------------------------------------------------------ payload shaping


def test_only_the_trailing_window_reaches_the_model() -> None:
    model = _StubModel("work")

    Router(model, _categories(), window=3).route([HumanMessage(content=f"t{i}") for i in range(5)])

    payload = model.messages[-1].content
    assert "t4" in payload and "t3" in payload and "t2" in payload
    assert "t1" not in payload and "t0" not in payload


def test_tool_and_empty_turns_do_not_consume_the_window() -> None:
    from langchain_core.messages import ToolMessage

    model = _StubModel("work")
    messages = [
        HumanMessage(content="old"),
        AIMessage(content="", tool_calls=[{"id": "1", "name": "edit_file", "args": {}}]),
        ToolMessage(content="x" * 50, tool_call_id="1"),
        AIMessage(content="mid"),
        HumanMessage(content="new"),
    ]

    Router(model, _categories(), window=2).route(messages)

    payload = model.messages[-1].content
    assert "mid" in payload and "new" in payload
    assert "old" not in payload
    assert "edit_file" not in payload


def test_the_payload_carries_no_tool_call() -> None:
    model = _StubModel("work")
    messages = [
        AIMessage(content="done", tool_calls=[{"id": "1", "name": "run_shell", "args": {}}]),
        HumanMessage(content="again"),
    ]

    Router(model, _categories()).route(messages)

    assert "run_shell" not in model.messages[-1].content
    assert getattr(model.messages[-1], "tool_calls", None) in (None, [])


def test_a_long_turn_is_truncated_with_a_marker() -> None:
    model = _StubModel("chat")

    Router(model, _categories(), per_turn_chars=10).route([AIMessage(content="x" * 100)])

    payload = model.messages[-1].content
    assert payload.endswith("...")
    assert len(payload) <= len("Assistant: ") + 10 + 3
    assert "x" * 100 not in payload
