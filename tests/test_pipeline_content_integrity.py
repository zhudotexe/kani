"""Content transformations must preserve source messages across prompt renders."""

import random

import pytest

from kani import ChatMessage, ChatRole, PromptPipeline, ToolCall
from kani.parts.text import TextPart


@pytest.mark.parametrize("sep", ["", "\n", " / "])
@pytest.mark.parametrize("parts", [False, True])
@pytest.mark.parametrize("seed", range(20))
def test_repeatable_merge(sep, parts, seed):
    rng = random.Random(seed)
    texts = ["".join(rng.choice("abé字🙂") for _ in range(rng.randrange(1, 7))) for _ in range(rng.randrange(1, 9))]
    msgs = [
        ChatMessage.user([TextPart(content=t, extra={"position": i})]) if parts else ChatMessage.user(t)
        for i, t in enumerate(texts)
    ]
    snapshots = [m.model_dump() for m in msgs]
    pipe = PromptPipeline().merge_consecutive(role=ChatRole.USER, sep=sep)
    for _ in range(3):
        result = pipe(msgs)
        assert len(result) == 1
        assert result[0].text == sep.join(texts)
        if parts:
            assert [p.extra for p in result[0].parts if isinstance(p, TextPart)] == [
                {"position": i} for i in range(len(texts))
            ]
        assert [m.model_dump() for m in msgs] == snapshots


@pytest.mark.parametrize("prefix,suffix", [("", ""), ("[", "]"), ("", "]"), ("[", "")])
@pytest.mark.parametrize("parts", [False, True])
def test_repeatable_wrap(prefix, suffix, parts):
    msg = ChatMessage.user([TextPart(content="hello")]) if parts else ChatMessage.user("hello")
    snapshot = msg.model_dump()
    pipe = PromptPipeline().wrap(prefix=prefix, suffix=suffix)
    for _ in range(3):
        result = pipe([msg])[0]
        assert result.text == prefix + "hello" + suffix
        assert msg.model_dump() == snapshot


@pytest.mark.parametrize("content", [None, "", "text", ["text"], [TextPart(content="text")]])
@pytest.mark.parametrize("formatted", [[None, None], [None, "ok"], ["", None], ["left", "right"]])
def test_format_filtered_calls(content, formatted):
    calls = [ToolCall.from_function("one"), ToolCall.from_function("two")]
    msg = ChatMessage.assistant(content=content, tool_calls=calls)
    snapshot = msg.model_dump()
    by_name = dict(zip(("one", "two"), formatted))
    pipe = PromptPipeline().function_call_fmt(lambda tc: by_name[tc.function.name], prefix="<", sep=",", suffix=">")
    expected_tokens = [t for t in formatted if t is not None]
    for _ in range(2):
        result = pipe([msg])[0]
        if expected_tokens:
            assert result.text == (msg.text or "") + "<" + ",".join(expected_tokens) + ">"
        else:
            assert result.content == content
        assert msg.model_dump() == snapshot


def test_empty_separator_preserves_singleton_metadata():
    msg = ChatMessage.user("hello", name="speaker")
    pipe = PromptPipeline().merge_consecutive(role=ChatRole.USER, sep="")
    assert pipe([msg]) == [msg]


def test_custom_joiner_preserved():
    msg1 = ChatMessage.user("a")
    msg2 = ChatMessage.user("b")
    pipe = PromptPipeline().merge_consecutive(role=ChatRole.USER, joiner=lambda msgs: ":".join(m.text for m in msgs))
    assert pipe([msg1, msg2])[0].text == "a:b"
    with pytest.raises(ValueError):
        PromptPipeline().merge_consecutive(role=ChatRole.USER, sep="", joiner=lambda _: "x")
