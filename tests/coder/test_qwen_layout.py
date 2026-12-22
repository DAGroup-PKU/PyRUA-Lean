"""The ``qwen`` transcript layout (``pyrualean.coder.qwen_layout``): wrapping, splitting, the
history entry
and the tool calls read from the text."""

from __future__ import annotations

import json

from pyrualean.coder import qwen_layout as ql

CODE = (
    "bowl = robo.segment('the black bowl')\nprint(bowl)\nif "
    "bowl.found:\n    robo.show('cam_head')\n"
)
IMG = {"type": "image"}


def _text(parts):
    return "".join(p["text"] if p["type"] == "text" else "<IMG>" for p in parts)


def test_wrap_matches_the_template_rendering_of_a_tool_message():
    assert ql.wrap('{"a": 1}') == '<tool_response>\n{"a": 1}\n</tool_response>'
    assert ql.wrap("x") == ql.TOOL_RESPONSE_OPEN + "x" + ql.TOOL_RESPONSE_CLOSE


def test_observation_without_images_is_one_text_part_equal_to_wrap():
    parts = ql.observation_parts([('{"stdout": "ok"}', [])], lambda i: IMG)
    assert parts == [{"type": "text", "text": ql.wrap('{"stdout": "ok"}')}]


def test_observation_images_sit_inside_the_block_and_the_content_is_wrapped():
    parts = ql.observation_parts(
        [('{"images": ["a.png", "b.png"]}', ["a", "b"])], lambda i: {"type": "image", "name": i}
    )
    assert [p["type"] for p in parts] == ["text", "image", "image", "text"]
    assert parts[0]["text"] == '<tool_response>\n{"images": ["a.png", "b.png"]}\n'
    assert parts[-1]["text"] == "\n</tool_response>"
    text = _text(parts)
    assert text.startswith("<tool_response>") and text.endswith("</tool_response>")


def test_observation_of_two_results_is_two_blocks_separated_by_a_newline():
    parts = ql.observation_parts([("r1", []), ("r2", ["x"])], lambda i: IMG)
    assert (
        _text(parts)
        == "<tool_response>\nr1\n</tool_response>\n<tool_response>\nr2\n<IMG>\n</tool_response>"
    )


def test_split_reasoning_uses_the_first_closing_tag():
    reasoning, rest = ql.split_reasoning("I think </think> no\n</think>\n\nreply")
    assert reasoning == "I think " and rest == " no\n</think>\n\nreply"
    assert ql.split_reasoning("no tags") == ("", "no tags")
    assert ql.split_reasoning("<think>\nr\n</think>\n\nc") == ("r", "c")


def test_xml_form_roundtrip():
    text = "I will locate the bowl first.\n" + ql.format_tool_call("python", {"code": CODE})
    calls = ql.parse_tool_calls(text)
    assert len(calls) == 1 and calls[0]["function"]["name"] == "python"
    assert json.loads(calls[0]["function"]["arguments"]) == {"code": CODE}
    assert calls[0]["id"].startswith("call_") and calls[0]["type"] == "function"


def test_calls_missing_required_arguments_are_dropped():
    assert ql.parse_tool_calls("<tool_call>\n<function=python>\n</function>\n</tool_call>") == []
    assert ql.parse_tool_calls(ql.format_tool_call("finish", {"summary": "s"})) == []
    (call,) = ql.parse_tool_calls(ql.format_tool_call("finish", {"status": "failure"}))
    assert json.loads(call["function"]["arguments"]) == {"status": "failure"}
    assert ql.REQUIRED_ARGUMENTS == {"python": ("code",), "finish": ("status",)}


def test_hermes_json_form_is_accepted():
    (call,) = ql.parse_tool_calls(
        '<tool_call>\n{"name": "python", "arguments": {"code": "print(1)"}}\n</tool_call>'
    )
    assert json.loads(call["function"]["arguments"]) == {"code": "print(1)"}
    # the XML form wins when a reply has both
    both = (
        ql.format_tool_call("finish", {"status": "stuck"})
        + '<tool_call>{"name": "python", "arguments": {}}</tool_call>'
    )
    assert [c["function"]["name"] for c in ql.parse_tool_calls(both)] == ["finish"]


def test_strip_thinking_keeps_only_what_follows_the_first_closing_tag():
    text = (
        "Let me plan. Maybe "
        + ql.format_tool_call("python", {"code": "robo.home()"})
        + " no, wrong.\n"
        "</think>\n\nLocating the bowl first.\n"
        + ql.format_tool_call("python", {"code": "print('real')"})
    )
    (call,) = ql.parse_tool_calls(ql.strip_thinking(text))
    assert json.loads(call["function"]["arguments"]) == {"code": "print('real')"}
    assert ql.strip_thinking("<think>still thinking about it") == ""
    assert ql.strip_thinking("<think>hmm</think>I am done.") == "I am done."


def test_thinking_off_reads_a_reply_without_a_closing_tag():
    # enable_thinking=false: the generation prompt already closed the empty think block, so a reply
    # carries no </think>; with thinking on the same text is a reply cut mid-reasoning (no call)
    text = "Locating the bowl first.\n\n" + ql.format_tool_call("python", {"code": "print(1)"})
    off = ql.strip_thinking(text, thinking=False)
    assert off.startswith("Locating the bowl first.")
    assert [c["function"]["name"] for c in ql.parse_tool_calls(off)] == ["python"]
    assert ql.strip_thinking(text) == "" and ql.parse_tool_calls(ql.strip_thinking(text)) == []
    # a stray closing tag is still honoured
    stray = ql.strip_thinking("hmm\n</think>\n\n" + text, thinking=False)
    assert stray.startswith("Locating the bowl first.") and "hmm" not in stray
    assert ql.parse_tool_calls(stray)[0]["function"]["name"] == "python"


def test_assistant_message_fields_puts_the_reasoning_in_its_field():
    assert ql.assistant_message_fields("  r \n", "\n\ntext\n") == {
        "role": "assistant",
        "content": "text",
        "reasoning_content": "r",
    }
    assert ql.assistant_message_fields(None, "text") == {"role": "assistant", "content": "text"}
    assert ql.assistant_message_fields("", None) == {"role": "assistant", "content": ""}


# -- the two modes: one rule for a raw reply ---------------------------------------------------


def test_split_reply_thinking_on_cuts_at_the_first_closing_tag_and_keeps_open_reasoning():
    from pyrualean.coder.qwen_layout import split_reply

    assert split_reply("plan\n</think>\n\n<tool_call>x</tool_call>") == (
        "plan\n",
        "\n\n<tool_call>x</tool_call>",
        True,
    )
    # a call written inside the still-open block is reasoning, not a call
    assert split_reply("plan\n<tool_call>x</tool_call>") == (
        "plan\n<tool_call>x</tool_call>",
        "",
        False,
    )
    assert split_reply("cut mid-thou") == ("cut mid-thou", "", False)
    assert (
        split_reply("<think>\nplan\n</think>\n\nok")[0] == "\nplan\n"
    )  # a template that does not pre-open <think>
    assert split_reply("plain <tool_call>x</tool_call>", thinking=False) == (
        "",
        "plain <tool_call>x</tool_call>",
        True,
    )


def test_strip_thinking_agrees_with_split_reply_on_what_may_run():
    from pyrualean.coder.qwen_layout import parse_tool_calls, strip_thinking

    call = (
        "<tool_call>\n<function=python>\n<parameter=code>\n"
        "print(1)\n</parameter>\n</function>\n</tool_call>"
    )
    assert parse_tool_calls(strip_thinking("plan\n</think>\n\n" + call))
    assert not parse_tool_calls(strip_thinking("plan\n" + call))  # never closed: nothing runs
    assert parse_tool_calls(strip_thinking(call, thinking=False))
    assert parse_tool_calls(strip_thinking("stray</think>" + call, thinking=False))


def test_history_fields_is_the_text_the_template_re_renders_as_generated():
    from pyrualean.coder.qwen_layout import history_fields

    call = (
        "<tool_call>\n<function=python>\n<parameter=code>\n"
        "print(1)\n</parameter>\n</function>\n</tool_call>"
    )
    # thinking on: the template renders <think>\n + reasoning + \n</think>\n\n + content
    assert history_fields("plan\n</think>\n\n" + call) == {
        "role": "assistant",
        "content": call,
        "reasoning_content": "plan",
    }
    # still thinking: all reasoning, nothing after it (the template closes the block)
    assert history_fields("plan\n" + call) == {
        "role": "assistant",
        "content": "",
        "reasoning_content": "plan\n" + call,
    }
    assert history_fields("cut mid-thou") == {
        "role": "assistant",
        "content": "",
        "reasoning_content": "cut mid-thou",
    }
    # empty thought: no reasoning field (the template renders the empty block)
    assert history_fields("\n</think>\n\n" + call) == {"role": "assistant", "content": call}
    # thinking off: verbatim; a stray </think> gets an explicit empty reasoning so the template
    # does not split it out
    assert history_fields(call, thinking=False) == {"role": "assistant", "content": call}
    assert history_fields("x</think>" + call, thinking=False) == {
        "role": "assistant",
        "content": "x</think>" + call,
        "reasoning_content": "",
    }
