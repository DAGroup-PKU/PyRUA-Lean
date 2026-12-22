# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The ``qwen`` transcript layout: the one format of PyRUA-Coder's training and of its evaluation.

Qwen3.5's chat template (Qwen3.8's is the same in this) keeps the ``<think>`` block of an assistant
turn only when that turn comes after the *last user query*: the last ``user`` message whose
rendered content is not wrapped in ``<tool_response>`` ... ``</tool_response>``.  So in this layout:

* the assistant history is the reply text itself - the ``<tool_call>`` blocks as written, not a
  ``tool_calls`` field - with its reasoning, if any, in ``reasoning_content``
  (:func:`assistant_message_fields`);
* a step's observation is ONE ``user`` message: one ``<tool_response>`` block per tool result, the
  images that result produced inside its block, the whole content starting with
  ``<tool_response>`` and ending with ``</tool_response>`` (so the template counts it as a tool
  response and the reasoning before it stays);
* a nudge (a reminder after a reply without a tool call) is wrapped the same way;
* tool calls are read from the text (the XML form of Qwen's chat template, hermes JSON accepted),
  not by a server-side parser.

A transcript in this layout rendered by the chat template is, token for token, the stream the
model generated turn by turn: what the model reads in evaluation is what it was trained on.
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable
from typing import Any, NamedTuple

TOOL_RESPONSE_OPEN = "<tool_response>\n"
TOOL_RESPONSE_CLOSE = "\n</tool_response>"

# -- the messages ---------------------------------------------------------------------------


def wrap(text: str) -> str:
    """``text`` as one tool-response block (the text the template renders for a ``tool``
    message).
    """

    return f"{TOOL_RESPONSE_OPEN}{text}{TOOL_RESPONSE_CLOSE}"


def observation_parts(
    results: list[tuple[str, list[Any]]], image_part: Callable[[Any], dict[str, Any]]
) -> list[dict[str, Any]]:
    """Content parts of the one ``user`` message that carries a step's observation.

    ``results`` is ``[(text, images), ...]`` in tool-call order; ``image_part(image)`` turns an
    item of
    ``images`` into a content part (``image_url`` for a request, ``image_ref`` for the record,
    ``{"type": "image"}`` for a chat template).  One block per result, that result's images inside
    its block, blocks separated by a newline - exactly the text the template renders for consecutive
    ``tool`` messages, so a step without images renders the same either way.
    """

    parts: list[dict[str, Any]] = []
    text = ""
    for index, (result_text, images) in enumerate(results):
        text += ("\n" if index else "") + TOOL_RESPONSE_OPEN + result_text
        if images:
            parts.append({"type": "text", "text": text + "\n"})
            parts.extend(image_part(image) for image in images)
            text = ""
        text += TOOL_RESPONSE_CLOSE
    parts.append({"type": "text", "text": text})
    return parts


def assistant_message_fields(reasoning: str | None, content: str | None) -> dict[str, Any]:
    """An assistant turn of the history as a request carries it: the reply text as ``content``, the
    reasoning as ``reasoning_content``.

    The chat template renders ``<think>\n`` + reasoning_content + ``\n</think>\n\n`` + content; a
    think block left in the content would come out behind a second, empty one.
    """

    message: dict[str, Any] = {"role": "assistant", "content": (content or "").strip()}
    if (reasoning or "").strip():
        message["reasoning_content"] = reasoning.strip()
    return message


def split_reasoning(text: str) -> tuple[str, str]:
    """``(reasoning, rest)`` of a completion that still carries its ``</think>``; ``("", text)``
    otherwise.

    The generation prompt already opened ``<think>``, so a completion starts inside the reasoning
    and
    the FIRST ``</think>`` ends it (a later one may be a literal inside code).
    """

    if "</think>" not in text:
        return "", text
    reasoning, rest = text.split("</think>", 1)
    if reasoning.lstrip().startswith("<think>"):
        reasoning = reasoning.lstrip()[len("<think>") :]
    return reasoning.strip("\n"), rest.lstrip("\n")


# -- tool calls in text ------------------------------------------------------------------------

_XML_CALL = re.compile(
    r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*</tool_call>", re.DOTALL
)
_XML_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)
_JSON_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_THINK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_THINK_OPEN = re.compile(r"<think>.*\Z", re.DOTALL)

#: Arguments a call must carry to be worth executing; a call without them is dropped, so the agent
#: gets a nudge instead of an empty cell that silently costs it a decision turn.
REQUIRED_ARGUMENTS = {"python": ("code",), "finish": ("status",)}


class ReplyParts(NamedTuple):
    """A generated reply cut the one way training and the evaluation runtime both cut it."""

    #: thinking on: the text before the first ``</think>`` (all of it when there is none), as
    #: generated
    reasoning: str
    #: the text after that ``</think>`` (thinking on) or the whole reply (thinking off), as
    #: generated
    after: str
    closed: bool  #: thinking on: the reply wrote ``</think>``; thinking off: always True


def split_reply(text: str, *, thinking: bool = True) -> ReplyParts:
    """The rule for a raw reply, thinking on or off.

    * ``thinking=True`` (the generation prompt opened ``<think>``): the reasoning ends at the
      **first**
      ``</think>``.  A reply without one is **still thinking** - cut by the per-reply token cap, or
      stopped, or a ``<tool_call>`` written inside the open block - so all of it is reasoning and
      none
      of it is visible: no tool call in it runs.  (SGLang's qwen3 reasoning parser closes the
      block at
      a ``<tool_call>`` instead; the runtime asks the server for the raw text so that this rule, the
      training rule, decides.)
    * ``thinking=False`` (the prompt ends with the template's empty think block): the reply is
      visible
      text.
    """

    if not thinking:
        return ReplyParts("", text, True)
    if "</think>" in text:
        reasoning, after = text.split("</think>", 1)
        closed = True
    else:
        reasoning, after, closed = text, "", False
    if reasoning.lstrip().startswith("<think>"):  # a template that does not pre-open the block
        reasoning = reasoning.lstrip()[len("<think>") :]
    return ReplyParts(reasoning, after, closed)


def strip_thinking(text: str, *, thinking: bool = True) -> str:
    """Everything the model said after it stopped thinking - the text tool calls are read from, in
    training and evaluation alike.

    Qwen3.5's generation prompt already contains the opening ``<think>``, so a completion starts
    *inside* the chain of thought and carries only the *closing* tag.  Two consequences:

    * The **first** ``</think>`` is the one that ends the reasoning.  Cutting at the last one
      instead lets a literal ``</think>`` the model writes inside a code string swallow the real
      reply along with its tool calls, so the turn executes nothing.
    * A reply with no ``</think>`` at all is still thinking (:func:`split_reply`): cut by the
      per-turn token cap, or stopped, or with a call drafted inside the open block.  It is entirely
      chain of thought, where a call drafted and then rejected is common, so none of it may reach
      the robot: return no text and let the loop ask for another reply.

    ``thinking=False`` is for a template that does not pre-open ``<think>``; then a completion
    without the tag is an ordinary reply (a stray ``</think>`` still cuts off what precedes it).
    """

    if "</think>" in text:
        text = text.split("</think>", 1)[-1]
    elif thinking:
        return ""
    text = _THINK.sub("", text)
    return _THINK_OPEN.sub("", text).strip()


def history_fields(text: str, *, thinking: bool = True) -> dict[str, Any]:
    """The history entry for a raw reply: the assistant message the runtime sends back, chosen so
    the
    chat template re-renders it as the tokens the model generated.

    Thinking on: the template renders ``<think>\n`` + reasoning (trimmed) + ``\n</think>\n\n`` +
    content, so the content is what followed ``</think>`` minus the ``\n\n`` the template adds back;
    a reply that never closed its block keeps all of it as reasoning and an empty content (the
    template closes the block).  Thinking off: the
    reply verbatim; a stray ``</think>`` in it gets an explicit empty ``reasoning_content`` so the
    template does not split the content at it.

    What stays different by construction: an empty thought (generated ``<think>``, ``\n``, ``\n``
    re-renders as one ``\n\n`` token) and whitespace around a thought (the template trims it).
    """

    parts = split_reply(text, thinking=thinking)
    if thinking:
        after = parts.after
        content = after[2:] if after.startswith("\n\n") else after.lstrip("\n")
        message: dict[str, Any] = {"role": "assistant", "content": content}
        if parts.reasoning.strip():
            message["reasoning_content"] = parts.reasoning.strip()
        return message
    message = {"role": "assistant", "content": text}
    if "</think>" in text:
        message["reasoning_content"] = ""
    return message


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """OpenAI-shaped ``tool_calls`` found in ``text`` (XML form first, then hermes JSON).

    ``function.arguments`` is a JSON string, the shape ``ArmToolkit`` accepts.
    Parameter values are kept as text (JSON would alter code).
    """

    calls: list[dict[str, Any]] = []
    for match in _XML_CALL.finditer(text):
        name, body = match.group(1), match.group(2)
        arguments = dict(_XML_PARAM.findall(body))
        missing = [key for key in REQUIRED_ARGUMENTS.get(name, ()) if key not in arguments]
        if missing:
            continue
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            }
        )
    if calls:
        return calls
    for match in _JSON_CALL.finditer(text):
        try:
            payload = json.loads(match.group(1))
        except ValueError:
            continue
        if not isinstance(payload, dict) or "name" not in payload:
            continue
        arguments = payload.get("arguments")
        if not isinstance(arguments, dict):
            arguments = {} if arguments is None else {"value": arguments}
        calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:12]}",
                "type": "function",
                "function": {
                    "name": str(payload["name"]),
                    "arguments": json.dumps(arguments, ensure_ascii=False),
                },
            }
        )
    return calls


def format_tool_call(name: str, arguments: dict[str, Any]) -> str:
    """Render one call in Qwen3.5's XML form (what the chat template renders for ``tool_calls``)."""

    params = "".join(
        f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in arguments.items()
    )
    return f"<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>"


__all__ = [
    "REQUIRED_ARGUMENTS",
    "ReplyParts",
    "TOOL_RESPONSE_CLOSE",
    "TOOL_RESPONSE_OPEN",
    "assistant_message_fields",
    "format_tool_call",
    "history_fields",
    "observation_parts",
    "parse_tool_calls",
    "split_reasoning",
    "split_reply",
    "strip_thinking",
    "wrap",
]
