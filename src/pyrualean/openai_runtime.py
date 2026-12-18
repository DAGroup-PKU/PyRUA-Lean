# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The agent loop: an OpenAI-compatible chat-completions client in the ``qwen`` transcript layout.

The loop talks to any OpenAI-compatible ``/v1/chat/completions`` endpoint (an SGLang server of
PyRUA-Coder) and executes the tools in-process through :class:`pyrualean.arms.ArmToolkit`.

Protocol (one episode), in the ``qwen`` layout (:mod:`pyrualean.qwen_layout`), the one format the
model sees in training and here:

1. The first user message carries the full prompt text and the task card's images as
   ``image_url`` data URIs.
2. The reply text itself is the history entry; its ``<tool_call>`` blocks are parsed by this
   client (the server runs no tool-call parser and is sent no ``tool_choice``).  The calls of a
   reply are executed in order.
3. Each step's observation is ONE ``user`` message: every call's result in its own
   ``<tool_response>`` ... ``</tool_response>`` block, with the images that result attached inside.
4. The episode ends when the agent calls ``finish``, when it replies without a tool call (after
   ``nudges`` reminders), when the ``python``-call budget is spent (one more reply is allowed, to
   call ``finish``), when the reply cap ``max_replies`` is reached, when the wall clock ``budget_s``
   runs out, or when the server keeps failing.

Everything the model saw and said is written to ``messages.json`` (images replaced by references
to PNG files under ``images/``), every request to ``openai_events.jsonl``, and the ``generation``
record goes into ``result.json`` by :mod:`pyrualean.play`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .arms import ArmResult, ArmToolkit
from .harness import CODER_NUDGE_TEXT
from .qwen_layout import (
    assistant_message_fields,
    format_tool_call,
    history_fields,
    observation_parts,
    parse_tool_calls as parse_text_tool_calls,
    split_reasoning,
    split_reply,
    strip_thinking,
    wrap,
)

#: Retries of one chat request on transport / 5xx errors (env override).
DEFAULT_RETRIES = int(os.environ.get("PYRUALEAN_OPENAI_RETRIES", "10"))
#: A rate limit (HTTP 429) is waited out, not counted against ``retries``: backoff doubling from
#: 5 s to RATE_LIMIT_MAX_WAIT_S, with jitter, for as long as the episode's own time allows.
RATE_LIMIT_MAX_WAIT_S = float(os.environ.get("PYRUALEAN_RATE_LIMIT_MAX_WAIT_S", "120"))
#: A 429 ``server_busy`` comes back after the request already waited its turn in the server's
#: line (the PyRUA-Coder API keeps a fair line): ask again after a short pause instead of backing off.
SERVER_BUSY_WAIT_S = 2.0
#: 429 codes that waiting does not clear: the account's quota is used up.
FATAL_RATE_LIMIT_CODES = frozenset({"insufficient_quota"})
#: Seconds one chat request may take.
DEFAULT_TIMEOUT_S = float(os.environ.get("PYRUALEAN_OPENAI_TIMEOUT_S", "900"))
#: Reminders sent when the model replies without a tool call before the episode is over.
DEFAULT_NUDGES = 2

#: Supported chat-completions wire protocols: ``qwen`` (default, raw XML in text) or
#: ``openai_tools`` (standard OpenAI structured ``tool_calls`` + ``role="tool"`` results).
API_PROTOCOLS: tuple[str, ...] = ("qwen", "openai_tools")
#: Qwen / SGLang-only request keys stripped when talking to OpenAI-compatible APIs.
_QWEN_ONLY_BODY_KEYS = frozenset({"top_k", "separate_reasoning", "chat_template_kwargs"})

#: Approximate per-1M-token USD pricing table for cost-audit telemetry (input, cached_input, output).
_MODEL_PRICING_PER_M: dict[str, tuple[float, float, float]] = {
    "gpt-6.3-astra": (8.0, 0.40, 40.0),
    "gpt-6.2-astra": (8.0, 0.40, 40.0),
    "gpt-6-astra": (8.0, 0.40, 40.0),
    "gpt-6.2-sol": (2.0, 0.20, 12.0),
    "gpt-6-sol": (2.0, 0.20, 12.0),
    "gpt-6.1-terra": (5.0, 0.50, 25.0),
    "gpt-6-luna": (0.5, 0.05, 3.0),
}


def normalize_api_protocol(protocol: str | None = None) -> str:
    """Resolve and validate ``api_protocol`` (defaults to ``PYRUALEAN_API_PROTOCOL`` or ``qwen``)."""
    raw = protocol if protocol is not None else os.environ.get("PYRUALEAN_API_PROTOCOL", "qwen")
    value = str(raw or "qwen").strip().lower()
    if value not in API_PROTOCOLS:
        raise ValueError(f"unknown api_protocol {value!r}; expected one of {API_PROTOCOLS}")
    return value


def normalize_reasoning_effort(effort: str | None = None) -> str | None:
    """Resolve optional ``reasoning_effort`` (e.g. ``low``, ``medium``, ``high``, ``xhigh``)."""
    raw = effort if effort is not None else os.environ.get("PYRUALEAN_REASONING_EFFORT")
    if raw is None:
        return None
    value = str(raw).strip().lower()
    if not value or value == "none":
        return None
    return value


def estimate_api_cost_usd(
    model: str,
    *,
    input_tokens: int = 0,
    cached_input_tokens: int = 0,
    output_tokens: int = 0,
) -> float | None:
    """Estimate USD cost for known hosted API models (``None`` for local/unknown models)."""
    key = str(model or "").strip().lower()
    pricing = _MODEL_PRICING_PER_M.get(key)
    if pricing is None:
        for prefix, rates in _MODEL_PRICING_PER_M.items():
            if key.startswith(prefix):
                pricing = rates
                break
    if pricing is None:
        return None
    in_rate, cache_rate, out_rate = pricing
    cached = max(0, min(int(cached_input_tokens), int(input_tokens)))
    uncached = max(0, int(input_tokens) - cached)
    out = max(0, int(output_tokens))
    return round((uncached * in_rate + cached * cache_rate + out * out_rate) / 1_000_000.0, 6)


def default_prompt_cache_key(prompt_text: str, *, model: str = "") -> str:
    """Derive a stable prefix cache key from Turn-0 static contract + API reference (~6.2K tok).

    OpenAI / HexaFuture route requests sharing ``prompt_cache_key`` to the same KV prefix shard,
    unlocking 85-97% ``cached_tokens`` both across turns within an episode AND on Turn 1 across
    consecutive episodes (20x input discount).
    """
    env_override = os.environ.get("PYRUALEAN_PROMPT_CACHE_KEY")
    if env_override is not None:
        return env_override.strip()
    digest = hashlib.sha256(f"{model}\n{prompt_text[:4000]}".encode("utf-8")).hexdigest()[:16]
    return f"pyrua-{digest}"


def build_openai_tools_body(
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    temperature: float | None,
    max_tokens: int | None,
    extra_body: dict[str, Any] | None,
    reasoning_effort: str | None,
    prompt_cache_key: str | None = None,
) -> dict[str, Any]:
    """Build a clean OpenAI Chat Completions request body for ``api_protocol="openai_tools"``."""
    body: dict[str, Any] = {"model": model, "messages": messages, "tools": tools}
    if extra_body:
        for key, value in extra_body.items():
            if key in _QWEN_ONLY_BODY_KEYS:
                continue
            if reasoning_effort and key in ("temperature", "top_p"):
                continue
            body[key] = value
    if reasoning_effort:
        body["reasoning_effort"] = reasoning_effort
    elif temperature is not None:
        body["temperature"] = temperature
    if max_tokens:
        body["max_completion_tokens"] = max_tokens
    if prompt_cache_key and "prompt_cache_key" not in body:
        body["prompt_cache_key"] = prompt_cache_key
    return body


#: ``post(url, json_body, timeout_s) -> (status_code, parsed_json_or_text)``.
Transport = Callable[[str, dict[str, Any], float], tuple[int, Any]]


class OpenAIRuntimeError(RuntimeError):
    """The provider failed for good (after the retries)."""


# -- images ---------------------------------------------------------------------


def image_part(data: bytes) -> dict[str, Any]:
    """An OpenAI ``image_url`` content part holding a PNG or JPEG as a data URI."""

    mime = "image/jpeg" if bytes(data[:3]) == b"\xff\xd8\xff" else "image/png"
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime};base64," + base64.b64encode(data).decode("ascii")},
    }


def openai_tools(spec: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert the toolkit's tool specs (``input_schema``) to OpenAI ``tools``."""

    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["input_schema"],
            },
        }
        for tool in spec
    ]


# -- transport ------------------------------------------------------------------


def _explicit_proxy_for(url: str) -> str | None:
    """Optional proxy URL (``PYRUALEAN_HTTP_PROXY``) that survives conda/wrapper proxy unsets."""
    proxy = (os.environ.get("PYRUALEAN_HTTP_PROXY") or "").strip()
    if not proxy:
        return None
    low = url.lower()
    if any(h in low for h in ("//127.0.0.1", "//localhost", "//[::1]")):
        return None
    return proxy


def _h2_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("h2") is not None


def _encode_wire_image(
    data: bytes,
    *,
    fmt: str = "png",
    jpeg_quality: int = 92,
    jpeg_subsampling: int | None = None,
) -> bytes:
    """Optionally transcode raw PNG bytes to JPEG for low-bandwidth / anti-413 wire transport."""
    low = (fmt or "png").strip().lower()
    if low not in ("jpg", "jpeg") or bytes(data[:3]) == b"\xff\xd8\xff":
        return data
    import io as _io

    from PIL import Image

    with Image.open(_io.BytesIO(data)) as pil_img:
        rgb_img = pil_img.convert("RGB") if pil_img.mode != "RGB" else pil_img
        buf = _io.BytesIO()
        kw: dict[str, Any] = {"format": "JPEG", "quality": int(jpeg_quality), "optimize": False}
        if jpeg_subsampling is not None:
            kw["subsampling"] = int(jpeg_subsampling)
        rgb_img.save(buf, **kw)
        return buf.getvalue()


def httpx_transport(api_key: str | None, *, enable_http2: bool = False) -> Transport:
    """The default transport: one ``httpx`` client, bearer auth, JSON in and out."""

    import httpx

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    can_h2 = bool(enable_http2 and _h2_available())
    clients: dict[tuple[str | None, bool], httpx.Client] = {}

    def _client_for(url: str) -> httpx.Client:
        pxy = _explicit_proxy_for(url)
        use_h2 = bool(can_h2 and url.lower().startswith("https://"))
        key = (pxy, use_h2)
        cli = clients.get(key)
        if cli is None:
            kwargs: dict[str, Any] = {"headers": headers, "timeout": None, "trust_env": True}
            if use_h2:
                kwargs["http2"] = True
            if pxy:
                kwargs["proxy"] = pxy
            cli = httpx.Client(**kwargs)
            clients[key] = cli
        return cli

    def post(url: str, body: dict[str, Any], timeout_s: float) -> tuple[int, Any]:
        response = _client_for(url).post(url, json=body, timeout=timeout_s)
        try:
            payload: Any = response.json()
        except ValueError:
            payload = response.text
        return response.status_code, payload

    return post


# -- the loop -------------------------------------------------------------------


class _Transcript:
    """The messages the model sees, plus a copy with images swapped for file references."""

    def __init__(self, out_dir: Path) -> None:
        self.messages: list[dict[str, Any]] = []  # what is sent to the model
        self.recorded: list[dict[str, Any]] = []  # same, images as {"image_ref": path}
        self.images_dir = out_dir / "images"
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self._image_index = 0

    def _save_image(self, data: bytes, name: str) -> str:
        self._image_index += 1
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in name)
        path = self.images_dir / f"{self._image_index:03d}_{safe}"
        if not path.suffix:
            path = path.with_suffix(".png")
        path.write_bytes(data)
        return str(path)

    def add(self, message: dict[str, Any], images: list[tuple[str, bytes]] | None = None) -> None:
        """Append ``message``; ``images`` (name, png) become content parts of a user message."""

        sent = dict(message)
        recorded = dict(message)
        if images:
            parts_sent: list[dict[str, Any]] = []
            parts_recorded: list[dict[str, Any]] = []
            text = message.get("content")
            if isinstance(text, str) and text:
                parts_sent.append({"type": "text", "text": text})
                parts_recorded.append({"type": "text", "text": text})
            elif isinstance(text, list):
                parts_sent.extend(text)
                parts_recorded.extend(text)
            for name, data in images:
                parts_sent.append(image_part(data))
                parts_recorded.append(
                    {"type": "image_ref", "image_ref": self._save_image(data, name)}
                )
            sent["content"] = parts_sent
            recorded["content"] = parts_recorded
        self.messages.append(sent)
        self.recorded.append(recorded)

    def add_observation(self, results: list[tuple[str, list[tuple[str, bytes]]]]) -> None:
        """Append a step's observation as ONE ``user`` message (``qwen`` layout).

        ``results`` is ``[(text, [(name, png), ...]), ...]`` in tool-call order; every result sits in
        its own ``<tool_response>`` block with its images, see :func:`qwen_layout.observation_parts`.
        """

        sent = observation_parts(results, lambda image: image_part(image[1]))
        recorded = observation_parts(
            results,
            lambda image: {"type": "image_ref", "image_ref": self._save_image(image[1], image[0])},
        )
        self.messages.append({"role": "user", "content": sent})
        self.recorded.append({"role": "user", "content": recorded})

    def add_openai_tool_results(
        self, results: list[tuple[str, str, list[tuple[str, bytes]]]]
    ) -> None:
        """Append OpenAI ``role="tool"`` results (1:1 per ``tool_call_id``) plus optional images.

        OpenAI Chat Completions ``tool`` messages accept string ``content`` only, so any camera /
        ``display`` images returned by the step are attached in one immediately following ``user``
        message (leaving ``tool_call_id`` pairing 100% intact).
        """
        attached_images: list[tuple[str, bytes]] = []
        for call_id, text, images in results:
            msg = {"role": "tool", "tool_call_id": call_id, "content": text}
            self.messages.append(msg)
            self.recorded.append(dict(msg))
            if images:
                attached_images.extend(images)
        if attached_images:
            labels = ", ".join(name for name, _ in attached_images)
            self.add(
                {"role": "user", "content": f"Attached images from the tool call(s) above: {labels}"},
                attached_images,
            )


def _usage_fields(usage: dict[str, Any] | None) -> dict[str, int]:
    usage = usage or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    cached = int(((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
    reasoning = int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
    return {"prompt": prompt, "completion": completion, "cached": cached, "reasoning": reasoning}


def _error_code(payload: Any) -> str | None:
    """The ``error.code`` of an OpenAI-style error body, if there is one."""

    error = payload.get("error") if isinstance(payload, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    return code if isinstance(code, str) else None


def _api_timing(payload: Any, latency: float) -> dict[str, float | None] | None:
    """Where one reply's time went, when the server says (the PyRUA-Coder API's ``pyrua_timing``).

    ``queue_s`` is the time the request waited in the server's line, ``inference_s`` the model's
    time on it, ``server_s`` everything on the server's side; whatever else this client waited
    (``total_s`` minus ``server_s``) is the network: sending the request, receiving the reply.
    """

    timing = payload.get("pyrua_timing") if isinstance(payload, dict) else None
    if not isinstance(timing, dict):
        return None

    def seconds(key: str) -> float | None:
        value = timing.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            return round(float(value), 3)
        return None

    server = seconds("server_s")
    return {
        "total_s": round(latency, 3),
        "queue_s": seconds("queue_s"),
        "inference_s": seconds("inference_s"),
        "server_s": server,
        "network_s": None if server is None else round(max(0.0, latency - server), 3),
    }


def _timing_totals(items: list[dict[str, float | None]]) -> dict[str, Any] | None:
    """An episode's ``api_timing``: replies the server timed and the seconds of each part, summed."""

    if not items:
        return None
    out: dict[str, Any] = {"replies": len(items)}
    for key in ("total_s", "inference_s", "queue_s", "server_s", "network_s"):
        values = [item[key] for item in items if item.get(key) is not None]
        out[key] = round(sum(values), 3) if values else None
    return out


def _tool_result_text(result: ArmResult) -> str:
    """The text block of a tool result."""

    return result.content_blocks[0]["text"]


def _execute_with_deadline(
    arm_toolkit: ArmToolkit,
    name: str,
    arguments: dict[str, Any],
    remaining_s: float,
    on_timeout: Callable[[], None] | None,
) -> ArmResult:
    """Run one tool call, stopping the episode if it is still running at the deadline.

    A cell can loop over primitives for minutes; this loop *is* the host thread, so without a
    timer the wall-clock budget would only be noticed after the cell returned.  The timer fires
    ``on_timeout``, which makes the next primitive raise ``EpisodeFinished``.
    """

    if on_timeout is None:
        return arm_toolkit.execute_tool(name, arguments)
    if remaining_s <= 0:
        # Already out of budget: stop first, so the cell's very first primitive raises instead of
        # running unbounded (a timer with a non-positive delay is the same as none at all).
        on_timeout()
        return arm_toolkit.execute_tool(name, arguments)
    timer = threading.Timer(remaining_s, on_timeout)
    timer.daemon = True
    timer.start()
    try:
        return arm_toolkit.execute_tool(name, arguments)
    finally:
        timer.cancel()


def _parse_arguments(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw, dict):
        return raw, None
    if raw is None or raw == "":
        return {}, None
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as exc:
        return None, f"tool arguments are not valid JSON: {exc}"
    if not isinstance(parsed, dict):
        return None, "tool arguments must be a JSON object"
    return parsed, None


def run_openai_agent(
    prompt_text: str,
    image_paths: list[str | Path],
    arm_toolkit: ArmToolkit,
    *,
    model: str,
    base_url: str,
    api_key: str | None,
    max_turns: int | None,
    budget_s: float,
    out_dir: str | Path,
    temperature: float | None = None,
    max_tokens: int | None = 4096,
    extra_body: dict[str, Any] | None = None,
    nudges: int = DEFAULT_NUDGES,
    retries: int = DEFAULT_RETRIES,
    request_timeout_s: float = DEFAULT_TIMEOUT_S,
    transport: Transport | None = None,
    on_timeout: Callable[[], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    should_stop: Callable[[], bool] | None = None,
    max_replies: int | None = None,
    thinking: bool = True,
    stop_on_success: bool | None = None,
    episode_end: str = "finish",
    api_protocol: str | None = None,
    reasoning_effort: str | None = None,
    prompt_cache_key: str | None = None,
    image_transport_format: str = "png",
    jpeg_quality: int = 92,
    jpeg_subsampling: int | None = None,
    enable_http2: bool = False,
) -> dict[str, Any]:
    """Run one episode's agent loop; returns the ``generation`` record.

    ``status`` is ``completed`` (the agent finished, stopped calling tools, or spent its decision
    budget), ``timeout`` (``budget_s`` expired: ``on_timeout`` is called first), ``error`` (the
    server failed after ``retries``) or ``malformed`` (the tool arguments of several replies in a
    row did not parse); ``returncode`` is 0 clean, 2 after a server error, ``None`` on timeout.
    ``extra_body`` is merged into every request (``top_p``, ``top_k``, ``chat_template_kwargs`` ...).
    ``should_stop`` is asked between requests, between retries and during a rate limit's wait: once
    it answers true the loop ends there (``completed``) without another request.  It is how a host
    says that whoever owns the environment has ended the episode.  ``max_replies`` caps the model
    replies of an episode; reaching it ends the episode as ``completed`` with ``max_turns_hit``
    set.  ``thinking=False`` switches the model's thinking off at the chat template: every request
    carries ``chat_template_kwargs: {"enable_thinking": false}``, so the prompt ends with an empty
    think block and the reply starts with the answer (the setting PyRUA-Coder is evaluated with).
    ``stop_on_success`` ends the loop, like ``should_stop``, once the benchmark has ended the episode
    (the task reported solved, the evaluation client reporting the trial over, or the native-action
    budget latched as spent); ``None`` takes the robot's own ``ENDS_ON_SUCCESS``.
    ``episode_end`` is the episode's protocol (:mod:`pyrualean.episode_end`).  Under ``finish`` nothing
    the benchmark reports ends the loop: not a success (``stop_on_success`` is off whatever the robot
    says), and not ``should_stop`` either, which there says only that the robot takes no more native
    actions (its budget is spent, or its evaluator ended the episode as failed), as the robot's own
    ``truncated`` latch does.  The agent then gets one more reply to call ``finish``, as after the call
    budget, and the loop ends; the episode is judged on the scene as it was left.
    """

    protocol = normalize_api_protocol(api_protocol)
    effort = normalize_reasoning_effort(reasoning_effort)
    is_openai_tools = protocol == "openai_tools"
    eff_cache_key = (
        (
            prompt_cache_key
            if prompt_cache_key is not None
            else default_prompt_cache_key(prompt_text, model=model)
        )
        if is_openai_tools
        else None
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "openai_events.jsonl"
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    post = transport or (
        httpx_transport(api_key, enable_http2=True) if enable_http2 else httpx_transport(api_key)
    )
    # The hosted API can reconstruct an append-only episode from its last completion.
    # Keep the full local transcript for recordings and recovery after a cache miss.
    mode = os.environ.get("PYRUA_REUSE_RESPONSES", "auto")
    hosted = url == "https://pyrua-coder-api.pku-dagroup.com/v1/chat/completions"
    reuse = (
        not is_openai_tools
        and (mode == "1" or (mode == "auto" and hosted))
        and not thinking
        and not (extra_body or {}).get("stream")
        and (extra_body or {}).get("n", 1) == 1
        and not {"store", "previous_response_id", "messages", "tools"}.intersection(extra_body or {})
    )
    previous_id: str | None = None
    # The deadline can be noticed by the tool timer and again by the loop; the robot is stopped
    # once either way, so make the hook itself fire once.
    timeout_fired = False

    def stop_once() -> None:
        nonlocal timeout_fired
        if timeout_fired or on_timeout is None:
            return
        timeout_fired = True
        on_timeout()

    tools = openai_tools(arm_toolkit.get_tools_spec())
    transcript = _Transcript(out_dir)
    started = time.perf_counter()

    def event(kind: str, **fields: Any) -> None:
        with open(events_path, "a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {"t": round(time.perf_counter() - started, 3), "type": kind, **fields},
                    ensure_ascii=False,
                    default=str,
                )
                + "\n"
            )

    # 1. The prompt + the card images, as one user message.
    card_images = [
        (
            Path(path).name,
            _encode_wire_image(
                Path(path).read_bytes(),
                fmt=image_transport_format,
                jpeg_quality=jpeg_quality,
                jpeg_subsampling=jpeg_subsampling,
            ),
        )
        for path in image_paths
    ]
    transcript.add({"role": "user", "content": prompt_text}, card_images)

    totals = {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0}
    request_profile: list[int] = []
    request_latency: list[float] = []
    api_timing: list[dict[str, float | None]] = []  # the server's own timing of each reply, when given
    tool_calls: dict[str, int] = {}
    tool_requests: list[dict[str, Any]] = []
    errors: list[str] = []
    warnings: list[str] = []
    requests = 0
    replies = 0
    max_turns_hit = False
    parser_warned = False
    server_split = False  # the server split the reply itself (a reasoning or tool-call parser); see below
    nudges_left = max(0, nudges)
    malformed_streak = 0
    max_malformed_streak = 3
    status = "completed"
    returncode: int | None = 0
    last_text = ""
    finish_reasons: list[str | None] = []
    #: Replies allowed after the decision budget ended the episode on the robot
    #: (the refused call told the model to call ``finish``; give it one reply to do so).
    post_budget_replies = 1

    def remaining() -> float:
        return budget_s - (time.perf_counter() - started)

    robo = getattr(arm_toolkit, "robo", None)
    from .episode_end import check_episode_end

    #: ``finish``: no native action is taken any more (the robot's budget is spent, or whoever owns
    #: the environment has ended the episode); not a reason to stop, a reason to ask for ``finish``
    robot_over: Callable[[], bool] | None = None
    if check_episode_end(episode_end) == "finish":
        stop_on_success = False
        host_over, should_stop = should_stop, None

        def robot_over() -> bool:  # noqa: F811 - the robot's budget, or the owner's end
            try:
                if host_over is not None and host_over():
                    return True
                return bool(getattr(robo, "_truncated", False))
            except Exception:  # noqa: BLE001 - a failed read does not end the episode
                return False

    if stop_on_success is None:
        stop_on_success = bool(getattr(robo, "ENDS_ON_SUCCESS", False))
    if stop_on_success and robo is not None:
        host_stop = should_stop

        def should_stop() -> bool:  # noqa: F811 - the host's test, or the benchmark's end
            if host_stop is not None and host_stop():
                return True
            try:
                probe = getattr(robo, "_reported_success", None)
                if callable(probe) and probe():
                    return True
                ended = getattr(getattr(robo, "_backend", None), "episode_over", None)
                if callable(ended) and ended():
                    return True
                return bool(getattr(robo, "_truncated", False))
            except Exception:  # noqa: BLE001 - a failed read does not end the episode
                return False

    def over() -> bool:
        return bool(should_stop is not None and should_stop())

    def wait(seconds: float) -> None:
        """Sleep, in slices short enough to notice that the episode has been ended."""

        if should_stop is None:
            sleep(seconds)
            return
        until = time.perf_counter() + seconds
        while not over():
            left = until - time.perf_counter()
            if left <= 0:
                break
            sleep(min(1.0, left))

    def chat() -> dict[str, Any] | None:
        """One chat request with retries; ``None`` when the provider is down for good."""

        nonlocal requests, previous_id
        if is_openai_tools:
            body = build_openai_tools_body(
                model=model,
                messages=transcript.messages,
                tools=tools,
                temperature=temperature,
                max_tokens=max_tokens,
                extra_body=extra_body,
                reasoning_effort=effort,
                prompt_cache_key=eff_cache_key,
            )
        else:
            body = {"model": model, "messages": transcript.messages, "tools": tools}
            if temperature is not None:
                body["temperature"] = temperature
            if max_tokens:  # 0 / None: do not send the field at all (o-series reject max_tokens)
                body["max_tokens"] = max_tokens
            if extra_body:
                body.update(extra_body)
            # The raw reply, so the runtime cuts it with the training rule (qwen_layout.split_reply) instead
            # of the server's: SGLang's --reasoning-parser qwen3 closes an open think block at a <tool_call>
            # and the call runs, where training treats the reply as still thinking.  SGLang honours this
            # per request; servers that do not are detected from the reply.
            body.setdefault("separate_reasoning", False)
            if not thinking:
                # the template's switch (SGLang and vLLM forward chat_template_kwargs to the template):
                # the generation prompt ends with an empty think block the model never writes itself
                kwargs = dict(body.get("chat_template_kwargs") or {})
                kwargs["enable_thinking"] = False
                body["chat_template_kwargs"] = kwargs
            if reuse:
                body["store"] = True
        full_body = body
        if previous_id:
            body = dict(full_body, previous_response_id=previous_id, messages=transcript.messages[-1:])
            del body["tools"]
        attempt = 0
        limited = 0
        while True:
            attempt += 1
            left = remaining()
            if left <= 0 or over():
                return None
            t0 = time.perf_counter()
            try:
                code, payload = post(url, body, min(request_timeout_s, left))
            except Exception as exc:  # noqa: BLE001 - transport errors are retried
                code, payload = 0, f"{type(exc).__name__}: {exc}"
            latency = time.perf_counter() - t0
            requests += 1
            ok = code == 200 and isinstance(payload, dict) and payload.get("choices")
            timing = _api_timing(payload, latency) if ok else None
            event(
                "request",
                attempt=attempt,
                status_code=code,
                latency_s=round(latency, 3),
                messages=len(transcript.messages),
                ok=bool(ok),
                error=None if ok else str(payload)[:2000],
                **({"timing": timing} if timing else {}),
            )
            if ok:
                request_latency.append(round(latency, 3))
                if timing is not None:
                    api_timing.append(timing)
                return payload
            message = f"request {requests} attempt {attempt}: HTTP {code}: {str(payload)[:500]}"
            if code == 400 and previous_id and _error_code(payload) == "previous_response_not_found":
                # One full upload within the same deadline, independent of transport retries.
                previous_id = None
                body = full_body
                attempt -= 1
                continue
            if code == 429:
                kind = _error_code(payload)
                if kind in FATAL_RATE_LIMIT_CODES:
                    # the account's quota is used up: waiting would only run out the episode's clock
                    errors.append(message)
                    return None
                # rate limited: wait it out (only the episode's time limit ends this)
                if limited < 5:
                    warnings.append(message)
                limited += 1
                attempt -= 1
                if kind == "server_busy":
                    pause = SERVER_BUSY_WAIT_S  # it already waited its turn in the server's line
                else:
                    pause = min(RATE_LIMIT_MAX_WAIT_S, 5.0 * 2.0 ** min(limited - 1, 5))
                wait(max(0.0, min(pause * (0.5 + random.random()), remaining())))
                continue
            # 4xx other than 408/429 is our fault (bad request, context overflow): no retry.
            retryable = code in (0, 408, 409, 425) or code >= 500
            if not retryable or attempt > retries:
                # Fatal: the episode ends on a provider failure (``errors`` is
                # what play.py judges as planner_error).
                errors.append(message)
                return None
            # Recovered by a retry: recorded, but not held against the episode.
            warnings.append(message)
            wait(max(0.0, min(60.0, 2.0 * attempt, remaining())))

    try:
        while True:
            if remaining() <= 0:
                status, returncode = "timeout", None
                break
            if over():
                break  # the episode was ended from outside: nothing more to write
            if arm_toolkit.finish is None and (
                arm_toolkit.turn_budget_exhausted or (robot_over is not None and robot_over())
            ):
                if post_budget_replies <= 0:
                    break
                post_budget_replies -= 1
            if max_replies is not None and replies >= max_replies:
                max_turns_hit = True
                warnings.append(f"the episode reached its cap of {max_replies} model replies")
                break
            response = chat()
            if response is None:
                if over():
                    pass  # ended from outside while a request was being retried
                elif remaining() <= 0:
                    status, returncode = "timeout", None
                else:
                    status, returncode = "error", 2
                break
            usage = _usage_fields(response.get("usage"))
            for key in totals:
                totals[key] += usage[key]
            request_profile.append(totals["prompt"])  # cumulative
            replies += 1
            choice = response["choices"][0]
            finish_reasons.append(choice.get("finish_reason"))
            message = choice.get("message") or {}
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            content = message.get("content")
            unclosed_think = False
            if is_openai_tools:
                text = content if isinstance(content, str) else ""
                served = message.get("tool_calls") or []
                calls = []
                for idx_tc, call in enumerate(served):
                    fn = call.get("function") or {}
                    raw_args = fn.get("arguments")
                    if isinstance(raw_args, dict):
                        arg_str = json.dumps(raw_args, ensure_ascii=False)
                    elif raw_args is None:
                        arg_str = "{}"
                    else:
                        arg_str = str(raw_args)
                    calls.append(
                        {
                            "id": call.get("id") or f"call_{requests}_{idx_tc}",
                            "type": "function",
                            "function": {
                                "name": fn.get("name") or "",
                                "arguments": arg_str,
                            },
                        }
                    )
                assistant: dict[str, Any] = {
                    "role": "assistant",
                    "content": text if text else (None if calls else ""),
                }
                if calls:
                    assistant["tool_calls"] = calls
                recorded = dict(assistant)
                if reasoning:
                    recorded["reasoning_content"] = reasoning
                replied_text = text
            else:
                if not server_split and (reasoning or message.get("tool_calls")):
                    server_split = True
                    warnings.append(
                        "the server split the reply itself (reasoning_content / tool_calls in the response) although "
                        "the request asked for the raw text: replies are cut the server's way, not the training "
                        "rule's (serve with SGLang, no --tool-call-parser, for the client-side rule)"
                    )
                if not server_split:
                    # The raw reply, cut with the one rule training uses (qwen_layout.split_reply): with
                    # thinking on, a reply that never wrote </think> is still thinking and none of it runs.
                    # The history entry is chosen so the template re-renders the generated tokens.
                    text = content if isinstance(content, str) else ""
                    parts = split_reply(text, thinking=thinking)
                    unclosed_think = thinking and not parts.closed
                    visible = strip_thinking(text, thinking=thinking)
                    calls = parse_text_tool_calls(visible)
                    assistant = history_fields(text, thinking=thinking)
                    recorded = dict(assistant)
                    if calls:
                        recorded["tool_calls"] = calls  # for the readers of messages.json; not sent
                    reasoning = parts.reasoning.strip() if thinking else ""
                    if reasoning:
                        recorded["reasoning_content"] = reasoning
                    if unclosed_think:
                        recorded["think_closed"] = False
                    replied_text = visible
                else:
                    # The reply text is the history entry; the calls are parsed out of it here.
                    text = content if isinstance(content, str) else ""
                    if not reasoning:
                        reasoning, text = split_reasoning(text)  # no reasoning parser on the server
                    served = message.get("tool_calls") or []
                    if served and "<tool_call>" not in text:
                        # A server-side tool-call parser took the blocks out of the text: put them back
                        # in the template's own form, so the history still reads as the model wrote it.
                        blocks = []
                        for call in served:
                            function = call.get("function") or {}
                            arguments, _ = _parse_arguments(function.get("arguments"))
                            blocks.append(format_tool_call(function.get("name") or "", arguments or {}))
                        text = (text.rstrip() + "\n\n" if text.strip() else "") + "\n".join(blocks)
                        if not parser_warned:
                            parser_warned = True
                            warnings.append(
                                "the server returned structured tool_calls: the qwen layout expects the "
                                "raw text (start SGLang without --tool-call-parser)"
                            )
                    calls = parse_text_tool_calls(text)
                    assistant = assistant_message_fields(reasoning, text)
                    recorded = dict(assistant)
                    if calls:
                        recorded["tool_calls"] = calls  # for the readers of messages.json; not sent
                    if reasoning:
                        recorded["reasoning_content"] = reasoning
                    replied_text = text
            # Only reuse a raw reply that the server can replay verbatim.
            response_id = response.get("id")
            previous_id = None
            if (
                reuse
                and not server_split
                and len(response["choices"]) == 1
                and isinstance(content, str)
                and isinstance(response_id, str)
                and response_id.startswith("chatcmpl-pyrua-")
            ):
                previous_id = response_id
            transcript.messages.append(assistant)
            transcript.recorded.append(recorded)
            if replied_text:
                last_text = replied_text
            event(
                "assistant",
                tool_calls=[c.get("function", {}).get("name") for c in calls],
                text_chars=len(replied_text),
                reasoning_chars=len(reasoning or ""),
                finish_reason=choice.get("finish_reason"),
                **({"unclosed_think": True} if unclosed_think else {}),
                usage=usage,
            )
            if not calls:
                done = (
                    arm_toolkit.finish is not None
                    or (robot_over is None and arm_toolkit.robo._reported_success())
                    or arm_toolkit.turn_budget_exhausted
                    or (robot_over is not None and robot_over())
                )
                if done or nudges_left == 0:
                    break
                nudges_left -= 1
                if is_openai_tools:
                    nudge_msg = (
                        "Your previous response hit the token limit before calling a tool. "
                        "Please issue a concise `python` or `finish` tool call."
                        if choice.get("finish_reason") == "length"
                        else CODER_NUDGE_TEXT
                    )
                    transcript.add({"role": "user", "content": nudge_msg})
                else:
                    transcript.add({"role": "user", "content": wrap(CODER_NUDGE_TEXT)})
                event("nudge", left=nudges_left)
                continue
            # every result and its images go into one wrapped `user` message (qwen)
            # or 1:1 `role="tool"` messages + optional `user` image message (openai_tools)
            results: list[tuple[str, list[tuple[str, bytes]]]] = []
            openai_results: list[tuple[str, str, list[tuple[str, bytes]]]] = []
            malformed = 0
            for index, call in enumerate(calls):
                function = call.get("function") or {}
                name = function.get("name") or ""
                call_id = call.get("id") or f"call_{requests}_{index}"
                call["id"] = call_id  # the replayed assistant message must carry the id we answer
                tool_calls[name] = tool_calls.get(name, 0) + 1
                arguments, problem = _parse_arguments(function.get("arguments"))
                t0 = time.perf_counter()
                if problem:
                    malformed += 1
                    result = ArmResult({"error": problem})
                else:
                    result = _execute_with_deadline(
                        arm_toolkit, name, arguments or {}, remaining(), stop_once
                    )
                elapsed = time.perf_counter() - t0
                tool_requests.append(
                    {"request": requests, "tool": name, "elapsed_s": round(elapsed, 3)}
                )
                names = result.result.get("images") or []
                call_images: list[tuple[str, bytes]] = []
                for position, data in enumerate(result.images):
                    label = names[position] if position < len(names) else f"image_{position}"
                    wire_data = _encode_wire_image(
                        data,
                        fmt=image_transport_format,
                        jpeg_quality=jpeg_quality,
                        jpeg_subsampling=jpeg_subsampling,
                    )
                    call_images.append(
                        (f"{label}.png" if not label.endswith(".png") else label, wire_data)
                    )
                result_text = _tool_result_text(result)
                results.append((result_text, call_images))
                openai_results.append((call_id, result_text, call_images))
                event(
                    "tool",
                    tool=name,
                    call_id=call_id,
                    elapsed_s=round(elapsed, 3),
                    ok="error" not in result.result,
                    images=len(call_images),
                    terminated=arm_toolkit.robo._reported_success(),
                )
            if is_openai_tools:
                transcript.add_openai_tool_results(openai_results)
            else:
                transcript.add_observation(results)
            # `finish` only ends the episode when the toolkit actually recorded it: a call whose
            # arguments did not parse never reached the tool, and the agent must see the error.
            if arm_toolkit.finish is not None:
                break
            if malformed and malformed == len(calls):
                malformed_streak += 1
                if malformed_streak > max_malformed_streak:
                    warnings.append(
                        f"{malformed_streak} consecutive replies whose tool arguments did not parse"
                    )
                    status, returncode = "malformed", 2
                    break
            else:
                malformed_streak = 0
    finally:
        if status == "timeout":
            stop_once()
        (out_dir / "messages.json").write_text(
            json.dumps(transcript.recorded, indent=1, ensure_ascii=False, default=str),
            encoding="utf-8",
        )
        (out_dir / "last_message.md").write_text(last_text or "", encoding="utf-8")

    return {
        "runtime": "openai",
        "model": model,
        "models": [model],
        "base_url": base_url,
        "input_tokens": totals["prompt"],
        "cached_input_tokens": totals["cached"],
        "output_tokens": totals["completion"],
        "reasoning_output_tokens": totals["reasoning"],
        "total_tokens": totals["prompt"] + totals["completion"],
        "requests": requests,
        "request_profile": request_profile,
        "request_latency_s": request_latency,
        "api_timing": _timing_totals(api_timing),
        "finish_reasons": finish_reasons,
        "turns": len(arm_toolkit.turns),
        "tool_calls": tool_calls,
        "tool_requests": tool_requests,
        "errors": errors,
        "warnings": warnings,
        "compactions": 0,
        "max_turns_hit": max_turns_hit,
        "status": status,
        "returncode": returncode,
        "elapsed_s": round(time.perf_counter() - started, 3),
        "messages": len(transcript.recorded),
        "images_sent": transcript._image_index,
        "options": {
            "model": model,
            "max_turns": max_turns,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "extra_body": extra_body or {},
            "nudges": nudges,
            "retries": retries,
            "request_timeout_s": request_timeout_s,
            "images": len(image_paths),
            "layout": protocol,
            "api_protocol": protocol,
            "reasoning_effort": effort,
            "max_replies": max_replies,
            "thinking": thinking,
            "episode_end": episode_end,
        },
    }


__all__ = [
    "API_PROTOCOLS",
    "FATAL_RATE_LIMIT_CODES",
    "SERVER_BUSY_WAIT_S",
    "DEFAULT_NUDGES",
    "DEFAULT_RETRIES",
    "DEFAULT_TIMEOUT_S",
    "OpenAIRuntimeError",
    "build_openai_tools_body",
    "default_prompt_cache_key",
    "estimate_api_cost_usd",
    "httpx_transport",
    "image_part",
    "normalize_api_protocol",
    "normalize_reasoning_effort",
    "openai_tools",
    "run_openai_agent",
]
