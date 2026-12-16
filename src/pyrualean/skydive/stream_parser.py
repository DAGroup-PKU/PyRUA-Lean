# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Incremental streaming XML tool-call parser and Python AST statement splitter.

Turns a turn-based Qwen3.8-27B SSE token stream into a live stream of executable
top-level Python statements + speculative read-only perception prefetch hints:

- Recognizes Qwen XML ``<tool_call><function=python><parameter=code>...</parameter></function></tool_call>``
  and ``<tool_call><function=finish>...`` blocks incrementally as tokens arrive.
- Respects ``thinking=True/False`` with the exact same cut rule as :mod:`pyrualean.qwen_layout`
  (nothing inside an unclosed ``<think>`` block ever executes).
- Splits streamed Python code into complete top-level statements using Python's own
  ``tokenize`` + ``ast.parse`` so compound blocks (``if/elif/else``, ``try/except/finally``,
  ``for/else``, ``while/else``, ``def``, ``class``, ``with``, ``match/case``), multiline
  strings, and nested parentheses are NEVER split mid-construct.
- Emits :class:`PrefetchHint` the moment a string literal inside ``robo.locate('...')``
  or ``robo.segment('...')`` closes in the token stream (before the statement or cell even
  finishes!), allowing GPU SAM3 to warm the cache concurrently with LLM decoding.
"""

from __future__ import annotations

import ast
import io
import json
import re
import tokenize
from dataclasses import dataclass, field
from typing import Any

# Clauses that can legally continue an already-indented compound block on the next
# zero-indent line. We MUST wait one more zero-indent line (or end-of-code) before
# emitting a compound block that could still receive one of these continuations.
_CONTINUATION_KEYWORDS: dict[str, frozenset[str]] = {
    "if": frozenset({"elif", "else"}),
    "elif": frozenset({"elif", "else"}),
    "for": frozenset({"else"}),
    "async for": frozenset({"else"}),
    "while": frozenset({"else"}),
    "try": frozenset({"except", "else", "finally"}),
    "except": frozenset({"except", "else", "finally"}),
    "else": frozenset({"finally"}),
}

_DECORATOR_OR_COMPOUND = frozenset(
    {"if", "for", "while", "try", "with", "def", "class", "async", "match", "@"}
)

_PREFETCH_RE = re.compile(
    r"robo\.(locate|segment)\(\s*(['\"])([^'\"\n]{2,120})\2"
    r"(?:[^()\n]{0,80}?camera\s*=\s*(['\"])(cam_(?:head|left_wrist|right_wrist))\4"
    r"|(?:\s*,\s*(['\"])(cam_(?:head|left_wrist|right_wrist))\6))?"
    r"[^()\n]{0,60}\)"
)


@dataclass(frozen=True)
class StatementChunk:
    """One syntactically complete top-level Python statement/block ready to run."""

    call_index: int
    stmt_index: int
    code: str
    is_final: bool = False


@dataclass(frozen=True)
class PrefetchHint:
    """Speculative read-only SAM3 perception hint extracted from the live stream."""

    call_index: int
    method: str  # "locate" | "segment"
    text_prompt: str
    camera: str = "cam_head"


@dataclass(frozen=True)
class ToolCallEvent:
    """A non-streaming tool call (e.g. ``finish``) or end of a streamed ``python`` call."""

    call_index: int
    name: str
    arguments: dict[str, Any]
    streamed: bool = False
    call_id: str | None = None
    raw_arguments: str | None = None
    parse_error: str | None = None


def _leading_keyword(line: str) -> str:
    s = line.lstrip()
    if not s or s.startswith("#"):
        return ""
    if s.startswith("@"):
        return "@"
    if s.startswith("async "):
        rest = s[6:].lstrip()
        first = re.match(r"[A-Za-z_]\w*", rest)
        if first and first.group(0) in ("def", "for", "with"):
            return f"async {first.group(0)}"
        return "async"
    m = re.match(r"[A-Za-z_]\w*", s)
    return m.group(0) if m else ""


def _indent_of(line: str) -> int:
    expanded = line.expandtabs(4)
    return len(expanded) - len(expanded.lstrip(" "))


def _brackets_and_strings_balanced(source: str) -> bool:
    """True iff ``source`` has zero unclosed brackets/parens/braces or multiline strings."""
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (tokenize.TokenError, IndentationError):
        return False
    depth = 0
    for tok in tokens:
        if tok.type == tokenize.OP:
            if tok.string in "([{":
                depth += 1
            elif tok.string in ")]}":
                depth -= 1
    if depth != 0:
        return False
    # Backslash line continuation at the very end means incomplete logical line
    stripped = source.rstrip(" \t\r\n")
    if stripped.endswith("\\"):
        return False
    return True


def _is_valid_python_block(source: str) -> bool:
    if not source.strip():
        return False
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return bool(tree.body)


class IncrementalPythonSplitter:
    """Splits a live stream of Python source into complete top-level statement chunks.

    Guarantee: concatenating all emitted chunks equals the full code (modulo blank/comment
    lines folded into adjacent chunks), and executing chunks sequentially in one persistent
    namespace produces identical semantics to executing the full cell at once.
    """

    def __init__(self, call_index: int = 0) -> None:
        self.call_index = int(call_index)
        self._line_buf = ""
        self._pending_lines: list[str] = []
        self._in_compound = False
        self._compound_head = ""
        self._has_compound_body = False
        self._stmt_index = 0
        self._full_code_parts: list[str] = []
        self._emitted_code_parts: list[str] = []
        self._seen_prefetch: set[tuple[str, str]] = set()
        self._prefetch_scan_pos = 0
        self._prefetch_text = ""

    @property
    def full_code(self) -> str:
        return "".join(self._full_code_parts)

    @property
    def emitted_code(self) -> str:
        return "".join(self._emitted_code_parts)

    def feed(self, text: str) -> list[StatementChunk | PrefetchHint]:
        """Feed newly streamed characters of Python code; returns ready events."""
        if not text:
            return []
        self._full_code_parts.append(text)
        self._prefetch_text += text
        events: list[StatementChunk | PrefetchHint] = []

        # 1. Speculative read-only perception prefetch hints (fires as soon as call closes `)`)
        scan_start = max(0, self._prefetch_scan_pos - 200)
        for m in _PREFETCH_RE.finditer(self._prefetch_text, scan_start):
            method = m.group(1)
            prompt = m.group(3).strip()
            camera = m.group(5) or m.group(7) or "cam_head"
            key = (camera, prompt)
            if prompt and key not in self._seen_prefetch:
                self._seen_prefetch.add(key)
                events.append(PrefetchHint(self.call_index, method, prompt, camera))
        self._prefetch_scan_pos = len(self._prefetch_text)

        # 2. Line-by-line statement boundary detection
        self._line_buf += text
        while "\n" in self._line_buf:
            line, self._line_buf = self._line_buf.split("\n", 1)
            full_line = line + "\n"
            events.extend(self._process_line(full_line))
        return events

    def finish(self) -> list[StatementChunk]:
        """Flush any remaining buffered code at ``</parameter>``."""
        if self._line_buf:
            self._pending_lines.append(self._line_buf)
            self._line_buf = ""
        if not self._pending_lines:
            return []
        chunk = "".join(self._pending_lines)
        self._pending_lines.clear()
        self._in_compound = False
        self._compound_head = ""
        self._has_compound_body = False
        if not chunk.strip():
            # Keep trailing whitespace/comments accounted for, don't emit empty exec
            self._emitted_code_parts.append(chunk)
            return []
        return [self._emit(chunk, is_final=True)]

    def _emit(self, code: str, *, is_final: bool = False) -> StatementChunk:
        idx = self._stmt_index
        self._stmt_index += 1
        self._emitted_code_parts.append(code)
        return StatementChunk(self.call_index, idx, code, is_final=is_final)

    def _process_line(self, line: str) -> list[StatementChunk]:
        stripped = line.strip()
        indent = _indent_of(line)
        kw = _leading_keyword(line)

        # Blank or comment line: attach to current pending buffer
        if not stripped or stripped.startswith("#"):
            self._pending_lines.append(line)
            return []

        # If we already have a compound block buffered and a NEW zero-indent line arrives:
        if self._in_compound and indent == 0:
            # Check if we are still inside an unclosed multiline string/bracket of the pending block
            current_src = "".join(self._pending_lines)
            if not _brackets_and_strings_balanced(current_src):
                self._pending_lines.append(line)
                return []
            # Check if this line continues the compound block (elif/else/except/finally)
            # or is the header following a decorator (@...)
            continuations = _CONTINUATION_KEYWORDS.get(self._compound_head, frozenset())
            if self._compound_head == "@" and kw in ("def", "class", "async def", "@"):
                self._pending_lines.append(line)
                if kw != "@":
                    self._compound_head = kw
                return []
            if kw in continuations:
                self._pending_lines.append(line)
                self._compound_head = kw
                self._has_compound_body = False
                return []
            # Otherwise, the compound block is COMPLETE -> emit it first, then process `line`!
            emitted: list[StatementChunk] = []
            if _is_valid_python_block(current_src):
                emitted.append(self._emit(current_src))
                self._pending_lines = []
                self._in_compound = False
                self._compound_head = ""
                self._has_compound_body = False
                # Re-process the new top-level line on a clean buffer
                emitted.extend(self._process_line(line))
                return emitted
            # Not valid yet (e.g. edge case), keep accumulating
            self._pending_lines.append(line)
            return []

        # Append line to pending buffer
        self._pending_lines.append(line)
        if self._in_compound:
            if indent > 0:
                self._has_compound_body = True
            return []

        # Starting a new top-level construct?
        if indent == 0 and kw in _DECORATOR_OR_COMPOUND:
            # Could be a compound statement (if/for/while/try/with/def/class/match) or decorator
            # Check if it's a one-line compound (e.g. `if x: return`) vs multiline (`if x:`)
            self._in_compound = True
            self._compound_head = kw
            self._has_compound_body = False
            return []

        # Simple top-level statement: check if balanced and valid AST!
        candidate = "".join(self._pending_lines)
        if _brackets_and_strings_balanced(candidate) and _is_valid_python_block(candidate):
            self._pending_lines = []
            return [self._emit(candidate)]
        return []


# -- Streaming XML tool-call parser for Qwen3.8-27B ------------------------------

_OPEN_FUNC_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>")
_OPEN_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>")
_CLOSE_PARAM = "</parameter>"
_CLOSE_CALL = "</tool_call>"
_CLOSE_FUNC = "</function>"


class StreamingToolCallParser:
    """Incrementally parses Qwen3.8-27B's raw token stream into live events.

    Events emitted by :meth:`feed` and :meth:`finalize`:
    - :class:`PrefetchHint`: speculative read-only SAM3 prompt detected inside streamed code
    - :class:`StatementChunk`: complete top-level Python statement ready to execute NOW
    - :class:`ToolCallEvent`: completed tool call (``python`` summary or ``finish``/other)
    """

    def __init__(self, *, thinking: bool = False) -> None:
        self.thinking = bool(thinking)
        self.raw_chunks: list[str] = []
        self._think_closed = not thinking
        self._buf = ""
        self._state = "TEXT"  # TEXT | IN_FUNC | IN_PYTHON_CODE | IN_PARAM_VALUE
        self._call_index = -1
        self._cur_func = ""
        self._cur_param = ""
        self._cur_params: dict[str, str] = {}
        self._param_buf = ""
        self._strip_leading_nl = False
        self._splitter: IncrementalPythonSplitter | None = None
        self._in_streamed_python = False
        self._all_tool_calls: list[ToolCallEvent] = []
        self._active_call_prefix = ""  # raw XML text up to start of current <parameter=code>
        # raw_text offsets per call index: "start" (<tool_call>), "code" (after <parameter=code>),
        # "end" (after </tool_call>).  ``_buf`` is always a suffix of ``raw_text``.
        self._raw_len = 0
        self._call_spans: dict[int, dict[str, int]] = {}
        self.truncated = False  # the stream ended inside a python cell (max_tokens / dropped)

    @property
    def raw_text(self) -> str:
        return "".join(self.raw_chunks)

    @property
    def think_closed(self) -> bool:
        return self._think_closed

    @property
    def tool_calls(self) -> list[ToolCallEvent]:
        return list(self._all_tool_calls)

    def seed_prefix(self, prefix: str) -> list[StatementChunk | PrefetchHint | ToolCallEvent]:
        """Pre-seed the parser with an assistant prefix sent via ``continue_final_message``.

        Advances the XML / Python-splitter state machine identically to receiving those
        characters over SSE so ``raw_text`` and ``committed_text`` stay byte-accurate.
        """
        if not prefix:
            return []
        if not self._think_closed and "<think>" not in prefix and "<tool_call>" in prefix:
            self._think_closed = True
        return self.feed(prefix)

    def partial_closed_raw_text(self, executed_code: str) -> str:
        """Build a cleanly closed raw assistant text when a stream was aborted mid-code.

        Ensures the transcript only claims code that actually ran (or was preempted),
        preventing Qwen3.8-27B from hallucinating that aborted lines 4..N executed.
        """
        python_calls = [
            ci for ci, span in self._call_spans.items() if "code" in span and "end" not in span
        ]
        if not python_calls:
            return self.raw_text
        return self.committed_text(max(python_calls), executed_code)

    def committed_text(self, call_index: int | None, executed_code: str, done_calls: int = 0) -> str:
        """The raw reply cut down to what ran, for a reply whose stream was cut short.

        ``call_index`` is the python call whose statements ``executed_code`` ran (None when no
        cell was open); the text keeps the calls before it and closes that one after the
        executed code.  Without executed code the reply is cut where the first call that did
        not run (index ``done_calls``, or ``call_index``) begins.
        """
        raw = self.raw_text
        span = self._call_spans.get(call_index) if call_index is not None else None
        if span is not None and "code" in span and executed_code.strip():
            body = executed_code.rstrip("\n")
            return f"{raw[: span['code']]}\n{body}\n</parameter>\n</function>\n</tool_call>"
        first_unrun = call_index if call_index is not None else done_calls
        span = self._call_spans.get(first_unrun)
        if span is not None:
            return raw[: span["start"]]
        return raw

    def feed(self, token: str) -> list[StatementChunk | PrefetchHint | ToolCallEvent]:
        if not token:
            return []
        self.raw_chunks.append(token)
        self._raw_len += len(token)
        self._buf += token
        events: list[StatementChunk | PrefetchHint | ToolCallEvent] = []

        # State machine loop
        while True:
            # Gate on </think> when thinking=True (exact qwen_layout rule), and skip any later
            # <think>...</think> block the way strip_thinking does
            if not self._think_closed:
                idx = self._buf.find("</think>")
                if idx < 0:
                    # Keep only a small tail to catch a split `</think>` tag
                    if len(self._buf) > 32:
                        self._buf = self._buf[-32:]
                    break
                self._buf = self._buf[idx + len("</think>") :]
                self._think_closed = True

            if self._state == "TEXT":
                m = _OPEN_FUNC_RE.search(self._buf)
                think = self._buf.find("<think>")
                if think >= 0 and (m is None or think < m.start()):
                    self._buf = self._buf[think + len("<think>") :]
                    self._think_closed = False
                    continue
                if not m:
                    # Retain tail in case `<tool_call><function=...` spans chunks
                    if len(self._buf) > 128 and "<tool_call>" not in self._buf:
                        self._buf = self._buf[-32:]
                    break
                self._call_index += 1
                self._call_spans[self._call_index] = {
                    "start": self._raw_len - len(self._buf) + m.start()
                }
                self._cur_func = m.group(1)
                self._cur_params = {}
                self._in_streamed_python = False
                self._buf = self._buf[m.end() :]
                self._state = "IN_FUNC"
                continue

            if self._state == "IN_FUNC":
                # Check if </tool_call> arrives before another <parameter=...>
                close_pos = self._buf.find(_CLOSE_CALL)
                param_m = _OPEN_PARAM_RE.search(self._buf)
                if close_pos >= 0 and (param_m is None or close_pos < param_m.start()):
                    self._buf = self._buf[close_pos + len(_CLOSE_CALL) :]
                    self._call_spans[self._call_index]["end"] = self._raw_len - len(self._buf)
                    ev = ToolCallEvent(
                        call_index=self._call_index,
                        name=self._cur_func,
                        arguments=dict(self._cur_params),
                        streamed=self._in_streamed_python,
                    )
                    self._all_tool_calls.append(ev)
                    events.append(ev)
                    self._state = "TEXT"
                    self._in_streamed_python = False
                    continue
                if param_m:
                    self._cur_param = param_m.group(1)
                    self._buf = self._buf[param_m.end() :]
                    self._strip_leading_nl = True
                    if self._cur_func == "python" and self._cur_param == "code":
                        self._call_spans[self._call_index]["code"] = self._raw_len - len(self._buf)
                        self._splitter = IncrementalPythonSplitter(self._call_index)
                        self._in_streamed_python = True
                        self._state = "IN_PYTHON_CODE"
                    else:
                        self._param_buf = ""
                        self._state = "IN_PARAM_VALUE"
                    continue
                break

            if self._state == "IN_PYTHON_CODE":
                assert self._splitter is not None
                if self._strip_leading_nl:
                    if not self._buf:
                        break
                    if self._buf.startswith("\n"):
                        self._buf = self._buf[1:]
                    self._strip_leading_nl = False
                    if not self._buf:
                        break
                end_pos = self._buf.find(_CLOSE_PARAM)
                if end_pos >= 0:
                    code_tail = self._buf[:end_pos]
                    events.extend(self._splitter.feed(code_tail))
                    events.extend(self._splitter.finish())
                    full = self._splitter.full_code
                    if full.endswith("\n"):
                        full = full[:-1]
                    self._cur_params["code"] = full
                    self._buf = self._buf[end_pos + len(_CLOSE_PARAM) :]
                    self._splitter = None
                    self._state = "IN_FUNC"
                    continue
                # Hold back at most len("</parameter>") - 1 chars in case the closing tag is split
                hold = len(_CLOSE_PARAM) - 1
                if len(self._buf) > hold:
                    safe = self._buf[:-hold]
                    self._buf = self._buf[-hold:]
                    events.extend(self._splitter.feed(safe))
                break

            if self._state == "IN_PARAM_VALUE":
                if self._strip_leading_nl:
                    if not self._buf:
                        break
                    if self._buf.startswith("\n"):
                        self._buf = self._buf[1:]
                    self._strip_leading_nl = False
                    if not self._buf:
                        break
                end_pos = self._buf.find(_CLOSE_PARAM)
                if end_pos >= 0:
                    val = self._param_buf + self._buf[:end_pos]
                    if val.endswith("\n"):
                        val = val[:-1]
                    self._cur_params[self._cur_param] = val
                    self._param_buf = ""
                    self._buf = self._buf[end_pos + len(_CLOSE_PARAM) :]
                    self._state = "IN_FUNC"
                    continue
                hold = len(_CLOSE_PARAM) - 1
                if len(self._buf) > hold:
                    self._param_buf += self._buf[:-hold]
                    self._buf = self._buf[-hold:]
                break

        return events

    def finalize(self) -> list[StatementChunk | PrefetchHint | ToolCallEvent]:
        """End of stream.  A python cell still open here never got its ``</parameter>`` (cut by
        max_tokens, or the stream dropped): its unfinished tail is not run - the turn-based
        harness would not run any of an unclosed call - and :attr:`truncated` is set."""
        if self._state == "IN_PYTHON_CODE" and self._splitter is not None:
            self.truncated = True
        return []


# -- Streaming OpenAI structured tool_calls parser (GPT-6.3 Astra / OpenAI API) --

_JSON_SIMPLE_ESCAPES: dict[str, str] = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


class IncrementalJsonCodeExtractor:
    """Incrementally extracts and JSON-unescapes the ``"code"`` string from streamed tool arguments.

    Feeds decoded Python source live into :class:`IncrementalPythonSplitter` as each SSE
    ``delta.tool_calls[i].function.arguments`` fragment arrives, emitting :class:`PrefetchHint`
    and :class:`StatementChunk` before the tool call finishes streaming.
    """

    def __init__(self, call_index: int) -> None:
        self.call_index = int(call_index)
        self.splitter = IncrementalPythonSplitter(call_index)
        self._state = "SEEK_OBJ"
        # SEEK_OBJ | SEEK_KEY | IN_KEY | IN_KEY_ESC | IN_KEY_UNI | SEEK_COLON
        # | SEEK_CODE_VAL | IN_CODE | IN_CODE_ESC | IN_CODE_UNI | SKIP_VAL | DONE
        self._key_chars: list[str] = []
        self._uni_buf = ""
        self._high_surrogate: int | None = None
        self._skip_depth = 0
        self._skip_in_str = False
        self._skip_esc = False
        self.code_started = False
        self.code_closed = False
        self.obj_closed = False

    def _decode_unicode_unit(self, code_unit: int) -> str:
        if self._high_surrogate is not None:
            hi = self._high_surrogate
            self._high_surrogate = None
            if 0xDC00 <= code_unit <= 0xDFFF:
                cp = 0x10000 + ((hi - 0xD800) << 10) + (code_unit - 0xDC00)
                return chr(cp)
            return chr(hi) + chr(code_unit)
        if 0xD800 <= code_unit <= 0xDBFF:
            self._high_surrogate = code_unit
            return ""
        return chr(code_unit)

    def _flush_pending_surrogate(self) -> str:
        if self._high_surrogate is not None:
            hi = self._high_surrogate
            self._high_surrogate = None
            return chr(hi)
        return ""

    def feed(self, fragment: str) -> list[StatementChunk | PrefetchHint]:
        if not fragment or self._state == "DONE":
            return []
        events: list[StatementChunk | PrefetchHint] = []
        decoded_batch: list[str] = []

        def _flush_code() -> None:
            if decoded_batch:
                events.extend(self.splitter.feed("".join(decoded_batch)))
                decoded_batch.clear()

        for ch in fragment:
            st = self._state
            if st == "SEEK_OBJ":
                if ch.isspace():
                    continue
                if ch == "{":
                    self._state = "SEEK_KEY"
                else:
                    self._state = "DONE"
                continue

            if st == "SEEK_KEY":
                if ch.isspace() or ch == ",":
                    continue
                if ch == '"':
                    self._key_chars.clear()
                    self._state = "IN_KEY"
                elif ch == "}":
                    self.obj_closed = True
                    self._state = "DONE"
                else:
                    self._state = "DONE"
                continue

            if st == "IN_KEY":
                if ch == "\\":
                    self._state = "IN_KEY_ESC"
                elif ch == '"':
                    self._state = "SEEK_COLON"
                else:
                    self._key_chars.append(ch)
                continue

            if st == "IN_KEY_ESC":
                if ch == "u":
                    self._uni_buf = ""
                    self._state = "IN_KEY_UNI"
                else:
                    self._key_chars.append(_JSON_SIMPLE_ESCAPES.get(ch, ch))
                    self._state = "IN_KEY"
                continue

            if st == "IN_KEY_UNI":
                self._uni_buf += ch
                if len(self._uni_buf) == 4:
                    try:
                        self._key_chars.append(chr(int(self._uni_buf, 16)))
                    except ValueError:
                        self._key_chars.append("\\u" + self._uni_buf)
                    self._uni_buf = ""
                    self._state = "IN_KEY"
                continue

            if st == "SEEK_COLON":
                if ch.isspace():
                    continue
                if ch == ":":
                    key = "".join(self._key_chars)
                    if key == "code":
                        self._state = "SEEK_CODE_VAL"
                    else:
                        self._skip_depth = 0
                        self._skip_in_str = False
                        self._skip_esc = False
                        self._state = "SKIP_VAL"
                else:
                    self._state = "DONE"
                continue

            if st == "SEEK_CODE_VAL":
                if ch.isspace():
                    continue
                if ch == '"':
                    self.code_started = True
                    self._state = "IN_CODE"
                else:
                    self._skip_depth = 0
                    self._skip_in_str = False
                    self._skip_esc = False
                    self._state = "SKIP_VAL"
                continue

            if st == "IN_CODE":
                if ch == "\\":
                    self._state = "IN_CODE_ESC"
                elif ch == '"':
                    tail = self._flush_pending_surrogate()
                    if tail:
                        decoded_batch.append(tail)
                    _flush_code()
                    self.code_closed = True
                    events.extend(self.splitter.finish())
                    self._state = "AFTER_CODE"
                else:
                    tail = self._flush_pending_surrogate()
                    if tail:
                        decoded_batch.append(tail)
                    decoded_batch.append(ch)
                continue

            if st == "IN_CODE_ESC":
                if ch == "u":
                    self._uni_buf = ""
                    self._state = "IN_CODE_UNI"
                else:
                    tail = self._flush_pending_surrogate()
                    if tail:
                        decoded_batch.append(tail)
                    decoded_batch.append(_JSON_SIMPLE_ESCAPES.get(ch, ch))
                    self._state = "IN_CODE"
                continue

            if st == "IN_CODE_UNI":
                self._uni_buf += ch
                if len(self._uni_buf) == 4:
                    try:
                        decoded = self._decode_unicode_unit(int(self._uni_buf, 16))
                    except ValueError:
                        decoded = self._flush_pending_surrogate() + "\\u" + self._uni_buf
                    if decoded:
                        decoded_batch.append(decoded)
                    self._uni_buf = ""
                    self._state = "IN_CODE"
                continue

            if st == "SKIP_VAL":
                if self._skip_in_str:
                    if self._skip_esc:
                        self._skip_esc = False
                    elif ch == "\\":
                        self._skip_esc = True
                    elif ch == '"':
                        self._skip_in_str = False
                    continue
                if ch == '"':
                    self._skip_in_str = True
                elif ch in "{[":
                    self._skip_depth += 1
                elif ch in "}]":
                    if self._skip_depth == 0:
                        if ch == "}":
                            self.obj_closed = True
                            self._state = "DONE"
                    else:
                        self._skip_depth -= 1
                elif ch == "," and self._skip_depth == 0:
                    self._state = "SEEK_KEY"
                continue

            if st == "AFTER_CODE":
                if ch.isspace():
                    continue
                if ch == "}":
                    self.obj_closed = True
                    self._state = "DONE"
                elif ch == ",":
                    self._state = "SEEK_KEY"
                continue

        _flush_code()
        return events


@dataclass
class _OpenAICallSlot:
    index: int
    call_id: str | None = None
    name: str = ""
    raw_args_parts: list[str] = field(default_factory=list)
    extractor: IncrementalJsonCodeExtractor | None = None
    streamed: bool = False
    emitted_event: bool = False
    event: ToolCallEvent | None = None

    @property
    def raw_arguments(self) -> str:
        return "".join(self.raw_args_parts)


class OpenAIToolCallStreamParser:
    """Incrementally parses OpenAI streaming ``delta.tool_calls`` into live PyRUA-Duplex events.

    Emits the exact same :class:`PrefetchHint`, :class:`StatementChunk`, and :class:`ToolCallEvent`
    types as :class:`StreamingToolCallParser`, while preserving exact ``tool_call_id`` pairing and
    transactional rollback when a stream is aborted or truncated mid-cell.
    """

    def __init__(self, *, request_id: int = 1, enable_streaming: bool = True) -> None:
        self._request_id = int(request_id)
        self._enable_streaming = bool(enable_streaming)
        self.content_parts: list[str] = []
        self.reasoning_parts: list[str] = []
        self._slots: dict[int, _OpenAICallSlot] = {}
        self._all_tool_calls: list[ToolCallEvent] = []
        self.truncated = False

    @property
    def content_text(self) -> str:
        return "".join(self.content_parts)

    @property
    def reasoning_text(self) -> str:
        return "".join(self.reasoning_parts)

    @property
    def tool_calls(self) -> list[ToolCallEvent]:
        return list(self._all_tool_calls)

    def _get_slot(self, index: int) -> _OpenAICallSlot:
        slot = self._slots.get(index)
        if slot is None:
            slot = _OpenAICallSlot(index=index)
            self._slots[index] = slot
        return slot

    def call_id_for(self, call_index: int) -> str:
        slot = self._slots.get(call_index)
        if slot is not None:
            if not slot.call_id:
                slot.call_id = f"call_{self._request_id}_{call_index}"
            return slot.call_id
        return f"call_{self._request_id}_{call_index}"

    def _try_complete_streamed_slot(self, slot: _OpenAICallSlot) -> ToolCallEvent | None:
        if slot.emitted_event or slot.extractor is None or not slot.extractor.code_closed:
            return None
        if not slot.extractor.obj_closed:
            return None
        try:
            parsed = json.loads(slot.raw_arguments)
        except ValueError:
            return None
        if not isinstance(parsed, dict):
            return None
        cid = self.call_id_for(slot.index)
        ev = ToolCallEvent(
            call_index=slot.index,
            name=slot.name,
            arguments=parsed,
            streamed=True,
            call_id=cid,
            raw_arguments=slot.raw_arguments,
        )
        slot.emitted_event = True
        slot.event = ev
        self._all_tool_calls.append(ev)
        return ev

    def feed_chunk(self, chunk: dict[str, Any]) -> list[StatementChunk | PrefetchHint | ToolCallEvent]:
        events: list[StatementChunk | PrefetchHint | ToolCallEvent] = []
        ct = chunk.get("content")
        if isinstance(ct, str) and ct:
            self.content_parts.append(ct)
        rc = chunk.get("reasoning")
        if isinstance(rc, str) and rc:
            self.reasoning_parts.append(rc)

        tc_deltas = chunk.get("tool_calls") or []
        for tc in tc_deltas:
            if not isinstance(tc, dict):
                continue
            idx = int(tc.get("index", 0))
            slot = self._get_slot(idx)
            if tc.get("id"):
                slot.call_id = str(tc["id"])
            fn = tc.get("function") or {}
            if isinstance(fn, dict):
                if fn.get("name"):
                    slot.name += str(fn["name"])
                arg_frag = fn.get("arguments")
                if isinstance(arg_frag, str) and arg_frag:
                    slot.raw_args_parts.append(arg_frag)
                    if self._enable_streaming and slot.name == "python":
                        if slot.extractor is None:
                            slot.extractor = IncrementalJsonCodeExtractor(idx)
                            slot.streamed = True
                            # Replay everything accumulated so far for this slot
                            events.extend(slot.extractor.feed(slot.raw_arguments))
                        else:
                            events.extend(slot.extractor.feed(arg_frag))
                        done_ev = self._try_complete_streamed_slot(slot)
                        if done_ev is not None:
                            events.append(done_ev)
        return events

    def finalize(self, *, finish_reason: str | None = None) -> list[StatementChunk | PrefetchHint | ToolCallEvent]:
        events: list[StatementChunk | PrefetchHint | ToolCallEvent] = []
        for idx in sorted(self._slots):
            slot = self._slots[idx]
            if slot.emitted_event:
                continue
            cid = self.call_id_for(idx)
            raw = slot.raw_arguments
            if slot.streamed and slot.extractor is not None:
                if not slot.extractor.code_closed:
                    # Cut off mid-python-code (max_completion_tokens or dropped stream):
                    # never flush unfinished tail!
                    self.truncated = True
                    continue
                try:
                    parsed = json.loads(raw)
                    if not isinstance(parsed, dict):
                        parsed = {"code": slot.extractor.splitter.full_code}
                except ValueError:
                    # Code string closed cleanly, trailing `}` truncated or extra ws
                    parsed = {"code": slot.extractor.splitter.full_code}
                ev = ToolCallEvent(
                    call_index=idx,
                    name=slot.name,
                    arguments=parsed,
                    streamed=True,
                    call_id=cid,
                    raw_arguments=json.dumps(parsed, ensure_ascii=False),
                )
                slot.emitted_event = True
                slot.event = ev
                self._all_tool_calls.append(ev)
                events.append(ev)
                continue

            # Non-streamed tool call (finish, or python when streaming exec is disabled)
            if finish_reason == "length" and raw.strip():
                try:
                    parsed = json.loads(raw)
                except ValueError:
                    self.truncated = True
                    continue
            else:
                if not raw.strip():
                    parsed = {}
                    err = None
                else:
                    try:
                        parsed_obj = json.loads(raw)
                        if isinstance(parsed_obj, dict):
                            parsed = parsed_obj
                            err = None
                        else:
                            parsed = {}
                            err = "tool arguments must be a JSON object"
                    except ValueError as exc:
                        parsed = {}
                        err = f"tool arguments are not valid JSON: {exc}"
                ev = ToolCallEvent(
                    call_index=idx,
                    name=slot.name,
                    arguments=parsed,
                    streamed=False,
                    call_id=cid,
                    raw_arguments=raw if raw else "{}",
                    parse_error=err,
                )
                slot.emitted_event = True
                slot.event = ev
                self._all_tool_calls.append(ev)
                events.append(ev)
                continue

            if isinstance(parsed, dict):
                ev = ToolCallEvent(
                    call_index=idx,
                    name=slot.name,
                    arguments=parsed,
                    streamed=False,
                    call_id=cid,
                    raw_arguments=raw,
                )
                slot.emitted_event = True
                slot.event = ev
                self._all_tool_calls.append(ev)
                events.append(ev)
            else:
                self.truncated = True
        return events

    def build_committed_tool_calls(
        self,
        executed_specs: list[tuple[int, str, str | None]],
    ) -> list[dict[str, Any]]:
        """Build the exact OpenAI ``tool_calls`` list matching executed calls 1:1.

        ``executed_specs`` is ``[(call_index, call_id, override_code_or_None), ...]``.
        When ``override_code_or_None`` is provided (preempted/truncated python cell), its
        arguments are rewritten to ``json.dumps({"code": override_code})`` so the transcript
        records only statements that actually ran.
        """
        out: list[dict[str, Any]] = []
        for call_index, call_id, override_code in executed_specs:
            slot = self._slots.get(call_index)
            name = slot.name if slot is not None else "python"
            if override_code is not None:
                arg_str = json.dumps({"code": override_code.rstrip("\n")}, ensure_ascii=False)
            elif slot is not None and slot.event is not None and slot.event.parse_error is None:
                arg_str = json.dumps(slot.event.arguments, ensure_ascii=False)
            elif slot is not None:
                arg_str = slot.raw_arguments or "{}"
            else:
                arg_str = "{}"
            out.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": name, "arguments": arg_str},
                }
            )
        return out
