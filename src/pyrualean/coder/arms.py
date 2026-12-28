# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""The tools a program drives the robot with: ``python(code)`` and ``finish``.

``python`` runs the code in a *persistent* namespace where ``robo`` lives, like a notebook cell:
variables and functions defined in one call are available in the next.  A result holds what the
code produced (stdout, stderr, the exception if any, the value of a trailing expression), the
call's number and run time, and the camera images the code asked for with ``robo.show`` or
``display``; nothing about the robot is added.  ``finish(status, summary)`` ends the episode.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import json
import math
import threading
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._backend import EpisodeFinished
from ._robot import RobotBase
from .sandbox import audit_source, blocked_names, make_builtins

#: A tool result's text is cut at this many characters.
MAX_TEXT_CHARS = 20_000


@dataclass
class ArmResult:
    """What a tool call hands back: ``result`` (a dict) and the images attached to it."""

    result: dict[str, Any]
    images: list[bytes] = field(default_factory=list)

    @property
    def content_blocks(self) -> list[dict[str, Any]]:
        text = json.dumps(self.result, indent=2, ensure_ascii=False, default=str)
        if len(text) > MAX_TEXT_CHARS:
            text = text[:MAX_TEXT_CHARS] + "\n[truncated]"
        blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for data in self.images:
            blocks.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": base64.b64encode(data).decode("ascii"),
                    },
                }
            )
        return blocks


def _to_png(item: Any) -> bytes:
    """Encode a numpy array, PIL image or PNG bytes as PNG bytes."""
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    from PIL import Image

    if hasattr(item, "save") and hasattr(item, "mode"):
        image = item
    else:
        import numpy as np

        array = np.asarray(item)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        image = Image.fromarray(array)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _trim(text: str, limit: int = 8000) -> str:
    if len(text) <= limit:
        return text
    return (
        text[: limit // 2]
        + f"\n... [{len(text) - limit} chars omitted] ...\n"
        + text[-limit // 2 :]
    )


def _blocked_message(names: list[str], what: str) -> str:
    """Why a cell was not run (it named :func:`pyrualean.coder.sandbox.blocked_names` members)."""

    return (
        f"SandboxError: {', '.join(names)} may not be used by policy code; the {what} was not "
        "run.  Stay within the documented `robo` API."
    )


class ArmToolkit:
    """The tool surface around one robot (a :class:`RobotBase`): ``python`` and ``finish``.

    ``max_turns`` is the episode's ``python``-call budget: once it is spent, further calls are
    refused and the episode is ended on the robot.  ``episode_end`` is the episode's protocol
    (:mod:`pyrualean.coder.episode_end`): under ``finish`` a result says when no native action is
    taken
    any more (:data:`pyrualean.coder.episode_end.EPISODE_OVER_NOTICE`).
    """

    def __init__(
        self,
        robo: RobotBase,
        *,
        workspace: Path,
        max_turns: int | None = None,
        episode_end: str = "finish",
    ) -> None:
        from .episode_end import check_episode_end

        self.episode_end = check_episode_end(episode_end)
        self.robo = robo
        self.workspace = Path(workspace)
        self.workspace.mkdir(parents=True, exist_ok=True)
        #: Decision budget: at most this many `python` calls.
        self.max_turns = max_turns
        self.turn_budget_exhausted = False
        self.finish: dict[str, Any] | None = None
        self.turns: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._displayed: list[Any] = []
        #: Audit flags of every cell that raised any (host-side only).
        self.sandbox_flags: list[dict[str, Any]] = []
        self._last_flags: list[str] = []
        self._builtins = make_builtins(self.workspace)
        self._globals: dict[str, Any] = {
            "__name__": "__policy__",
            "__builtins__": self._builtins,
            "robo": robo,
            "math": math,
            "time": time,
            "display": self._display,
            "log": print,
        }
        try:
            import numpy as np

            self._globals["np"] = np
            self._globals["numpy"] = np
        except ImportError:  # pragma: no cover - numpy is expected at runtime
            pass
        self._cell_index = 0

    def _display(self, image: Any) -> None:
        """Attach an image (numpy array, PIL image or PNG bytes) to this turn's result."""
        self._displayed.append(image)

    # -- the tool surface ---------------------------------------------------

    def get_tools_spec(self) -> list[dict[str, Any]]:
        from .harness import coder_tools

        return coder_tools()

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> ArmResult:
        with self._lock:
            started = time.perf_counter()
            calls_before = len(self.robo._ledger)
            steps_before = self.robo._backend.env_steps()
            try:
                # A reply can batch calls after finish. Record an error for each
                # without running another cell or replacing the first finish.
                if self.finish is not None:
                    result = ArmResult({"error": "episode already ended by finish"})
                elif name == "finish":
                    result = self._finish(input_dict)
                elif name == "python":
                    result = self._python(str(input_dict.get("code", "")))
                else:
                    result = ArmResult({"error": f"unknown tool: {name}"})
            except Exception as exc:  # noqa: BLE001 - never crash the loop
                result = ArmResult({"error": f"{type(exc).__name__}: {exc}"})
            moved_flag = any(r.stateful for r in self.robo._ledger.records[calls_before:])
            steps_after = self.robo._backend.env_steps()
            steps_delta = (
                steps_after - steps_before
                if steps_before is not None and steps_after is not None
                else None
            )
            flags, self._last_flags = self._last_flags, []
            self.turns.append(
                {
                    "index": len(self.turns),
                    "tool": name,
                    "elapsed_s": round(time.perf_counter() - started, 3),
                    "ok": "error" not in result.result,
                    "moved": bool(result.result.get("moved", moved_flag)),
                    "env_steps": result.result.get("env_steps", steps_delta),
                    "terminated": self.robo._reported_success(),
                    "sandbox_flags": flags,
                }
            )
            if flags:
                self.sandbox_flags.append({"turn": len(self.turns) - 1, "flags": flags})
            return result

    # -- tools ----------------------------------------------------------------

    def _finish(self, args: dict[str, Any]) -> ArmResult:
        self.finish = {
            "status": str(args.get("status", "")),
            "summary": str(args.get("summary", "")),
        }
        return ArmResult({"ok": True, **self.finish})

    def _snapshot(self) -> tuple[int, int | None]:
        return len(self.robo._ledger), self.robo._backend.env_steps()

    def _episode_over(self) -> bool:
        """Under ``finish``, whether no native action is taken any more and ``finish`` is still to
        be called: the robot's budget is spent (the state's ``truncated``), or whoever owns the
        environment has ended the episode (``episode_over``: a check that failed it, or the
        evaluation client's own end).  Never under ``evaluator``."""

        if self.episode_end != "finish" or self.finish is not None:
            return False
        try:
            if getattr(self.robo, "_truncated", False):
                return True
            over = getattr(self.robo._backend, "episode_over", None)
            return bool(callable(over) and over())
        except Exception:  # noqa: BLE001 - a failed read is not an end
            return False

    def _feedback(self, extra: dict[str, Any]) -> ArmResult:
        result: dict[str, Any] = dict(extra)
        if self._episode_over():
            # the finish protocol: the model has one reply left, and it is told so (as by the call
            # budget's refusal); not whether the task is done
            from .episode_end import EPISODE_OVER_KEY, EPISODE_OVER_NOTICE

            result[EPISODE_OVER_KEY] = EPISODE_OVER_NOTICE
        return self._attach_images(result)

    def _attach_images(self, result: dict[str, Any]) -> ArmResult:
        images: list[bytes] = []
        requested = self.robo._take_show_requests()
        wanted = self.robo._show_artifacts(requested)
        attached: list[str] = []
        for name in wanted:
            try:
                images.append(self.robo.artifact(name))
                attached.append(name)
            except Exception:  # noqa: BLE001 - image is optional
                continue
        displayed, self._displayed = self._displayed, []
        for index, item in enumerate(displayed):
            try:
                images.append(_to_png(item))
                attached.append(f"display_{index}")
            except Exception as exc:  # noqa: BLE001 - reported, not fatal
                result.setdefault("display_errors", []).append(f"{type(exc).__name__}: {exc}")
        if attached:
            result["images"] = attached
        return ArmResult(result, images)

    def _budget_left(self, used: int) -> bool:
        """False once the decision budget is spent; ends the episode on the robot."""
        if self.max_turns is None or used < self.max_turns:
            return True
        if not self.turn_budget_exhausted:
            self.turn_budget_exhausted = True
            self.robo._stop_episode("call_budget")
        return False

    def _python(self, code: str) -> ArmResult:
        if not self._budget_left(self._cell_index):
            return ArmResult(
                {
                    "error": "call budget exhausted: the episode is over, call finish",
                    "cell": self._cell_index,
                }
            )
        self._cell_index += 1
        index = self._cell_index
        (self.workspace / f"cell_{index:03d}.py").write_text(code, encoding="utf-8")
        self._last_flags = audit_source(code, workspace=self.workspace)
        self._snapshot()  # the backend's step counter is read before every cell, as it always was
        stdout, stderr = io.StringIO(), io.StringIO()
        extra: dict[str, Any] = {"cell": index}
        blocked = blocked_names(code)
        if blocked:
            extra["exception"] = _blocked_message(blocked, "cell")
            return self._feedback(extra)
        started = time.perf_counter()
        try:
            tree = ast.parse(code, filename=f"<cell {index}>")
        except SyntaxError as exc:
            extra["exception"] = f"SyntaxError: {exc}"
            return self._feedback(extra)
        tail: ast.Expr | None = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            tail = tree.body.pop()  # type: ignore[assignment]
        try:
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                exec(  # noqa: S102 - running the model's code is the point of this tool
                    compile(tree, f"<cell {index}>", "exec"), self._globals
                )
                if tail is not None:
                    value = eval(  # noqa: S307 - trailing expression echo
                        compile(ast.Expression(tail.value), f"<cell {index}>", "eval"),
                        self._globals,
                    )
                    if value is not None:
                        extra["value"] = _trim(repr(value), 4000)
        except EpisodeFinished as exc:
            extra["episode_finished"] = exc.reason
        except SystemExit as exc:  # exit()/quit() are removed, sys is not importable
            extra["exception"] = f"SystemExit: {exc}"
        except Exception:  # noqa: BLE001 - reported to the agent
            extra["exception"] = _trim(traceback.format_exc(), 4000)
        extra["stdout"] = _trim(stdout.getvalue())
        extra["stderr"] = _trim(stderr.getvalue())
        extra["elapsed_s"] = round(time.perf_counter() - started, 2)
        return self._feedback(extra)


__all__ = ["MAX_TEXT_CHARS", "ArmResult", "ArmToolkit"]
