# Copyright 2026 PyRUA-Lean Contributors. Licensed under the Apache License, Version 2.0.
"""Run Skydive against the native Robot instance already owned by a PyRUA host."""

from __future__ import annotations

import ast
import inspect
import json
import math
import time
from collections import Counter
from dataclasses import fields, is_dataclass, replace
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread, Timer

import numpy as np

from .._backend import EpisodeFinished
from .._robot import RobotBase
from ..episode_end import EPISODE_OVER_NOTICE, check_episode_end
from ..harness import render_card
from ..hosts.common import capture_steps
from ..prompt import TaskCard, _public_members, api_reference
from .hud_canvas import SIZE, HudCanvas, i420
from .sim_pipe import SimPipe, send_feedback, send_instruction
from .step_video import StepVideo, record_video

# These are carried by the video track or are local to the host, never text tools.
_MEDIA = {"image", "show", "artifact", "world_map"}


def _members(cls):
    return {key: member for key, member in _public_members(cls).items() if key not in _MEDIA}


def _literal(value):
    """Decode only scalar and sequence literals, including signed numbers."""
    if isinstance(value, ast.Constant):
        value = value.value
    elif isinstance(value, (ast.List, ast.Tuple)):
        value = value.elts
    elif (
        isinstance(value, ast.UnaryOp)
        and isinstance(value.op, (ast.UAdd, ast.USub))
        and isinstance(value.operand, ast.Constant)
        and type(value.operand.value) in (int, float)
    ):
        value = -value.operand.value if isinstance(value.op, ast.USub) else value.operand.value
    if type(value) in (str, int, bool) or value is None:
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, (list, tuple)):
        return [_literal(item) for item in value]
    raise ValueError("use finite numeric, bool, string or sequence literals")


def parse_calls(text, tools, max_calls=1):
    """Bind the complete literal chain before executing even its first call."""
    if not isinstance(text, str) or len(text) > 4096 or not 1 <= max_calls <= 4:
        raise ValueError("expected a literal PyRUA command of at most 4096 characters")
    text = text.strip()
    if text.startswith("`") and text.endswith("`"):
        text = text[1:-1].strip()
    body = ast.parse(text).body
    if not 1 <= len(body) <= max_calls:
        raise ValueError(f"expected between 1 and {max_calls} primitive calls")
    # AST columns are UTF-8 byte offsets. Check separators outside quoted arguments;
    # Python's statement grammar alone would also accept a newline or trailing ';'.
    lines = text.encode().split(b"\n")
    calls = []
    for index, stmt in enumerate(body):
        if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
            raise ValueError("expected a primitive call")
        tail = lines[stmt.end_lineno - 1][stmt.end_col_offset :].lstrip()
        if tail.startswith(b";") != (index + 1 < len(body)):
            raise ValueError("separate primitive calls with ';'")
        call = stmt.value
        func = call.func
        if isinstance(func, ast.Name):
            name = func.id
        elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "robo":
            name = func.attr
        else:
            raise ValueError("expected a direct PyRUA method")
        kwargs = {kw.arg: kw.value for kw in call.keywords}
        if None in kwargs or len(kwargs) != len(call.keywords):
            raise ValueError("expected distinct named arguments")
        if name not in tools:
            raise ValueError(f"unknown primitive: {name}")
        bound = inspect.signature(tools[name]).bind(*call.args, **kwargs)
        calls.append((name, {key: _literal(arg) for key, arg in bound.arguments.items()}))
    return calls


def parse_call(text, tools):
    """Decode exactly one primitive invocation."""
    return parse_calls(text, tools, max_calls=1)[0]


def _finish(status, summary):
    if status not in ("success", "failure", "stuck") or not isinstance(summary, str):
        raise ValueError("finish requires a success/failure/stuck status and text summary")
    return {"status": status, "summary": summary}


_NOOP_TYPES = {
    "computer.wait",
    "computer.sleep",
    "computer.release",
    "computer.scroll",
    "computer.drag",
    "computer.hold",
    "computer.hotkey",
    "computer.confirm",
    "computer.confirm.cancel",
}
_NOOP_KEYS = {
    "return",
    "enter",
    "tab",
    "escape",
    "esc",
    "space",
    " ",
    "shift",
    "control",
    "ctrl",
    "alt",
    "meta",
    "super",
    "backspace",
    "delete",
    "up",
    "down",
    "left",
    "right",
}


def _axis(command, key, current, extent):
    value = command.get(key)
    if value is None:
        return current
    if isinstance(value, dict):
        if value.keys() == {"relative"}:
            value = current + value["relative"]
        elif value.keys() == {"absolute"}:
            value = value["absolute"]
        else:
            raise ValueError(f"invalid cursor axis {key}")
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"non-finite cursor axis {key}")
    return min(max(round(value), 0), extent - 1)


def _plain(value):
    if is_dataclass(value):
        return {f.name: _plain(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _xyz(point):
    if (
        isinstance(point, list)
        and len(point) == 3
        and all(type(c) in (int, float) and math.isfinite(c) for c in point)
    ):
        return point
    return None


def _result(name, result):
    """Keep transport success separate from the measured motion and benchmark verdict."""
    if not isinstance(result, dict):
        return "SUCCESS", None
    if result.get("error"):
        return "ERROR", None
    if result.get("truncated"):
        return "TRUNCATED", None
    if result.get("blocked"):
        return "BLOCKED", None
    if name == "set_gripper" and result.get("commanded") == "closed" and result.get("holding") is False:
        return "EMPTY", None
    if result.get("ik_error") or any(result.get(k) is False for k in ("ok", "found", "reached")):
        return "MISSED", None
    if name in ("back_project", "locate"):
        point = _xyz(result.get("xyz" if name == "back_project" else "center_xyz"))
        if not point or (result.get("depth_m", 1) or 0) <= 0:
            return "MISSED", None
        return "SUCCESS", point
    return "SUCCESS", None


def _round4(value):
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, list):
        return [_round4(v) for v in value]
    if isinstance(value, dict):
        return {k: _round4(v) for k, v in value.items()}
    return value


def _compact_state(state):
    # The task is already in the card. Keep every robot-specific progress field.
    return {k: _round4(v) for k, v in state.items() if k != "task"}


def _fit_session_context(prompt: str, max_bytes: int = 29_500) -> str:
    """Keep the controls and task at the end; send any excess reference via text events."""
    raw = prompt.encode()
    if len(raw) <= max_bytes:
        return prompt
    start = len(raw) - max_bytes
    newline = raw.find(b"\n", start)
    if newline != -1 and newline + 1 < len(raw):
        start = newline + 1
    return raw[start:].decode("utf-8", "ignore")


def _shortcuts(cls):
    left = "Q/A left open/close; " if "left" in cls.ARMS else ""
    home = "both" if len(cls.ARMS) == 2 else "right"
    return f"{left}E/D right open/close; H home('{home}'); S state"


def build_instruction(
    cls: type[RobotBase],
    card: TaskCard | None,
    *,
    task: str = "",
    max_turns: int | None = None,
    episode_end: str = "finish",
) -> str:
    """Render Coder's live reference and judging rules, with the SimPipe input contract."""
    check_episode_end(episode_end)
    sections = [api_reference(cls)]
    if card is not None:
        # Initial views arrive on video, not as attachments to a Python conversation.
        sections.append(render_card(replace(card, images={}), max_calls=None, episode_end=episode_end))
        task = card.task_language
    layout = "; ".join(f"{cam}={rect}" for cam, rect in HudCanvas(cls.CAMERAS).slots.items())
    budget = f"Budget: {max_turns} computer commands. " if max_turns else ""
    ending = (
        "The evaluator ends a solved episode."
        if episode_end == "evaluator"
        else "No success signal is exposed. You must finish; if a budget runs out, finish on the next reply."
    )
    sections.append(
        f"# Skydive controls: {cls.NAME}\n"
        f"Only these arms and cameras exist on this station: ARMS={cls.ARMS!r}; "
        f"1280x720 RGB (left,top,width,height): {layout}.\n"
        "computer.click(x,y): measure surface XYZ in metres at the displayed pixel. "
        f"computer.press: {_shortcuts(cls)}.\n"
        "computer.text: send exactly one primitive per command (max_calls=1), without Enter. Use literals only "
        "(-1 open, +1 close, 0 keep only for move_to). Example: robo.state(). "
        "The read-only task property is called as task(). No Python code or media calls; "
        f"only these primitives: {', '.join(_members(cls))}. Images arrive via video.\n"
        "Read input.text.append JSON (pyrua.result, command_id, results, xyz_m if measured, state). "
        "Wait for feedback before the next action. Replan after ERROR, BLOCKED, MISSED, EMPTY or TRUNCATED. "
        "SUCCESS means the call worked, not that the task is solved. Ink only annotates.\n"
        f"{budget}{ending} End with a standalone computer.text: "
        "finish(status='success', summary='what you achieved'); status: success, failure or stuck.\n"
        f"Task: {task}"
    )
    return "\n\n".join(sections)


class SkydiveRuntime:
    """Bind only the current Coder surface; robot guards, state and ledger remain authoritative."""

    def __init__(self, robo: RobotBase, *, should_stop=None):
        self.robo = robo
        self.name = robo.NAME
        self.state = _plain(robo.state())
        self.task_text = self.state["task"]
        self.turns = 0
        self.status, self.last = "READY", "observe"
        self.finish = None
        self.should_stop = should_stop
        self._ended = False
        self.tools = {
            name: member.fget.__get__(robo) if isinstance(member, property) else getattr(robo, name)
            for name, member in _members(type(robo)).items()
        }
        self.shortcuts = _shortcuts(type(robo))
        self.hud = HudCanvas(robo.CAMERAS)
        self.cursor = (SIZE[0] // 2, SIZE[1] // 2)
        self.tool_names = ", ".join(self.tools)
        self.calls = Counter()

    @property
    def stopped(self):
        return (
            self.finish is not None
            or self._ended
            or any(self.state.get(k) for k in ("success", "done", "eval_success", "truncated", "terminated"))
            or bool(self.should_stop and self.should_stop())
        )

    def instruction(self, task=None, *, card=None, max_turns=None, episode_end="finish"):
        self.task_text = card.task_language if card is not None else task or self.task_text
        return build_instruction(
            type(self.robo), card, task=self.task_text, max_turns=max_turns, episode_end=episode_end
        )

    def frame(self):
        step = self.state["step"]
        images = {cam: self.robo.image(cam, step=step) for cam in self.hud.cameras}
        return self.hud.render(images)

    def _move_cursor(self, command):
        x = _axis(command, "x", self.cursor[0], SIZE[0])
        y = _axis(command, "y", self.cursor[1], SIZE[1])
        self.cursor = (x, y)
        return x, y

    def _project(self, command):
        x, y = self._move_cursor(command)
        camera, row, col = self.hud.camera_pixel(x, y)
        return "back_project", dict(row=row, col=col, camera=camera)

    def _decode(self, command):
        kind = command["type"]
        if kind in ("computer.move", "computer.hover"):
            return None, {"gesture": kind, "cursor": list(self._move_cursor(command))}
        if kind == "computer.click":
            return self._project(command)
        if kind == "computer.press":
            key = command.get("key") or command.get("character")
            if not isinstance(key, str):
                raise ValueError("expected a key")
            key = key.lower()
            if key == "s":
                return "state", {}
            if key in ("h", "home"):
                return "home", {"arm": "both" if len(self.robo.ARMS) == 2 else "right"}
            if key in ("q", "a", "e", "d"):
                arm = "left" if key in ("q", "a") else "right"
                if arm not in self.robo.ARMS:
                    raise ValueError(f"no {arm} gripper")
                command = self.robo.OPEN if key in ("q", "e") else self.robo.CLOSE
                return "set_gripper", dict(arm=arm, gripper=command)
            if key in _NOOP_KEYS:
                return None, {"gesture": f"press:{key}"}
        if kind == "computer.ink":
            return None, {"gesture": kind, "note": "Annotation only; continue robot actions."}
        if kind in _NOOP_TYPES:
            return None, {"gesture": kind}
        raise ValueError(f"unsupported action {kind!r}; use click, press or text")

    def _execute(self, name, args):
        self.last = name
        self.calls[name] += 1
        if name == "finish":
            self.finish = _finish(**args)
            return self.finish
        if name == "state" and args.get("step", -1) == -1:
            self.state = _plain(self.robo.state())
            return self.state
        try:
            return _plain(self.tools[name](**args))
        finally:
            # A failed motion can still advance the scene. Restore the current observation
            # after historical state or calibration reads, which also populate RobotBase's cache.
            if name not in ("task", "locate", "segment", "back_project"):
                self.state = _plain(self.robo.state())

    def dispatch(self, msg, pipe, *, finish_only=False):
        """Acknowledge each ready ID once. Rust owns delivery deduplication."""
        cid = msg["command_id"]
        response = dict(type="pyrua.result", command_id=cid, results=[])
        self.last, self.status = "input", "ERROR"
        try:
            command = msg["command"]
            text = command.get("text") if command["type"] == "computer.text" else None
            if isinstance(text, str) and text.lstrip().startswith("finish"):
                name, args = parse_call(text, {"finish": _finish})
            elif finish_only or self.stopped:
                raise ValueError("the episode is over; only finish is allowed")
            elif command["type"] == "computer.text":
                name, args = parse_call(text, self.tools)
            else:
                name, args = self._decode(command)
            if name is None:
                self.last, self.status = args["gesture"], "SUCCESS"
                response.update(ok=True, **args)
            else:
                value = self._execute(name, args)
                response["results"].append({"method": name, "value": value})
                self.status, xyz = _result(name, value)
                if xyz is not None:
                    response["xyz_m"] = xyz
                if self.status == "TRUNCATED" or (
                    isinstance(value, dict) and (value.get("success") or value.get("done"))
                ):
                    self._ended = True
        except EpisodeFinished as exc:
            self._ended = True
            self.status = "TRUNCATED"
            response["episode_finished"] = exc.reason
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            SyntaxError,
            OSError,
            RuntimeError,
            ArithmeticError,
        ) as exc:
            self.status = "ERROR"
            response.update(
                error=f"{type(exc).__name__}: {exc}",
                task=self.task_text,
                available_primitives=self.tool_names,
            )
        finally:
            applied = self.status == "SUCCESS"
            pipe.event({"type": "sim.result", "command_id": cid, "succeeded": applied})
        self.turns += 1
        response.update(status=self.status, succeeded=applied)
        wire = _round4(response)
        wire["state"] = _compact_state(self.state)
        send_feedback(pipe, wire)
        # Keep full precision and the original command in the host log only.
        response.update(
            frame=msg.get("frame", 0),
            robot=self.name,
            command=_plain(msg.get("command")),
            state={k: v for k, v in self.state.items() if k != "task"},
        )
        return response


def _listen(pipe, queue):
    # Drain per-frame notices even while a synchronous primitive owns the simulator.
    try:
        while True:
            packet = pipe.read()
            if packet["kind"] == "action":
                queue.put(packet)
    except EOFError:
        queue.put(None)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        queue.put(exc)


def _transmit(pipe, video, stop, queue):
    # Only read immutable published pixels here, never the simulator or robot.
    tick = time.monotonic()
    while not stop.wait(max(0.0, tick + 1 / 15 - time.monotonic())):
        tick = time.monotonic()
        try:
            pipe.frame(video.latest, b"I420")
        except (OSError, ValueError) as exc:
            queue.put(exc)
            return


def _observe(pipe):
    pipe.event(
        {
            "type": "computer.commands",
            "batch_seq": 1,
            "updates": [
                {
                    "op": "ready",
                    "command_id": "observe",
                    "command": {"type": "computer.press", "key": "s"},
                }
            ],
        }
    )


def _interact(runtime, pipe, video, output, prompt, context, deadline, max_turns, episode_end):
    turns, events = [], []
    stop, queue = Event(), SimpleQueue()
    reader = Thread(target=_listen, args=(pipe, queue), daemon=True)
    sender = Thread(target=_transmit, args=(pipe, video, stop, queue), daemon=True)
    status, reason = "completed", None
    with (
        record_video(output / "skydive.mp4", 15) as movie,
        (output / "skydive_events.jsonl").open("w", encoding="utf-8") as log,
        capture_steps(video.write),
    ):

        def record():
            events.append(
                {
                    "t": time.monotonic() - video.start,
                    "step": runtime.state["step"],
                    "turn": runtime.turns,
                }
            )
            movie.write(video.latest)

        video.publish(i420(runtime.frame()))
        record()
        pipe.frame(video.latest, b"I420")
        reader.start()
        sender.start()
        try:
            if len(context) < len(prompt):
                send_instruction(pipe, prompt[: -len(context)])
            send_instruction(
                pipe,
                f"Task: {runtime.task_text}\nAvailable primitives: {runtime.tool_names}\n"
                f"State: {json.dumps(_compact_state(runtime.state), ensure_ascii=False)}\n"
                "Act with computer.click, computer.press or computer.text. Do not wait for user input.",
            )
            if pipe.loopback:
                _observe(pipe)
            activity = time.monotonic()
            finish_only = False
            while runtime.finish is None:
                now = time.monotonic()
                if now >= deadline:
                    status, reason = "timeout", "wall-clock budget exhausted"
                    break
                exhausted = max_turns is not None and runtime.turns >= max_turns
                if not finish_only and (exhausted or runtime.stopped):
                    if exhausted and not runtime.stopped:
                        status, reason = "call_budget", "decision budget exhausted"
                    if episode_end != "finish" or pipe.loopback:
                        break
                    # Coder grants a final finish-only reply, never another motion.
                    finish_only = True
                    notice = "call budget exhausted: the episode is over, call finish"
                    send_instruction(pipe, notice if exhausted else EPISODE_OVER_NOTICE)
                try:
                    msg = queue.get(timeout=min(deadline - now, 0.25))
                except Empty:
                    idle_limit = 2.5 if runtime.last == "computer.ink" else 5.0
                    if not pipe.loopback and not finish_only and now - activity >= idle_limit:
                        send_instruction(
                            pipe,
                            f"Continue {runtime.task_text} at step {runtime.state['step']}; "
                            "use the camera views and act now, or call finish.",
                        )
                        activity = now
                    continue
                if msg is None:
                    break
                if isinstance(msg, Exception):
                    raise msg
                before = time.monotonic()
                reply = runtime.dispatch(msg, pipe, finish_only=finish_only)
                activity = time.monotonic()
                reply.update(start_t=before - video.start, t=activity - video.start)
                turns.append(
                    dict(
                        index=len(turns),
                        tool=runtime.last,
                        ok=reply["succeeded"],
                        elapsed_s=activity - before,
                    )
                )
                print(json.dumps(reply, allow_nan=False, ensure_ascii=False), file=log, flush=True)
                if runtime.state["step"] != events[-1]["step"]:
                    video.publish(i420(runtime.frame()))
                record()
                if pipe.loopback or finish_only:
                    break
        finally:
            stop.set()
            sender.join(timeout=3)
            (output / "tool_turns.json").write_text(json.dumps(turns, indent=2), encoding="utf-8")
    if pipe.loopback and (not turns or not turns[-1]["ok"]):
        raise RuntimeError("failed sim-pipe loopback observation")
    return status, reason, events


def run_skydive_agent(
    robo: RobotBase,
    *,
    out_dir: str | Path,
    binary: str | Path = "freefall",
    budget_s: float = 1200,
    max_turns: int | None = None,
    loopback: bool = False,
    should_stop=None,
    card: TaskCard | None = None,
    episode_end: str = "finish",
) -> dict:
    """Drive an existing robot synchronously. The host owns boot, ledger, verdict and shutdown."""
    if not math.isfinite(budget_s) or budget_s <= 0 or (max_turns is not None and max_turns <= 0):
        raise ValueError("positive time and turn budgets required")
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    runtime = SkydiveRuntime(robo, should_stop=should_stop)
    prompt = runtime.instruction(card=card, max_turns=max_turns, episode_end=episode_end)
    context = _fit_session_context(prompt)
    cfg_path = output / "skydive_session_config.json"
    cfg_path.write_text(json.dumps({"context": context}, ensure_ascii=False), encoding="utf-8")
    deadline = time.monotonic() + budget_s
    timer = Timer(budget_s, robo._stop_episode, args=("timeout",))
    timer.daemon = True
    timer.start()
    try:
        with (
            SimPipe(
                binary,
                loopback=loopback,
                timeout=budget_s,
                stderr_log=output / "freefall_stderr.log",
                session_config=cfg_path,
            ) as pipe,
            StepVideo(output, runtime.hud) as video,
        ):
            started_at = time.time()
            status, reason, events = _interact(
                runtime, pipe, video, output, prompt, context, deadline, max_turns, episode_end
            )
    finally:
        timer.cancel()
    timeline = dict(
        started_at=started_at,
        frame_times=[e["t"] for e in events],
        step_times=video.times,
        events=events,
        elapsed_s=time.monotonic() - video.start,
        task=card.task if card else None,
        seed=card.seed if card else None,
        loopback=loopback,
    )
    (output / "timeline.json").write_text(json.dumps(timeline, allow_nan=False), encoding="utf-8")
    return dict(
        runtime="skydive",
        status=status,
        reason=reason,
        prompt=prompt,
        finish=runtime.finish,
        returncode=None if status == "timeout" else 0,
        errors=[],
        tool_calls=dict(runtime.calls),
        tool_turns=runtime.turns,
    )
