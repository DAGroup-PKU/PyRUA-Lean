# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Compare local Skydive and Coder videos on one clock with a 1080p action HUD."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from bisect import bisect_left, bisect_right
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .hud_canvas import SIZE

WIDTH, HEIGHT = 1920, 1080
MARGIN, PANEL, VIDEO_H, VIDEO_Y = 48, 900, 600, 216
TRACK_Y = VIDEO_Y + VIDEO_H
HOLD_S = 2
BG, CARD, EDGE = "#0b111b", "#152131", "#26364b"
WHITE, MUTED, AQUA, GOLD = "#f1f6ff", "#a8b9cf", "#57e3cb", "#ffc681"
SIDES = ((MARGIN, "PyRUA-Skydive", AQUA), (WIDTH - MARGIN - PANEL, "PyRUA-Coder", GOLD))
STATUS = {"PASS": True, "FAIL": False, "UNKNOWN": None}
FFMPEG = ("ffmpeg", "-nostdin", "-v", "error", "-xerror", "-filter_threads", "1")
LOCAL_MP4 = ("-protocol_whitelist", "file", "-f", "mov")


def _seconds(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid time in seconds: {value!r}")
    return value


def _ordered(times, elapsed):
    previous = 0
    for t in times:
        if not previous <= _seconds(t) <= elapsed:
            raise ValueError("timestamps must be ordered and within the episode")
        previous = t


@dataclass(frozen=True)
class Timeline:
    # Missing elapsed means *no measured wall time*, even when MP4 duration is known.
    elapsed: float | None
    passed: bool | None
    frame_times: list[float] | None
    events: list[dict]
    seed: int | None
    task: str | None
    started_at: float | None = None
    step_times: list[float] | None = None

    @classmethod
    def load(cls, path=None, seconds=None, status=None):
        data = json.loads(Path(path).read_text(encoding="utf-8")) if path is not None else {}
        if not isinstance(data, dict):
            raise ValueError(f"{path}: expected a timeline object")
        elapsed = data.get("elapsed_s", seconds)
        if elapsed is not None and not _seconds(elapsed):
            raise ValueError("elapsed_s must be positive")
        if seconds is not None and (
            not _seconds(seconds)
            or elapsed is None
            or not math.isclose(elapsed, seconds, rel_tol=0, abs_tol=0.001)
        ):
            raise ValueError(f"{path}: elapsed_s must match the supplied time within 1 ms")
        passed = data.get("passed")
        if passed is not None and type(passed) is not bool:
            raise ValueError("passed must be boolean")
        if status is not None:
            if status not in STATUS or (passed is not None and STATUS[status] is not passed):
                raise ValueError(f"{path}: invalid or contradictory status {status}")
            passed = STATUS[status]
        frames, events = data.get("frame_times"), data.get("events", [])
        if "frame_times" in data and (not isinstance(frames, list) or not frames):
            raise ValueError("expected a nonempty frame_times array")
        steps = data.get("step_times")
        if "step_times" in data and not isinstance(steps, list):
            raise ValueError("expected a step_times array")
        if not isinstance(events, list) or not all(isinstance(e, dict) for e in events):
            raise ValueError("expected an events array of objects")
        if (frames or steps or events) and elapsed is None:
            raise ValueError("wall timestamps require elapsed_s or explicit seconds")
        _ordered(steps or (), elapsed)
        _ordered(frames or (), elapsed)
        _ordered((e.get("t") for e in events), elapsed)
        for event in events:
            for key in ("step", "turn"):
                if key in event and (type(event[key]) is not int or event[key] < 0):
                    raise ValueError(f"invalid {key} counter")
        seed, task = data.get("seed"), data.get("task")
        if seed is not None and type(seed) is not int:
            raise ValueError("seed must be an integer")
        if type(task) is int:
            task = str(task)
        elif task is not None and not isinstance(task, str):
            raise ValueError("task must be an integer or string")
        started_at = data.get("started_at")
        if started_at is not None:
            _seconds(started_at)
        return cls(elapsed, passed, frames, events, seed, task, started_at, steps)


def _scene(seed, left, right):
    seeds = {s for s in (seed, left.seed, right.seed) if s is not None}
    seed = next(iter(seeds), None)
    tasks = {t for t in (left.task, right.task) if t is not None}
    if len(seeds) > 1 or len(tasks) > 1:
        raise ValueError("timelines must belong to the same task and seed")
    task = next(iter(tasks), None)
    return {"task": task, "seed": seed} if task or seed is not None else None


def _ratio(left, right):
    if left.passed and right.passed and left.elapsed is not None and right.elapsed is not None:
        return right.elapsed / left.elapsed
    return None


def _probe(path, *, packets=False):
    fields = "stream=nb_frames,duration,width,height"
    if packets:
        fields += ":packet=pts_time,duration_time,flags"
    info = json.loads(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                *LOCAL_MP4,
                "-select_streams",
                "v:0",
                "-show_entries",
                fields,
                "-of",
                "json",
                str(path),
            ]
        )
    )
    if not info.get("streams"):
        raise ValueError(f"no video stream: {path}")
    return info


def _linear_times(info, seconds):
    # Preserve VFR gaps. MP4 packets with B-frames arrive in decode, not display, order.
    samples = sorted(
        (float(p.get("pts_time", "nan")), float(p.get("duration_time", 0)))
        for p in info.get("packets", [])
        if "D" not in p.get("flags", "")
    )
    if not samples or not all(math.isfinite(t) for t, _ in samples):
        raise ValueError("missing presentation times; supply a frame timeline")
    first = samples[0][0]
    last, tail = samples[-1]
    span = last - first + tail if tail > 0 else float(info["streams"][0].get("duration", 0))
    if not math.isfinite(span) or span <= last - first:
        raise ValueError("missing video duration; supply a frame timeline")
    elapsed = span if seconds is None else seconds
    return elapsed, [(pts - first) * elapsed / span for pts, _ in samples]


@contextmanager
def _stage(path, suffix):
    if path is None:
        yield None
        return
    path = Path(path).absolute()
    if path.suffix.lower() != suffix:
        raise ValueError(f"expected a {suffix} destination: {path}")
    if path.is_symlink() or path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".compare-", dir=path.parent) as folder:
        staged = Path(folder) / path.name
        yield staged
        # Publish without replacing even an alias created while ffmpeg was running.
        path.hardlink_to(staged)


@cache
def _face():
    # Prefer the original Chinese title card. A minimal Linux host may have only Latin fonts.
    for name, index, cjk in (
        ("NotoSansCJK-Bold.ttc", 2, True),
        ("NotoSansCJK-Regular.ttc", 2, True),
        ("NotoSansSC-Bold.otf", 0, True),
        ("wqy-zenhei.ttc", 0, True),
        ("msyhbd.ttc", 0, True),
        ("PingFang.ttc", 0, True),
        ("DejaVuSans-Bold.ttf", 0, False),
        ("LiberationSans-Bold.ttf", 0, False),
        ("Arial.ttf", 0, False),
    ):
        try:
            ImageFont.truetype(name, 16, index=index)
        except OSError:
            continue
        return name, index, cjk
    return None, 0, False


@cache
def _font(size):
    name, index, _ = _face()
    if name:
        return ImageFont.truetype(name, size, index=index)
    return ImageFont.load_default(size=size)


def _ui(chinese, english):
    return chinese if _face()[2] else english


def _text(draw, x, y, text, size, color=WHITE, anchor="lm"):
    draw.text((x, y), text, font=_font(size), fill=color, anchor=anchor)


def _background(scene, speed, timelines):
    page = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(page)
    title = _ui("同步对比", "Synchronized replay")
    if scene:
        _text(draw, MARGIN, 33, f"PyRUA   /   {title}", 21, AQUA)
        task = scene["task"] or _ui("机器人任务", "Robot task")
        _text(draw, MARGIN, 78, _ellipsize(draw, task, _font(42), 1100), 42)
        if scene["seed"] is not None:
            _text(draw, 1460, 66, f"SEED   {scene['seed']}", 27, MUTED, "rm")
    else:
        _text(draw, MARGIN, 60, f"PyRUA   /   {title}", 42)
    _text(draw, WIDTH - MARGIN, 66, f"{_ui('同步回放', 'Speed')}   {speed:g}×", 27, AQUA, "rm")
    for (x, title, color), timeline in zip(SIDES, timelines, strict=True):
        draw.rounded_rectangle((x, 124, x + PANEL - 1, 923), 18, CARD, EDGE, 2)
        draw.rounded_rectangle((x + 26, 151, x + 32, 189), 3, color)
        _text(draw, x + 50, 168, title, 35)
        clock = _ui("用时", "Time") if timeline.elapsed else _ui("片长", "Clip")
        _text(draw, x + 540, 171, clock, 21, MUTED)
        _text(draw, x + PANEL // 2, VIDEO_Y + VIDEO_H // 2, _ui("等待画面", "Waiting"), 28, MUTED, "mm")
        draw.rectangle((x, TRACK_Y, x + PANEL - 1, TRACK_Y + 5), EDGE)
    return np.array(page)


@lru_cache(maxsize=2)
def _clock(ms):
    seconds, millis = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    tile = Image.new("RGB", (282, 74), CARD)
    _text(ImageDraw.Draw(tile), 267, 35, f"{minutes:02d}:{seconds:02d}.{millis:03d}", 40, WHITE, "rm")
    return np.asarray(tile)


def _details(timeline, seconds, finished, counters, native):
    tile = Image.new("RGB", (PANEL - 8, 84), CARD)
    draw = ImageDraw.Draw(tile)
    if not finished:
        state, color = _ui("回放中", "Playing"), MUTED
    elif timeline.passed is None:
        state, color = _ui("未判定", "Unknown"), MUTED
    elif timeline.passed:
        state, color = _ui("PASS  已通过", "PASS"), AQUA
    else:
        state, color = _ui("FAIL  未通过", "FAIL"), "#ff8c89"
    draw.ellipse((23, 35, 36, 48), fill=color)
    _text(draw, 50, 40, state, 26, color)
    total = _ui("总耗时", "Total") if timeline.elapsed else _ui("视频时长", "Duration")
    _text(draw, 260, 41, f"{total}  {seconds:.3f} s", 23)
    timing = (
        _ui("逐帧时间戳", "Frame times")
        if timeline.frame_times
        else _ui("画面时间 · 线性估算", "Est. from PTS")
    )
    if native:
        timing = (
            _ui("原生帧时间戳", "Native frame times")
            if timeline.step_times
            else _ui("按调用耗时估算", "Est. from calls")
        )
    _text(draw, PANEL - 32, 60 if counters else 41, timing, 20, MUTED, "rm")
    if counters:
        fields = [
            f"{name} {counters[k]}"
            for k, name in (("step", _ui("步骤", "Step")), ("turn", _ui("回合", "Turn")))
            if k in counters
        ]
        _text(draw, PANEL - 32, 23, "   /   ".join(fields), 21, WHITE, "rm")
    return np.asarray(tile)


def _summary(left, right, *, final):
    tile = Image.new("RGB", (WIDTH - 2 * MARGIN, 88), BG)
    draw = ImageDraw.Draw(tile)
    draw.rounded_rectangle((0, 0, tile.width - 1, 87), 16, "#111c2b", EDGE, 2)
    if not final:
        title = _ui("计时规则", "Timing")
        if left.elapsed and right.elapsed:
            note = _ui(
                "按实测耗时同步播放，先结束的一侧停留在末帧。",
                "Measured times. The earlier finish holds.",
            )
        else:
            note = _ui(
                "未提供耗时的一侧按视频时长估算。",
                "Without measured time, clip duration is an estimate.",
            )
    elif not (left.passed and right.passed):
        title = _ui("回放结束", "End")
        note = _ui("缺少双侧 PASS，不计算耗时比。", "No time ratio without two PASS verdicts.")
    elif (ratio := _ratio(left, right)) is None:
        title = _ui("双方通过", "PASS")
        note = _ui("缺少实测耗时，不计算耗时比。", "No time ratio without measured times.")
    else:
        title = _ui("双方通过", "PASS")
        delta = right.elapsed - left.elapsed
        if abs(delta) < 0.0005:
            note = _ui("双方耗时相同（毫秒精度）", "Equal times to the millisecond")
        else:
            diff = _ui("少用", "faster by") if delta > 0 else _ui("多用", "slower by")
            note = f"PyRUA-Skydive  {diff} {abs(delta):.3f} s"
        _text(draw, tile.width - 34, 42, f"Coder / Skydive    {ratio:.3f}×", 30, AQUA, "rm")
    _text(draw, 32, 42, title, 27)
    draw.line((174, 24, 174, 64), EDGE, 2)
    _text(draw, 206, 42, note, 26, MUTED)
    return np.asarray(tile)


_INK_COLORS = {
    "cyan": (87, 227, 203),
    "aqua": (87, 227, 203),
    "white": (241, 246, 255),
    "yellow": (255, 214, 102),
    "gold": (255, 198, 129),
    "red": (255, 107, 107),
    "green": (110, 231, 183),
    "lime": (134, 239, 172),
    "orange": (255, 169, 77),
    "magenta": (244, 114, 182),
    "pink": (244, 114, 182),
    "blue": (96, 165, 250),
}
_ACTION_COLORS = {
    "click": (87, 227, 235),
    "key": (255, 195, 99),
    "text": (113, 235, 181),
    "ink": (198, 156, 255),
    "cmd": (166, 194, 236),
    "call": (123, 186, 255),
}
# Commands are signed; a measured gripper value is an opening, never a command.
_GRIP = {-1: "-1 OPEN", 0: "0 KEEP", 1: "+1 CLOSE"}
_KEYS = {"Q": ("left", -1), "A": ("left", 1), "E": ("right", -1), "D": ("right", 1)}
_TOOLS = {
    "move_pose": "move_to",
    "grip": "set_gripper",
    "home": "home",
    "back_project": "back_project",
    "segment": "segment",
    "locate": "locate",
    "navigate_to": "navigate_to",
    "move_base": "move_base",
}


@dataclass
class _Action:
    start: float
    done: float
    kind: str
    status: str | None
    text: str = ""
    xyz: str = ""
    key: str = ""
    detail: str = ""
    state: str = ""
    # A mark (pointer, crosshair or ink) expires independently of the history row.
    end: float = 0.0
    points: tuple[tuple[float, float], ...] = ()
    color: tuple[int, int, int] = (87, 227, 203)
    size: float = 24.0
    tool: str = ""


def _rgb_color(name):
    if isinstance(name, str):
        s = name.strip().lower()
        if s in _INK_COLORS:
            return _INK_COLORS[s]
        if s.startswith("#") and len(s) == 7:
            try:
                return (int(s[1:3], 16), int(s[3:5], 16), int(s[5:7], 16))
            except ValueError:
                pass
    return (87, 227, 203)


def _finite(n):
    return type(n) in (int, float) and math.isfinite(n)


def _parse_axis(cmd, key, current, extent):
    value = cmd.get(key)
    if value is None:
        return current
    if isinstance(value, dict):
        if value.keys() == {"relative"} and _finite(value["relative"]):
            value = current + value["relative"]
        else:
            value = value.get("absolute") if value.keys() == {"absolute"} else None
    if not _finite(value):
        return None
    return max(0, min(extent - 1, round(value)))


def _parse_ink_points(raw):
    points = []
    for pair in raw or ():
        if isinstance(pair, str):
            pair = pair.split(",")
        if not isinstance(pair, (list, tuple)) or len(pair) < 2:
            continue
        try:
            x, y = float(pair[0]), float(pair[1])
        except (ValueError, TypeError):
            continue
        if points:
            if isinstance(pair[0], str) and pair[0].strip().startswith(("+", "-")):
                x += points[-1][0]
            if isinstance(pair[1], str) and pair[1].strip().startswith(("+", "-")):
                y += points[-1][1]
        if math.isfinite(x) and math.isfinite(y):
            points.append((x, y))
    return tuple(points)


def _xyz(point):
    if isinstance(point, list) and len(point) == 3 and all(map(_finite, point)):
        return f"({point[0]:.4f}, {point[1]:.4f}, {point[2]:.4f})"
    return ""


def _state_label(state):
    if not state:
        return ""
    fields = []
    if state.get("truncated"):
        fields.append("TRUNCATED")
    if "step" in state:
        fields.append(f"Step {state['step']}")
    positions = []
    for side in ("left", "right"):
        arm = state.get(side)
        if not arm:
            continue
        name = side[0].upper()
        if _finite(arm.get("gripper")):
            fields.append(f"{name} open {arm['gripper']:.1%}")
        if tcp := _xyz(arm.get("tcp_pos")):
            positions.append(f"{name} TCP {tcp}")
    if "task_progress" in state:
        fields.append(str(state["task_progress"]))
    # Reserve a row for a pair of full-precision TCPs. Neither measured opening
    # should disappear when the other arm's coordinates include minus signs.
    separator = "   |   "
    if len(positions) == 2 and fields:
        return separator.join(fields) + "\n" + separator.join(positions)
    return separator.join(fields + positions)


def _native_label(method, kwargs):
    # Use Coder's public names, including the sign of the commanded grip. State and
    # result openings are deliberately formatted separately from these arguments.
    fields = []
    for key, value in kwargs.items():
        if key == "gripper":
            value = _GRIP.get(value, value)
        elif key == "xyz":
            value = _xyz(value) or value
        elif isinstance(value, float):
            value = f"{value:g}"
        elif key == "text_prompt":
            value = repr(value)
        fields.append(f"{key}={value}")
    return f"{method}({', '.join(fields)})"


def _shortcut(key, state):
    if key in _KEYS:
        arm, sign = _KEYS[key]
        return _native_label("set_gripper", {"arm": arm, "gripper": sign})
    if key in ("H", "HOME"):
        if "left" in state:
            return _native_label("home", {"arm": "right" if state["left"] is None else "both"})
        return "home()"
    return "state()" if key == "S" else ""


def _result_label(method, value):
    if not isinstance(value, dict):
        return str(value) if value is not None else ""
    if method == "state":
        return _state_label(value)
    if method == "camera_meta":
        return f"shape={value.get('shape')}  depth={value.get('has_depth')}"
    parts = []
    if method == "back_project":
        if value.get("camera"):
            parts.append(value["camera"])
        if value.get("pixel"):
            parts.append(f"(row,col)={value['pixel']}")
        xyz = _xyz(value.get("xyz", value.get("world_xyz")))
        if xyz:
            parts.append(f"XYZ {xyz} m")
    if method in ("locate", "segment"):
        if _finite(value.get("score")):
            parts.append(f"score={value['score']:.2f}")
        if centroid := value.get("centroid", value.get("centroid_rc")):
            parts.append(f"(row,col)={centroid}")
        if center := _xyz(value.get("center_xyz")):
            parts.append(f"center={center} m")
    if method == "move_to" and _finite(value.get("dist_to_target_m")):
        parts.append(f"error={value['dist_to_target_m'] * 1000:.1f} mm")
    if method == "home" and _finite(value.get("max_joint_error_rad")):
        parts.append(f"error={value['max_joint_error_rad']:.3f} rad")
    if method in ("move_base", "navigate_to") and (base := _xyz(value.get("base_pos"))):
        parts.append(f"base={base} m")
    if method == "set_gripper":
        if value.get("commanded"):
            parts.append(value["commanded"])
        if _finite(value.get("opening")):
            parts.append(f"open {value['opening']:.1%}")
        if value.get("holding"):
            parts.append("holding")
        if _finite(value.get("width_m")):
            parts.append(f"width={value['width_m'] * 1000:.1f} mm")
    if "steps_used" in value:
        parts.append(f"{value['steps_used']} actions")
    if value.get("step") is not None and value.get("step_limit") is not None:
        parts.append(f"{value['step']}/{value['step_limit']}")
    return "  ".join(parts)


def _outcome(record):
    status = record.get("status")
    if status:
        return {"SUCCESS": "OK", "ERROR": "ERR"}.get(status, status)
    if record.get("error") or record.get("ok") is False:
        return "ERR"
    summary = record.get("summary", {})
    # Ledger ok means the host returned normally, not that the motion or task succeeded.
    if summary.get("truncated"):
        return "TRUNCATED"
    if summary.get("blocked"):
        return "BLOCKED"
    if (
        record.get("tool") == "grip"
        and record["kwargs"]["gripper"] == 1
        and summary.get("holding") is False
    ):
        return "EMPTY"
    if summary.get("ik_error") or summary.get("reached") is False or summary.get("found") is False:
        return "MISSED"
    if record.get("tool") == "locate" and not _xyz(summary.get("center_xyz")):
        return "MISSED"
    if "succeeded" in record:
        return "OK" if record["succeeded"] else "ERR"
    return "OK" if record.get("ok") else None


def _jsonl(path):
    if path is None:
        return
    with Path(path).open(encoding="utf-8") as lines:
        for line in lines:
            if line.strip():
                yield json.loads(line)


def _load_calls(path, timeline):
    calls = []
    for record in _jsonl(path):
        # Image and state reads also happen automatically between commands. Only an
        # event can distinguish an explicit state()/camera_meta() from those reads.
        if record["tool"] not in _TOOLS:
            continue
        if timeline.started_at is None or timeline.elapsed is None:
            raise ValueError(f"{path}: calls require started_at and elapsed_s")
        start = _seconds(record["started_at"]) - timeline.started_at
        done = start + _seconds(record["elapsed_s"])
        if done < 0 or start > timeline.elapsed:
            continue
        calls.append((max(0.0, start), min(timeline.elapsed, done), record))
    return calls


def _load_actions(path, timeline, calls=()):
    items = []
    cx, cy = SIZE[0] // 2, SIZE[1] // 2
    pointer = click = caption = None
    for idx, ev in enumerate(_jsonl(path)):
        cmd = ev.get("command")
        if not isinstance(cmd, dict) or not isinstance(cmd.get("type"), str):
            continue
        t = ev.get("t")
        if t is None and idx + 1 < len(timeline.events):
            t = timeline.events[idx + 1]["t"]
        start = _seconds(ev.get("start_t", t))
        if start > _seconds(t):
            raise ValueError(f"{path}: command ends before its start")
        kind = cmd["type"].removeprefix("computer.")
        state = ev.get("state") or {}
        action = _Action(start, t, kind, _outcome(ev), state=_state_label(state))
        results = ev.get("results") or []
        if results:
            last = results[-1]
            action.detail = _result_label(last["method"], last["value"])
        if ev.get("error"):
            action.detail = str(ev["error"])
        if kind in ("move", "hover", "click"):
            x = _parse_axis(cmd, "x", cx, SIZE[0])
            y = _parse_axis(cmd, "y", cy, SIZE[1])
            if x is None or y is None:
                action.kind, action.text = "cmd", f"{kind}: invalid coordinates"
                items.append(action)
                continue
            cx, cy = x, y
            action.points = ((cx, cy),)
            if pointer:
                pointer.end = min(pointer.end, start)
            if kind == "click":
                if click:
                    click.end = min(click.end, start)
                click = action
                action.end = t + 3.0
                action.text = f"({cx}, {cy})"
                xyz = _xyz(ev.get("xyz_m"))
                if not xyz and results and results[-1]["method"] == "back_project":
                    xyz = _xyz(results[-1]["value"].get("xyz"))
                if xyz:
                    action.xyz = f"XYZ {xyz} m"
                    if not action.detail:
                        action.detail = action.xyz
            else:
                pointer = action
                action.kind = "move"
                action.end = t + 0.8
        elif kind == "ink":
            action.end = t + 3.8
            action.points = _parse_ink_points(cmd.get("points"))
            action.tool = str(cmd.get("tool") or "")
            action.color = _rgb_color(cmd.get("color"))
            size = cmd.get("size")
            if _finite(size) and size > 0:
                action.size = min(size, SIZE[1])
            if isinstance(cmd.get("text"), str):
                action.text = cmd["text"].strip()
            if action.text:
                if caption:
                    caption.end = min(caption.end, start)
                caption = action
        elif kind == "press":
            action.kind = "key"
            action.key = str(cmd.get("key") or cmd.get("character") or "").upper()
            action.text = _shortcut(action.key, state)
        elif kind == "text":
            action.text = str(cmd.get("text", ""))
        else:
            action.kind = "cmd"
            action.text = kind.upper()
            args = {k: v for k, v in cmd.items() if k != "type"}
            if args:
                action.text += "  " + json.dumps(args, ensure_ascii=False)
        items.append(action)

    # A press/click already has its own precise row. For text chains show the native
    # calls as they start, not every requested call (the chain may have stopped early).
    shortcuts = (a for a in items if a.kind in ("key", "click"))
    shortcut = next(shortcuts, None)
    for start, done, record in calls:
        while shortcut and start > shortcut.done:
            shortcut = next(shortcuts, None)
        if shortcut and shortcut.start <= start:
            if shortcut.kind == "click" and record["tool"] == "back_project":
                continue
            if shortcut.kind == "key" and record["tool"] in ("home", "grip"):
                continue
        method = _TOOLS[record["tool"]]
        action = _Action(start, done, "call", _outcome(record))
        action.text = _native_label(method, record["kwargs"])
        action.detail = record.get("error") or _result_label(method, record["summary"])
        items.append(action)
    items.sort(key=lambda a: a.start)
    return tuple(items)


@cache
def _mono(size):
    for name, index in (
        ("NotoSansCJK-Regular.ttc", 7),
        ("NotoSansCJK-Bold.ttc", 7),
        ("DejaVuSansMono.ttf", 0),
        ("LiberationMono-Regular.ttf", 0),
        ("consola.ttf", 0),
        ("Menlo.ttc", 0),
    ):
        try:
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            continue
    return _font(size)


def _ellipsize(draw, text, font, width):
    text = " ".join(text.splitlines())
    if draw.textlength(text, font=font) <= width:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if draw.textlength(text[:mid] + "…", font=font) <= width:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo].rstrip() + "…"


def _badge(draw, right, y, status, alpha):
    ok = status == "OK"
    color = (108, 238, 184) if ok else (255, 138, 133)
    font = _mono(16)
    label = _ellipsize(draw, status, font, 112)
    left = right - math.ceil(draw.textlength(label, font=font)) - 34
    draw.rounded_rectangle(
        (left, y - 11, right, y + 11),
        6,
        fill=(14, 49, 44, 235) if ok else (63, 30, 39, 235),
        outline=(*color, alpha // 2),
    )
    # Draw the check and cross so CJK fonts without dingbat glyphs still work.
    x = left + 13
    if ok:
        draw.line((x - 5, y, x - 1, y + 4, x + 5, y - 4), (*color, alpha), 2)
    else:
        draw.line((x - 4, y - 4, x + 4, y + 4), (*color, alpha), 2)
        draw.line((x - 4, y + 4, x + 4, y - 4), (*color, alpha), 2)
    draw.text((x + 11, y), label, font=font, fill=(*color, alpha), anchor="lm")
    return left - 12


def _action_strip(draw, history, t):
    # Use the lower letterbox first, leaving the central work area unobstructed.
    top = VIDEO_H - 14 - 28 * len(history)
    draw.rounded_rectangle(
        (10, top, PANEL - 11, VIDEO_H - 6), 10, (6, 13, 24, 216), (83, 105, 136, 180)
    )
    for i, action in enumerate(history):
        newest = i == len(history) - 1
        y = top + 18 + 28 * i
        accent = _ACTION_COLORS[action.kind]
        alpha = 255 if newest else 178
        if newest:
            draw.rounded_rectangle((15, y - 13, PANEL - 16, y + 13), 7, (23, 42, 59, 238))
            draw.rounded_rectangle((16, y - 9, 19, y + 9), 2, accent)
        draw.text(
            (27, y),
            f"[{action.kind.upper()}]",
            font=_mono(17),
            fill=(*accent, alpha),
            anchor="lm",
        )
        right = PANEL - 24
        if t >= action.done and action.status:
            right = _badge(draw, right, y, action.status, alpha)
        x, text = 111, action.text
        if action.kind == "click":
            text += " px"
        elif action.kind == "key":
            font = _mono(16)
            key = _ellipsize(draw, action.key, font, 130)
            width = max(28, math.ceil(draw.textlength(key, font=font)) + 16)
            draw.rounded_rectangle(
                (x, y - 11, x + width, y + 11), 5, (53, 41, 27, 245), (*accent, alpha)
            )
            draw.text((x + width // 2, y), key, font=font, fill=(*accent, alpha), anchor="mm")
            x += width + 10
        elif action.kind == "ink" and not text:
            text = f"{action.tool or 'Ink'}   {len(action.points)} pts"
        if t >= action.done and action.detail:
            text = f"{text}   →   {action.detail}" if text else action.detail
        if text:
            face = _mono if action.kind == "text" and text.isascii() else _font
            size = 17 if len(text) < 75 else 15
            font = face(size)
            label = _ellipsize(draw, text, font, right - x)
            color = (244, 249, 255) if newest else (187, 204, 223)
            draw.text((x, y), label, font=font, fill=(*color, alpha), anchor="lm")
    return top


def _wrap_text(draw, text, font, max_w):
    lines = []
    for para in text.splitlines() or [text]:
        cur = ""
        for ch in para:
            cand = cur + ch
            if cur and draw.textlength(cand, font=font) > max_w:
                lines.append(cur.rstrip())
                cur = ch.lstrip()
            else:
                cur = cand
        if cur:
            lines.append(cur)
    return lines or [text]


def _overlay_layer(marks, history, box, t):
    pad_x, pad_y, draw_w, draw_h = box
    sx_scale = draw_w / SIZE[0]
    sy_scale = draw_h / SIZE[1]
    layer = Image.new("RGBA", (PANEL, VIDEO_H))
    draw = ImageDraw.Draw(layer)

    def map_pt(pt):
        return (pad_x + pt[0] * sx_scale, pad_y + pt[1] * sy_scale)

    bottom = pad_y + draw_h
    if history:
        bottom = min(bottom, _action_strip(draw, history, t) - 4)
    for ov in marks:
        r, g, b = ov.color
        if ov.kind == "move":
            px, py = map_pt(ov.points[0])
            draw.ellipse(
                (px - 5, py - 5, px + 5, py + 5),
                fill=(110, 233, 240, 236),
                outline=(11, 17, 27, 220),
                width=2,
            )
        elif ov.kind == "click":
            px, py = map_pt(ov.points[0])
            draw.ellipse((px - 14, py - 14, px + 14, py + 14), outline=(11, 17, 27, 230), width=5)
            draw.ellipse((px - 14, py - 14, px + 14, py + 14), outline=(r, g, b, 245), width=2)
            draw.line((px - 20, py, px + 20, py), fill=(r, g, b, 235), width=2)
            draw.line((px, py - 20, px, py + 20), fill=(r, g, b, 235), width=2)
            draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(255, 255, 255, 255))
            label = ov.xyz if t >= ov.done and ov.xyz else f"CLICK {ov.text}"
            font = _font(15)
            tw = int(math.ceil(draw.textlength(label, font=font)))
            bw, bh = tw + 18, 26
            bx = px + 18
            if bx + bw > pad_x + draw_w - 6:
                bx = max(pad_x + 6, px - 18 - bw)
            by = py - 13 if py - 13 >= pad_y + 6 else pad_y + 6
            by = min(by, bottom - bh - 6)
            draw.rounded_rectangle(
                (bx, by, bx + bw, by + bh),
                radius=6,
                fill=(11, 17, 27, 215),
                outline=(r, g, b, 220),
                width=1,
            )
            draw.text(
                (bx + 9, by + bh // 2),
                label,
                font=font,
                fill=(241, 246, 255, 255),
                anchor="lm",
            )
        elif ov.kind == "ink":
            mapped = [map_pt(p) for p in ov.points]
            if len(mapped) >= 2 and (
                not ov.text or any(tool in ov.tool for tool in ("pen", "arrow", "high"))
            ):
                w = max(3, int(round(ov.size * sx_scale)))
                draw.line(mapped, fill=(11, 17, 27, 170), width=w + 3, joint="curve")
                draw.line(mapped, fill=(r, g, b, 235), width=w, joint="curve")
            elif len(mapped) == 1 and not ov.text:
                px, py = mapped[0]
                rad = max(4, int(round(ov.size * sx_scale * 0.5)))
                draw.ellipse(
                    (px - rad, py - rad, px + rad, py + rad),
                    fill=(r, g, b, 220),
                    outline=(11, 17, 27, 200),
                    width=2,
                )
            if ov.text:
                fsize = max(16, min(24, int(round(ov.size * sx_scale * 1.1))))
                font = _font(fsize)
                tag_font = _font(13)
                max_tw = max(180, draw_w - 48)
                wrapped = _wrap_text(draw, ov.text, font, max_tw)
                line_h = fsize + 6
                tw = max(int(math.ceil(draw.textlength(ln, font=font))) for ln in wrapped)
                tw = max(tw, int(math.ceil(draw.textlength("Skydive Ink", font=tag_font))) + 8)
                bw = min(draw_w - 20, tw + 28)
                bh = 24 + len(wrapped) * line_h + 10
                ax, ay = mapped[0] if mapped else (pad_x + 14, pad_y + 14)
                bx = max(pad_x + 10, min(ax, pad_x + draw_w - bw - 10))
                by = max(pad_y + 10, min(ay, bottom - bh - 10))
                draw.rounded_rectangle(
                    (bx, by, bx + bw, by + bh),
                    radius=8,
                    fill=(11, 17, 27, 220),
                    outline=(r, g, b, 210),
                    width=2,
                )
                draw.rectangle((bx + 2, by + 6, bx + 6, by + bh - 6), fill=(r, g, b, 245))
                draw.text(
                    (bx + 16, by + 13),
                    "Skydive Ink",
                    font=tag_font,
                    fill=(r, g, b, 245),
                    anchor="lm",
                )
                for li, ln in enumerate(wrapped):
                    draw.text(
                        (bx + 16, by + 26 + li * line_h + fsize // 2),
                        ln,
                        font=font,
                        fill=(241, 246, 255, 255),
                        anchor="lm",
                    )
    return layer


class _ActionHUD:
    """Advance with the comparison clock, redrawing only at action boundaries."""

    def __init__(self, actions):
        self.actions = actions
        self.index = 0
        self.next_change = 0
        self.history = []
        self.marks = []
        self.states = iter(a for a in actions if a.state)
        self.pending = next(self.states, None)
        self.state_bar = None
        self.layer = self.box = None

    def advance(self, t, box):
        if t < self.next_change and box == self.box:
            return False
        self.box = box
        self.next_change = math.inf
        # A new command can begin well before the corresponding observation arrives.
        # Keep the last measured arm positions and openings throughout that interval.
        state = None
        while self.pending and self.pending.done <= t:
            state = self.pending.state
            self.pending = next(self.states, None)
        if self.pending:
            self.next_change = self.pending.done
        if state:
            bar = Image.new("RGB", (PANEL - 20, 36), "#101e30")
            draw = ImageDraw.Draw(bar)
            rows = state.split("\n", 1)
            size = 16 if len(rows) == 1 else 14
            for index, row in enumerate(rows):
                y = (2 * index + 1) * bar.height // (2 * len(rows))
                _text(draw, 12, y, _ellipsize(draw, row, _font(size), bar.width - 24), size)
            self.state_bar = np.asarray(bar)
        while self.index < len(self.actions):
            action = self.actions[self.index]
            if action.start > t:
                self.next_change = min(self.next_change, action.start)
                break
            self.index += 1
            if action.kind != "move":
                self.history.append(action)
                del self.history[:-3]
            if action.end > t:
                self.marks.append(action)
        self.marks = [mark for mark in self.marks if mark.end > t]
        for mark in self.marks:
            self.next_change = min(self.next_change, mark.end)
            if mark.done > t:
                self.next_change = min(self.next_change, mark.done)
        for action in self.history:
            if action.done > t:
                self.next_change = min(self.next_change, action.done)
        self.layer = None
        if self.marks or self.history:
            layer = _overlay_layer(self.marks, self.history, box, t)
            self.bounds = layer.getbbox()
            if self.bounds:
                self.layer = layer.crop(self.bounds)
        return True

    def paint(self, pixels):
        if self.state_bar is not None:
            pixels[5:41, 10:-10] = self.state_bar
        if self.layer is not None:
            x, y, right, bottom = self.bounds
            region = pixels[y:bottom, x:right]
            image = Image.fromarray(region)
            image.paste(self.layer, mask=self.layer)
            region[:] = image


def _step_times(timeline, calls):
    if timeline.step_times is not None:
        if not timeline.step_times:
            raise ValueError("a step video needs nonempty step_times")
        return timeline.step_times
    # Without per-frame measurements only a native call's start/end and action
    # count are known. Keep gaps between calls and place the final frame at return.
    times = []
    for start, done, record in calls:
        if not record["stateful"]:
            continue
        count = record.get("env_steps")
        if type(count) is not int or count < 0:
            raise ValueError("estimating step times needs a nonnegative env_steps for each motion")
        if not count:
            continue
        times.extend(start + (done - start) * (i / count) for i in range(1, count))
        times.append(done)
    if not times:
        raise ValueError("step video requires timeline.step_times or timed native calls")
    _ordered(times, timeline.elapsed)
    return times


def _match_count(path, stream, times):
    count = stream.get("nb_frames")
    if count and int(count) != len(times):
        raise ValueError(f"{path}: got {len(times)} timestamps for {count} frames")


def _frame_box(width, height):
    dar = width / height
    draw_w = min(PANEL, max(1, round(VIDEO_H * dar)))
    draw_h = min(VIDEO_H, max(1, round(PANEL / dar)))
    return (PANEL - draw_w) // 2, (VIDEO_H - draw_h) // 2, draw_w, draw_h


class _Frames:
    def __init__(self, stack, path, times, *, before=None):
        self.path, self.times = path, times
        self.index = -1
        self.count = len(times)
        limit = ()
        if before is not None:
            # Full-size post-step frames replace the sparse stream from here on.
            self.count = bisect_left(times, before)
            limit = ("-frames:v", str(self.count))
            if not self.count:
                return
        # Fit the display aspect; don't crop the camera grid or resample time.
        vf = (
            f"scale='min({PANEL},max(1,round({VIDEO_H}*dar)))':"
            f"'min({VIDEO_H},max(1,round({PANEL}/dar)))',setsar=1,format=rgb24,"
            f"pad={PANEL}:{VIDEO_H}:(ow-iw)/2:(oh-ih)/2:color=0x070b12"
        )
        self.decoder = stack.enter_context(
            subprocess.Popen(
                [
                    *FFMPEG,
                    "-hwaccel",
                    "none",
                    "-threads",
                    "2",
                    *LOCAL_MP4,
                    "-i",
                    str(path),
                    "-map",
                    "0:v:0",
                    "-vf",
                    vf,
                    *limit,
                    "-vsync",
                    "0",
                    "-f",
                    "rawvideo",
                    "-threads",
                    "1",
                    "-pix_fmt",
                    "rgb24",
                    "pipe:1",
                ],
                stdout=subprocess.PIPE,
            )
        )
        self.pixels = np.empty((VIDEO_H, PANEL, 3), dtype=np.uint8)

    def advance(self, t, finished):
        if not self.count:
            return False
        target = bisect_right(self.times, t, hi=self.count) - 1
        dirty = target > self.index
        while self.index < target:
            if self.decoder.stdout.readinto(self.pixels) != self.pixels.nbytes:
                raise ValueError(f"{self.path}: video ended before frame {self.index + 2}")
            self.index += 1
        if finished and (self.decoder.stdout.read(1) or self.decoder.wait()):
            raise ValueError(f"{self.path}: decoder error or more frames than timestamps")
        return dirty


class _Panel:
    def __init__(self, stack, path, timeline, side, actions, steps, calls):
        self.timeline = timeline
        self.hud = _ActionHUD(actions) if actions else None
        self.x, _, color = side
        self.color = tuple(bytes.fromhex(color[1:]))
        info = _probe(path, packets=timeline.frame_times is None)
        stream = info["streams"][0]
        self.box = _frame_box(stream["width"], stream["height"])
        if timeline.frame_times is None:
            self.seconds, times = _linear_times(info, timeline.elapsed)
        else:
            self.seconds, times = timeline.elapsed, timeline.frame_times
            _match_count(path, stream, times)
        self.motion = None
        before = None
        if steps is not None:
            native_times = _step_times(timeline, calls)
            stream = _probe(steps)["streams"][0]
            if (stream["width"], stream["height"]) != SIZE:
                raise ValueError(f"{steps}: expected a {SIZE[0]}x{SIZE[1]} step video")
            _match_count(steps, stream, native_times)
            before = native_times[0]
            self.motion = _Frames(stack, steps, native_times)
        self.base = _Frames(stack, path, times, before=before)
        self.next_event = 0
        self.counters = {}
        self.finished = False

    def paint(self, canvas, wall):
        if self.finished:
            return
        x, t = self.x, min(wall, self.seconds)
        self.finished = t == self.seconds
        # Before the first timestamp the waiting panel stays visible, never a future frame.
        source = self.base
        dirty = source.advance(t, self.finished)
        switched = False
        if self.motion is not None:
            previous = self.motion.index
            moved = self.motion.advance(t, self.finished)
            if self.motion.index >= 0:
                source, dirty = self.motion, moved
                if previous < 0:
                    switched = True
                    self.box = _frame_box(*SIZE)
        if source.index >= 0:
            if self.hud and self.hud.advance(t, self.box):
                dirty = True
            if dirty:
                # Paint onto the canvas, never a decoder buffer: marks can expire mid-hold.
                pixels = canvas[VIDEO_Y:TRACK_Y, x : x + PANEL]
                pixels[:] = source.pixels
                if self.hud:
                    self.hud.paint(pixels)
        canvas[133:207, x + PANEL - 284 : x + PANEL - 2] = _clock(round(t * 1000))
        length = round(PANEL * t / self.seconds)
        canvas[TRACK_Y : TRACK_Y + 6, x : x + length] = self.color
        previous = self.next_event
        events = self.timeline.events
        while self.next_event < len(events) and events[self.next_event]["t"] <= t:
            event = events[self.next_event]
            for key in ("step", "turn"):
                if key in event:
                    self.counters[key] = event[key]
            self.next_event += 1
        if t == 0 or switched or previous != self.next_event or self.finished:
            canvas[831:915, x + 4 : x + PANEL - 4] = _details(
                self.timeline, self.seconds, self.finished, self.counters, source is self.motion
            )


def _render(
    videos,
    timelines,
    scene,
    movie,
    preview,
    fps,
    speed,
    *,
    actions,
    ink_preview,
    steps,
    calls,
):
    canvas = _background(scene, speed, timelines)
    canvas[944:1032, MARGIN:-MARGIN] = _summary(*timelines, final=False)
    ink_target_t = None
    if ink_preview:
        active = actions[0] or actions[1]
        inks = [a for side in actions for a in side if a.kind == "ink"]
        if inks:
            caption = next((a for a in reversed(inks) if a.text), inks[-1])
            ink_target_t = caption.start + 0.15
        elif active:
            last = next((a for a in reversed(active) if a.kind != "move"), active[-1])
            ink_target_t = last.done
    ink_captured = False
    with ExitStack() as stack:
        panels = [
            _Panel(stack, *args)
            for args in zip(videos, timelines, SIDES, actions, steps, calls, strict=True)
        ]
        duration = max(panel.seconds for panel in panels)
        # Sample the endpoint explicitly, even when the last frame falls between ticks.
        frames = math.ceil(math.nextafter(duration * fps / speed, 0.0))
        hold = HOLD_S * fps
        encoder = stack.enter_context(
            subprocess.Popen(
                [
                    *FFMPEG,
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    f"{WIDTH}x{HEIGHT}",
                    "-r",
                    str(fps),
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "4",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "17",
                    "-vf",
                    f"scale=out_color_matrix=bt709,tpad=stop_mode=clone:stop={hold - 1}",
                    "-colorspace",
                    "bt709",
                    "-color_primaries",
                    "bt709",
                    "-color_trc",
                    "bt709",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(movie),
                ],
                stdin=subprocess.PIPE,
            )
        )
        for tick in range(frames):
            # Keep the opening tick exact; tolerate a one-ULP undershoot at later ticks.
            wall = math.nextafter(tick * speed / fps, math.inf) if tick else 0.0
            for panel in panels:
                panel.paint(canvas, wall)
            if ink_target_t is not None and not ink_captured and wall >= ink_target_t:
                Image.fromarray(canvas).save(ink_preview, format="PNG")
                ink_captured = True
            encoder.stdin.write(canvas)
        for panel in panels:
            panel.paint(canvas, duration)
        canvas[944:1032, MARGIN:-MARGIN] = _summary(*timelines, final=True)
        encoder.stdin.write(canvas)
    if encoder.returncode or int(_probe(movie)["streams"][0].get("nb_frames", 0)) != frames + hold:
        raise ValueError("encoder did not produce the complete comparison")
    if preview:
        Image.fromarray(canvas).save(preview, format="PNG")
    if ink_preview and not ink_captured:
        Image.fromarray(canvas).save(ink_preview, format="PNG")
    return frames + hold


def compose(
    left,
    right,
    output,
    *,
    seed=None,
    left_timeline=None,
    right_timeline=None,
    left_events=None,
    right_events=None,
    left_steps=None,
    right_steps=None,
    left_calls=None,
    right_calls=None,
    left_seconds=None,
    right_seconds=None,
    left_status=None,
    right_status=None,
    fps=24,
    speed=1.0,
    preview=None,
    ink_preview=None,
):
    """Publish a new H.264 comparison with optional Coder logs on either side.

    Supply skydive.mp4 as the sparse input and skydive_steps.mp4 as the step stream.
    Timelines attach both streams to measured wall time. A plain MP4 without a timeline
    uses its presentation timestamps and does not establish a measured run duration.
    """
    if type(fps) is not int or not 1 <= fps <= 60 or not _seconds(speed):
        raise ValueError("need a positive speed and fps in [1, 60]")
    videos = (Path(left).resolve(), Path(right).resolve())
    steps = tuple(Path(p).resolve() if p is not None else None for p in (left_steps, right_steps))
    for path in (*videos, *steps):
        if path is not None and not path.is_file():
            raise ValueError(f"missing video: {path}")
    timelines = (
        Timeline.load(left_timeline, left_seconds, left_status),
        Timeline.load(right_timeline, right_seconds, right_status),
    )
    scene = _scene(seed, *timelines)
    calls = (_load_calls(left_calls, timelines[0]), _load_calls(right_calls, timelines[1]))
    actions = (
        _load_actions(left_events, timelines[0], calls[0]),
        _load_actions(right_events, timelines[1], calls[1]),
    )
    with (
        _stage(output, ".mp4") as movie,
        _stage(preview, ".png") as still,
        _stage(ink_preview, ".png") as ink_still,
    ):
        frames = _render(
            videos,
            timelines,
            scene,
            movie,
            still,
            fps,
            speed,
            actions=actions,
            ink_preview=ink_still,
            steps=steps,
            calls=calls,
        )
    return {
        "frames": frames,
        "fps": fps,
        "elapsed_s": [t.elapsed for t in timelines],
        "ratio": _ratio(*timelines),
        "overlays": sum(a.kind in ("click", "ink") for side in actions for a in side),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Requires ffmpeg (libx264) and ffprobe. Noto Sans CJK SC enables Chinese captions. "
        "Without frame_times, playback is estimated from MP4 presentation times. Without elapsed_s "
        "or explicit seconds, video duration is only an estimate and no ratio is shown.",
    )
    parser.add_argument("--seed", type=int, help="label and check the scene")
    for side, (_, name, _) in zip(("left", "right"), SIDES, strict=True):
        parser.add_argument(f"--{side}", type=Path, required=True, metavar="MP4", help=name)
        parser.add_argument(
            f"--{side}-timeline",
            type=Path,
            metavar="JSON",
            help="timeline.json: elapsed_s, started_at, frame_times, step_times, events, passed, seed, task",
        )
        parser.add_argument(f"--{side}-seconds", type=float, help="measured wall-clock seconds")
        parser.add_argument(f"--{side}-status", choices=STATUS, help="actual run result")
        parser.add_argument(
            f"--{side}-events", type=Path, metavar="JSONL", help="skydive_events.jsonl: commands and state"
        )
        parser.add_argument(
            f"--{side}-steps",
            type=Path,
            metavar="MP4",
            help="1280x720 skydive_steps.mp4 (two or three cameras); uses step_times or timed calls",
        )
        parser.add_argument(
            f"--{side}-calls",
            type=Path,
            metavar="JSONL",
            help="Coder calls.jsonl for primitive labels and timings; requires timeline.started_at",
        )
    parser.add_argument("--speed", type=float, default=1.0, help="wall seconds per video second")
    parser.add_argument("--fps", type=int, default=24, help="output frame rate (1–60)")
    parser.add_argument("-o", "--output", type=Path, required=True, metavar="NEW_MP4")
    parser.add_argument("--preview", type=Path, metavar="NEW_PNG", help="final comparison card")
    parser.add_argument(
        "--ink-preview", type=Path, metavar="NEW_PNG", help="frame with active Skydive action"
    )
    try:
        print(json.dumps(compose(**vars(parser.parse_args(argv)))))
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
