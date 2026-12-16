# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""A Coder replay shows what was measured, only when it was measured."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest
from PIL import Image

from pyrualean._backend import Ledger
from pyrualean.robots import get_adapter
from pyrualean.skydive import compose_compare_video as video
from pyrualean.skydive.hud_canvas import HudCanvas, i420


def test_linear_estimate_preserves_presentation_gaps_and_final_sample():
    # Reordered packets, an edit-list discard and a nonzero start PTS.
    info = {
        "packets": [
            {"pts_time": "1", "flags": "_D"},
            {"pts_time": "2"},
            {"pts_time": "6", "duration_time": "1"},
            {"pts_time": "3"},
        ]
    }
    assert video._linear_times(info, None) == (5, [0, 1, 4])
    assert video._linear_times(info, 20) == (20, [0, 4, 16])


@pytest.mark.parametrize(
    "invalid",
    [
        {"frame_times": [0.2, 0.1]},
        {"frame_times": [0, 1.01]},
        {"frame_times": [False]},
        {"step_times": [0.1, 0.05]},
        {"step_times": [-0.1]},
        {"step_times": [0, 1.01]},
        {"step_times": [False]},
        {"task": True},
        {"events": [{"t": 0.7}, {"t": 0.6}]},
        {"events": [{"t": 0, "turn": -1}]},
        {"elapsed_s": float("nan")},
        {"started_at": float("inf")},
        {"started_at": False},
        {"passed": 1},
    ],
)
def test_invalid_episode_data_is_not_silently_estimated(tmp_path, invalid):
    path = tmp_path / "timeline.json"
    path.write_text(json.dumps({"elapsed_s": 1, **invalid}), encoding="utf-8")
    with pytest.raises(ValueError):
        video.Timeline.load(path)


def test_ratio_requires_measured_times_and_two_uncontradicted_passes(tmp_path):
    path = tmp_path / "timeline.json"
    path.write_text('{"elapsed_s":2,"passed":true,"seed":14}', encoding="utf-8")
    left = video.Timeline.load(path)
    assert video._ratio(left, video.Timeline.load(status="PASS")) is None
    assert video._ratio(left, video.Timeline.load(seconds=5)) is None
    assert video._ratio(left, video.Timeline.load(seconds=5, status="FAIL")) is None
    assert video._ratio(left, video.Timeline.load(seconds=5, status="PASS")) == 2.5
    with pytest.raises(ValueError, match="status"):
        video.Timeline.load(path, status="FAIL")
    with pytest.raises(ValueError, match="elapsed_s"):
        video.Timeline.load(path, seconds=3)
    with pytest.raises(ValueError, match="seed"):
        video._scene(480, left, video.Timeline.load())


def test_refuses_input_aliases_and_existing_preview_before_encoding(tmp_path):
    source = tmp_path / "source.mp4"
    source.write_bytes(b"keep")
    alias = tmp_path / "alias.mp4"
    alias.hardlink_to(source)
    preview = tmp_path / "preview.png"
    preview.symlink_to(source)
    output = tmp_path / "movie.mp4"
    with pytest.raises(FileExistsError):
        video.compose(source, source, alias)
    with pytest.raises(FileExistsError):
        video.compose(source, source, output, preview=preview)
    assert not output.exists()
    assert alias.samefile(source) and preview.is_symlink() and source.read_bytes() == b"keep"


def test_destination_created_during_render_is_not_replaced(tmp_path):
    path = tmp_path / "movie.mp4"
    with pytest.raises(FileExistsError), video._stage(path, ".mp4") as staged:
        staged.write_bytes(b"new")
        path.write_bytes(b"other writer")
    assert path.read_bytes() == b"other writer"


def test_between_tick_endpoints_freeze_and_hold_both_last_frames(tmp_path):
    source, output = tmp_path / "two-frames.mp4", tmp_path / "comparison.mp4"
    ffmpeg = ["ffmpeg", "-v", "error", "-nostdin", "-filter_threads", "1"]
    subprocess.run(
        [
            *ffmpeg,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "16x16",
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            str(source),
        ],
        input=bytes((255, 0, 0)) * 256 + bytes((0, 255, 0)) * 256,
        check=True,
    )
    left, right = tmp_path / "left.json", tmp_path / "right.json"
    for path, elapsed in ((left, 0.8), (right, 1.3)):
        path.write_text(json.dumps({"frame_times": [0, elapsed], "elapsed_s": elapsed}))
    video.compose(source, source, output, left_timeline=left, right_timeline=right, fps=2, speed=2)
    strip = subprocess.check_output(
        [
            *ffmpeg,
            "-threads",
            "1",
            "-i",
            str(output),
            "-vf",
            "crop=iw:2:0:ih/2",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-threads",
            "1",
            "pipe:1",
        ]
    )
    centers = np.frombuffer(strip, np.uint8).reshape(-1, 2, 1920, 3)[:, 0, (480, 1440)]
    # Wall ticks 0 and 1, then two playback seconds holding both green endpoints.
    assert (centers[:, :, 1] > 200).tolist() == [[False, False], [True, False]] + [[True, True]] * 4


def _jsonl(path, records):
    path.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    return path


def _ledger(path, entries):
    ledger = Ledger()
    for start, elapsed, tool, kwargs, steps, summary in entries:
        record = ledger.open(tool, kwargs, stateful=steps is not None)
        record.started_at = 1_700_000_000 + start
        record.elapsed_s = elapsed
        record.env_steps = steps
        record.ok = True
        record.summary = summary
    ledger.write_jsonl(path)
    return path


def test_ledger_distinguishes_motion_results_from_dispatch_and_reconstructs_idle_gaps(tmp_path):
    target = {
        "xyz": [-0.125, 0.32, 0.84],
        "arm": "left",
        "gripper": 0,
        "pitch": 90.0,
        "yaw": -15.0,
        "roll": 0.0,
        "path": "line",
    }
    cam = "cam_head"
    ledger = _ledger(
        tmp_path / "calls.jsonl",
        [
            (0, 0.01, "artifact", {"name": "cam_head.png"}, None, {}),
            (0.1, 0.01, "view_env_state", {"step": -1}, None, {}),
            (0.2, 0.1, "segment", {"text_prompt": "cube", "camera": cam}, None, {"found": False}),
            (0.5, 1, "move_pose", target, 2, {"blocked": True, "reached": False}),
            (2, 0.5, "grip", {"arm": "left", "gripper": 1}, 1, {"holding": False, "opening": 0}),
            (
                3, 0.5, "grip", {"arm": "right", "gripper": -1, "opening": 0.35}, 1,
                {"holding": False, "opening": 0.34},
            ),
            (4, 0.1, "home", {"arm": "both"}, 0, {"reached": False}),
            (5, 0.5, "home", {"arm": "right"}, 1, {"truncated": True}),
        ],
    )
    path = tmp_path / "timeline.json"
    path.write_text('{"elapsed_s":6,"started_at":1700000000}')
    timeline = video.Timeline.load(path)
    calls = video._load_calls(ledger, timeline)
    assert video._step_times(timeline, calls) == [1, 1.5, 2.5, 3.5, 5.5]
    actions = video._load_actions(None, timeline, calls)
    assert [a.status for a in actions] == ["MISSED", "BLOCKED", "EMPTY", "OK", "MISSED", "TRUNCATED"]
    segment, move, close, partial, home, _ = actions
    assert "segment(" in segment.text and "cube" in segment.text and cam in segment.text
    assert move.text.startswith("move_to(") and "arm=left" in move.text
    assert "-0.1250" in move.text and "yaw=-15" in move.text and "path=line" in move.text
    assert "gripper=0 KEEP" in move.text
    assert "gripper=+1 CLOSE" in close.text and "open 0.0%" in close.detail
    assert "gripper=-1 OPEN" in partial.text and "opening=0.35" in partial.text
    assert "open 34.0%" in partial.detail
    assert home.text == "home(arm=both)"


@pytest.mark.parametrize("robot", ["libero_xpl", "robolab_xpl", "robodojo_xpl", "robotwin_xpl"])
def test_shortcut_labels_follow_arm_layout_and_never_use_opening_as_command(tmp_path, robot):
    cls = get_adapter(robot).robot_cls
    dual = "left" in cls.ARMS
    arm_state = {"tcp_pos": [-0.3, 0.1, 0.8], "gripper": 1.0}
    state = {"left": arm_state if dual else None, "right": arm_state, "step": 3}
    keys = "QAEDHS" if dual else "EDHS"
    path = _jsonl(
        tmp_path / "skydive_events.jsonl",
        [
            {"t": i, "command": {"type": "computer.press", "key": key.lower()}, "state": state}
            for i, key in enumerate(keys)
        ],
    )
    actions = video._load_actions(path, video.Timeline.load(seconds=6))
    for action in actions[:-2]:
        arm = "left" if action.key in "QA" else "right"
        sign = f"{cls.OPEN} OPEN" if action.key in "QE" else f"{cls.CLOSE:+} CLOSE"
        assert action.text == f"set_gripper(arm={arm}, gripper={sign})"
        assert "open 100.0%" in action.state
        assert ("L TCP" in action.state) == dual and "R TCP" in action.state
    assert actions[-2].text == ("home(arm=both)" if dual else "home(arm=right)")
    assert actions[-1].text == "state()"


def test_both_measured_openings_survive_the_rendered_state_bar(tmp_path):
    events = _jsonl(
        tmp_path / "skydive_events.jsonl",
        [
            {
                "t": t,
                "command": {"type": "computer.press", "key": "S"},
                "state": {
                    "step": 123,
                    "left": {"tcp_pos": [-0.1234, -0.5678, 0.9123], "gripper": left},
                    "right": {"tcp_pos": [0.1234, -0.5678, 0.9123], "gripper": right},
                },
            }
            for t, (left, right) in enumerate(((0.491, 0.871), (0.499, 0.871), (0.499, 0.879)))
        ],
    )
    hud = video._ActionHUD(video._load_actions(events, video.Timeline.load(seconds=3)))
    pixels = np.zeros((600, 900, 3), dtype=np.uint8)

    def state_bar(t):
        hud.advance(t, (0, 47, 900, 506))
        hud.paint(pixels)
        return pixels[:41].copy()

    initial = state_bar(0)
    left_changed = state_bar(1)
    assert not np.array_equal(initial, left_changed)
    assert not np.array_equal(left_changed, state_bar(2))


def test_command_result_state_and_cursor_are_time_gated(tmp_path):
    point = {"xyz": [0.12, -0.25, 0.95], "pixel": [120, 90], "camera": "cam_head"}
    events = _jsonl(
        tmp_path / "skydive_events.jsonl",
        [
            {"t": 0.1, "command": {"type": "computer.move", "x": {"absolute": 128}, "y": 180}},
            {
                "start_t": 0.2,
                "t": 0.6,
                "command": {"type": "computer.click", "button": "left"},
                "results": [{"method": "back_project", "value": point}],
                "state": {"step": 0, "left": None, "right": {"gripper": 1.0}},
                "status": "SUCCESS",
            },
            {"t": 0.8, "command": {"type": "computer.press", "character": "S"}},
            {
                "start_t": 1,
                "t": 2,
                "command": {"type": "computer.text", "text": "locate('cube')"},
                "results": [{"method": "locate", "value": {"found": False}}],
                "status": "MISSED",
            },
            {
                "t": 2.1,
                "command": {"type": "computer.ink", "points": ["512,350"], "text": "aim"},
            },
            {"t": 2.2, "command": {"type": "computer.hover", "x": {"relative": 768}}},
        ],
    )
    ledger = _ledger(
        tmp_path / "calls.jsonl",
        [(0.25, 0.1, "back_project", {"camera": "cam_head", "row": 120, "col": 90}, None, {})],
    )
    path = tmp_path / "timeline.json"
    path.write_text('{"elapsed_s":4,"started_at":1700000000}')
    timeline = video.Timeline.load(path)
    actions = video._load_actions(events, timeline, video._load_calls(ledger, timeline))
    assert [a.kind for a in actions] == ["move", "click", "key", "text", "ink", "move"]
    assert "cam_head" in actions[1].detail and "(row,col)=[120, 90]" in actions[1].detail
    assert "-0.2500" in actions[1].xyz
    hud = video._ActionHUD(actions)

    def render(t):
        pixels = np.zeros((600, 900, 3), dtype=np.uint8)
        hud.advance(t, (0, 47, 900, 506))
        hud.paint(pixels)
        return pixels

    move = render(0.1)
    assert move[173, 90, 1] > 160 and not move[500:].any()
    click = render(0.2)
    assert click[173, 99, 1] > 160  # Aim uses the previous cursor, not the screen center.
    assert not click[:40].any() and click[565:586, 780:880].max() < 100
    measured = render(0.6)
    assert measured[:40].max() > 180 and measured[565:586, 780:880, 1].max() > 180
    assert not np.array_equal(click[155:195, 110:360], measured[155:195, 110:360])
    key = render(0.8)
    assert key[565:586, 110:140, 0].max() > 200
    running = render(1.5)
    assert running[565:586, 780:880].max() < 100
    missed = render(2)
    assert missed[565:586, 780:880, 0].max() > 200
    ink = render(2.1)
    assert ink[294:395, 360:550].max() > 180
    hover = render(2.2)
    assert hover[173, 630, 1] > 160
    np.testing.assert_array_equal(hover[500:], ink[500:])


def _pane_clip(path, robot, frames, fps):
    """Encode Coder's actual two/three-pane I420 layout, with a distinct grey per camera."""
    hud = HudCanvas(get_adapter(robot).cameras)
    with subprocess.Popen(
        [
            *video.FFMPEG,
            "-f", "rawvideo",
            "-pix_fmt", "yuv420p",
            "-s", "1280x720",
            "-r", str(fps),
            "-i", "pipe:0",
            "-c:v", "libx264",
            "-threads", "1",
            str(path),
        ],
        stdin=subprocess.PIPE,
    ) as encoder:
        for colors in frames:
            images = {
                name: Image.new("RGB", (16, 16), (level,) * 3)
                for name, level in zip(hud.cameras, colors, strict=True)
            }
            encoder.stdin.write(i420(hud.render(images)))
    assert encoder.returncode == 0
    return path


def _timeline(path, times, elapsed):
    path.write_text(
        json.dumps(
            {
                "task": 0,
                "seed": 13,
                "elapsed_s": elapsed,
                "started_at": 1_700_000_000,
                "frame_times": [0, 2],
                "step_times": times,
                "events": [{"t": 0, "turn": 0, "step": 0}, {"t": 2, "turn": 3, "step": 1}],
            }
        )
    )
    return path


def test_comparison_uses_actual_frame_times_for_both_camera_layouts(tmp_path, capsys):
    initial = (16, 16, 16)
    first, second, last = (60, 90, 120), (120, 60, 90), (90, 120, 60)
    one, two = (140, 90), (90, 140)
    left = _pane_clip(tmp_path / "skydive.mp4", "robotwin_xpl", [initial, (200, 200, 200)], 15)
    steps = _pane_clip(tmp_path / "skydive_steps.mp4", "robotwin_xpl", [first, second, last], 20)
    right = _pane_clip(tmp_path / "right.mp4", "libero_xpl", [initial[:2], (200, 200)], 15)
    right_steps = _pane_clip(tmp_path / "right_steps.mp4", "libero_xpl", [one, two], 20)
    timeline = _timeline(tmp_path / "timeline.json", [1, 1.5, 5], 5)
    baseline = _timeline(tmp_path / "right.json", [0.5, 2.5], 4)
    # A client's final action need not return a fresh observation. The ledger
    # therefore cannot override measured step_times, even when the counts differ.
    ledger = _ledger(
        tmp_path / "calls.jsonl",
        [
            (
                0.875, 0.875, "move_pose",
                {"xyz": [0.15, 0, 0.9], "arm": "right", "gripper": 0, "path": "auto"},
                2, {"reached": True, "steps_used": 2},
            ),
            (4, 1, "home", {"arm": "right"}, 2, {"reached": True}),
        ],
    )
    events = _jsonl(
        tmp_path / "skydive_events.jsonl",
        [
            {
                "start_t": 0.4,
                "t": 0.5,
                "command": {"type": "computer.click", "x": 128, "y": 180},
                "status": "SUCCESS",
                "xyz_m": [0.15, 0, 0.9],
            },
            {
                "t": 0.75,
                "command": {
                    "type": "computer.ink",
                    "tool": "pen",
                    "points": ["128,540", "+128,+0"],
                    "size": 16,
                    "color": "yellow",
                },
            },
            {
                "start_t": 0.8,
                "t": 1.8,
                "command": {"type": "computer.text", "text": "move_to([0.15, 0, 0.9])"},
                "status": "SUCCESS",
                "results": [{"method": "move_to", "value": {"reached": True, "steps_used": 2}}],
                "state": {
                    "step": 1,
                    "left": {"tcp_pos": [-0.1234, -0.0067, 0.8044], "gripper": 1.0},
                    "right": {"tcp_pos": [0.15, 0, 0.9], "gripper": 0.3},
                },
            },
        ],
    )
    output, preview, ink = tmp_path / "result.mp4", tmp_path / "end.png", tmp_path / "ink.png"
    argv = [
        "--left", left,
        "--left-steps", steps,
        "--left-timeline", timeline,
        "--left-calls", ledger,
        "--left-events", events,
        "--left-status", "PASS",
        "--right", right,
        "--right-steps", right_steps,
        "--right-timeline", baseline,
        "--right-status", "PASS",
        "--fps", 2,
        "--preview", preview,
        "--ink-preview", ink,
        "-o", output,
    ]
    assert video.main([str(arg) for arg in argv]) == 0
    stats = json.loads(capsys.readouterr().out)
    assert stats["overlays"] == 2 and stats["ratio"] == 0.8
    assert stats["frames"] == 14
    # Decode just two narrow strips through the camera centers at each replay tick.
    samples = subprocess.check_output(
        [
            *video.FFMPEG,
            "-threads", "1",
            "-i", str(output),
            "-vf", "split[a][b];[a]crop=iw:8:0:386[top];[b]crop=iw:8:0:638[bot];[top][bot]vstack",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "-threads", "1",
            "pipe:1",
        ]
    )
    bands = np.frombuffer(samples, np.uint8).reshape(-1, 16, 1920, 3)
    left_views = bands[:, (3, 3, 12), (48 + 465, 48 + 700, 48 + 700), 0]
    right_views = bands[:, 3, (972 + 240, 972 + 700), 0]
    # The sparse observations at t=2 must not overwrite the last native views.
    expected = [initial, initial, first] + [second] * 7 + [last] * 4
    np.testing.assert_allclose(left_views, expected, atol=8)
    np.testing.assert_allclose(right_views, [initial[:2]] + [one] * 4 + [two] * 9, atol=8)
    # The click and ink must survive motion and disappear again during holds.
    assert (bands[:, 3, 48 + 90].min(axis=1) > 170).tolist() == [False] + [True] * 6 + [False] * 7
    assert (bands[:, 12, 48 + 135, 0] > 180).tolist() == [False] * 2 + [True] * 8 + [False] * 4
    with Image.open(ink) as still:
        assert still.getpixel((48 + 99, 389))[1] > 160
        assert still.getpixel((48 + 17, 216 + 576))[2] > 210  # Active native call.
        assert still.getpixel((48 + 80, 818))[1] > 180 > still.getpixel((48 + 700, 818))[1]
    with Image.open(preview) as still:
        assert abs(still.getpixel((48 + 700, 642))[0] - last[2]) < 8
        assert still.getpixel((48 + 700, 818))[1] > 180


def test_step_stream_rejects_wrong_frame_count_before_publishing(tmp_path):
    source = _pane_clip(tmp_path / "skydive.mp4", "robolab_xpl", [(15, 20), (50, 65)], 15)
    timeline = _timeline(tmp_path / "timeline.json", [1], 3)
    output = tmp_path / "result.mp4"
    with pytest.raises(ValueError, match="timestamps for 2 frames"):
        video.compose(source, source, output, left_timeline=timeline, left_steps=source)
    assert not output.exists()
