#!/usr/bin/env python3
"""Render cinema-grade, exact wall-clock-synchronized side-by-side RoboDojo comparison videos (MP4 + GIF).

Reconstructs exact per-turn wall-clock intervals ([LLM wait] vs [motion/streaming exec]) from
``openai_events.jsonl``, ``tool_turns.json``, ``messages.json``, and ``skydive_telemetry.json``
and composites the real Isaac Sim 5.1 head + wrist camera MP4 streams onto a unified live stopwatch.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
FONT_MONO_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"


def _font(path: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    try:
        return ImageFont.truetype(path, size)
    except Exception:
        return ImageFont.load_default()


@dataclass
class TurnSegment:
    turn_idx: int
    wait_start: float
    exec_start: float
    exec_end: float
    stream_done: float  # <= exec_start for Release; often > exec_start (overlap!) for Skydive
    step_start: int
    step_end: int
    code_lines: list[str]
    streamed_stmts: int
    overlap_s: float
    kv_hit_pct: float | None
    prefetch_hits: int
    is_finish: bool = False


@dataclass
class EpisodeTrack:
    mode: str
    label: str
    task: str
    layout: int
    policy_wall_s: float
    calls: int
    env_steps: int
    solved: bool
    frames_head: list[np.ndarray]
    frames_lw: list[np.ndarray]
    frames_rw: list[np.ndarray]
    segments: list[TurnSegment]
    total_overlap_s: float
    kv_hit_pct: float
    chunks_dispatched: int
    prefetch_hits: int
    prefetch_issued: int
    cold_offset_s: float = 0.0  # subtract identical cold Turn-1 SAM3 compile if desired


def _read_mp4_frames(path: Path, resize: tuple[int, int] | None = None) -> list[np.ndarray]:
    if not path.is_file():
        return []
    cap = cv2.VideoCapture(str(path))
    out: list[np.ndarray] = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if resize is not None and (rgb.shape[1], rgb.shape[0]) != resize:
            rgb = cv2.resize(rgb, resize, interpolation=cv2.INTER_AREA)
        out.append(rgb)
    cap.release()
    return out


def _extract_code_lines(messages: list[dict[str, Any]]) -> list[list[str]]:
    """Return list of assistant Python cell lines per assistant turn."""
    cells: list[list[str]] = []
    for m in messages:
        if m.get("role") != "assistant":
            continue
        txt = m.get("content")
        if isinstance(txt, list):
            txt = "\n".join(str(p.get("text", "")) for p in txt if isinstance(p, dict))
        txt = str(txt or "")
        if "<function=finish>" in txt:
            cells.append(["# finish(status='success')"])
            continue
        code = txt
        if "<parameter=code>" in txt:
            code = txt.split("<parameter=code>", 1)[1]
            if "</parameter>" in code:
                code = code.split("</parameter>", 1)[0]
        lines = [ln.rstrip() for ln in code.strip().splitlines() if ln.strip()]
        cells.append(lines or ["# ..."])
    return cells


def load_robodojo_track(
    *,
    task: str,
    layout: int,
    mode: str,
    run_root: Path,
    eval_result_root: Path,
) -> EpisodeTrack:
    is_sky = mode != "release"
    pol = "PyRUA_Lean_Skydive" if is_sky else "PyRUA_Lean_Release"
    eps = sorted(glob.glob(f"{run_root}/{task}/{mode}/episode/{task}_l{layout}_s2-*"))
    if not eps:
        raise FileNotFoundError(f"No episode dir for {task} l{layout} {mode} under {run_root}")
    ep = Path(eps[-1])

    res = json.loads((ep / "result.json").read_text())
    tool_turns = json.loads((ep / "tool_turns.json").read_text()) if (ep / "tool_turns.json").is_file() else []
    events = [json.loads(l) for l in (ep / "openai_events.jsonl").read_text().splitlines() if l.strip()]
    messages = json.loads((ep / "messages.json").read_text()) if (ep / "messages.json").is_file() else []
    sk_tel = json.loads((ep / "skydive_telemetry.json").read_text()) if (ep / "skydive_telemetry.json").is_file() else {}
    code_by_turn = _extract_code_lines(messages)

    # Find matching MP4s (head + left/right wrist)
    mp4s_head = sorted(
        glob.glob(f"{eval_result_root}/{task}/{pol}/arx_x5/2_*/*/episode_000000{layout}_cam_head_*.mp4")
    )
    if not mp4s_head:
        raise FileNotFoundError(f"No MP4 for {task} l{layout} {pol}")
    head_mp4 = Path(mp4s_head[-1])
    lw_mp4 = Path(str(head_mp4).replace("_cam_head_", "_cam_left_wrist_"))
    rw_mp4 = Path(str(head_mp4).replace("_cam_head_", "_cam_right_wrist_"))

    frames_head = _read_mp4_frames(head_mp4, resize=(640, 480))
    frames_lw = _read_mp4_frames(lw_mp4, resize=(144, 108))
    frames_rw = _read_mp4_frames(rw_mp4, resize=(144, 108))

    # Build per-turn exact wall-clock timeline segments!
    tool_evs = [e for e in events if e.get("type") == "tool"]
    req_evs = [e for e in events if e.get("type") == "request" and e.get("ok")]
    per_turn_sk = sk_tel.get("per_turn") or []

    segments: list[TurnSegment] = []
    cum_steps = 0
    prev_end = 0.0
    for idx, tev in enumerate(tool_evs):
        t_end = float(tev.get("t", prev_end))
        elapsed = float(tev.get("elapsed_s", 0.0))
        is_fin = tev.get("tool") == "finish"
        tt = tool_turns[idx] if idx < len(tool_turns) else {}
        step_delta = int(tt.get("env_steps") or 0)
        code_lines = code_by_turn[idx] if idx < len(code_by_turn) else ["# ..."]

        if is_sky and idx < len(per_turn_sk):
            pt = per_turn_sk[idx]
            wait_s = prev_end
            fa = pt.get("first_action_s")
            sd = pt.get("stream_done_s")
            if fa is not None:
                exec_start = min(t_end, max(prev_end, prev_end + float(fa)))
            else:
                exec_start = max(prev_end, t_end - elapsed)
            stream_done = min(t_end + 0.01, prev_end + float(sd)) if sd is not None else exec_start
            ov = float(pt.get("overlap_saved_s") or 0.0)
            p_tok = int(pt.get("prompt_tokens") or 0)
            c_tok = int(pt.get("cached_tokens") or 0)
            kv_pct = (100.0 * c_tok / p_tok) if p_tok > 0 else None
            pf_h = int(pt.get("prefetch_hits") or 0)
            stmts = int(pt.get("statements_executed") or len(code_lines))
        else:
            wait_s = prev_end
            req_lat = float(req_evs[idx].get("latency_s", 0.0)) if idx < len(req_evs) else 0.0
            exec_start = max(prev_end, t_end - elapsed)
            if exec_start <= prev_end + 0.02 and req_lat > 0:
                exec_start = min(t_end, prev_end + req_lat)
            stream_done = exec_start
            ov = 0.0
            kv_pct = None
            pf_h = 0
            stmts = len(code_lines)

        segments.append(
            TurnSegment(
                turn_idx=idx + 1,
                wait_start=wait_s,
                exec_start=exec_start,
                exec_end=max(exec_start, t_end),
                stream_done=stream_done,
                step_start=cum_steps,
                step_end=cum_steps + step_delta,
                code_lines=code_lines,
                streamed_stmts=stmts,
                overlap_s=ov,
                kv_hit_pct=kv_pct,
                prefetch_hits=pf_h,
                is_finish=is_fin,
            )
        )
        cum_steps += step_delta
        prev_end = max(prev_end, t_end)

    wall = float(res.get("policy_wall_s") or prev_end)
    ending = res.get("ending") or {}
    return EpisodeTrack(
        mode=mode,
        label="Skydive-Duplex (Ours)" if is_sky else "PyRUA-Coder 1.0 Release",
        task=task,
        layout=layout,
        policy_wall_s=wall,
        calls=int(res.get("tool_turns") or len(tool_evs)),
        env_steps=int(res.get("env_steps") or cum_steps),
        solved=bool(ending.get("success")),
        frames_head=frames_head,
        frames_lw=frames_lw,
        frames_rw=frames_rw,
        segments=segments,
        total_overlap_s=float(sk_tel.get("overlap_saved_s_sum") or 0.0),
        kv_hit_pct=float(sk_tel.get("kv_cache_hit_ratio") or 0.0) * 100.0,
        chunks_dispatched=int(sk_tel.get("chunks_dispatched") or 0),
        prefetch_hits=int(sk_tel.get("prefetch_hits") or 0),
        prefetch_issued=int(sk_tel.get("prefetch_issued") or 0),
    )


def sample_track_at(track: EpisodeTrack, t_wall: float) -> dict[str, Any]:
    """Query exact visual frame, state badge, active code, and telemetry at real wall-clock ``t_wall``."""
    n_frames = max(1, len(track.frames_head))
    total_steps = max(1, track.env_steps)

    if t_wall >= track.policy_wall_s:
        return {
            "frame_idx": n_frames - 1,
            "phase": "done_ok" if track.solved else "done_fail",
            "turn": track.calls,
            "steps": track.env_steps,
            "code_lines": ["# Episode complete."],
            "active_line": 0,
            "overlap_cum": track.total_overlap_s,
            "t_shown": track.policy_wall_s,
        }

    # Find segment containing t_wall
    seg = track.segments[-1] if track.segments else None
    overlap_cum = 0.0
    for s in track.segments:
        if t_wall <= s.exec_end:
            seg = s
            break
        overlap_cum += s.overlap_s

    if seg is None:
        return {
            "frame_idx": 0,
            "phase": "wait",
            "turn": 1,
            "steps": 0,
            "code_lines": ["# Initializing..."],
            "active_line": 0,
            "overlap_cum": 0.0,
            "t_shown": t_wall,
        }

    is_sky = track.mode != "release"
    if t_wall < seg.exec_start:
        # Waiting for LLM (whole cell on Release; brief TTFT on Skydive)
        frac_step = seg.step_start / total_steps
        fidx = min(n_frames - 1, int(round(frac_step * (n_frames - 1))))
        shown_code = ["# Streaming tokens from Qwen3.8-27B..."] if is_sky else ["# Blocked: waiting for full LLM response..."]
        return {
            "frame_idx": fidx,
            "phase": "ttft" if is_sky else "wait",
            "turn": seg.turn_idx,
            "steps": seg.step_start,
            "code_lines": shown_code,
            "active_line": -1,
            "overlap_cum": overlap_cum,
            "t_shown": t_wall,
        }

    dur = max(1e-4, seg.exec_end - seg.exec_start)
    prog = max(0.0, min(1.0, (t_wall - seg.exec_start) / dur))
    cur_step = seg.step_start + prog * (seg.step_end - seg.step_start)
    fidx = min(n_frames - 1, int(round((cur_step / total_steps) * (n_frames - 1))))

    if is_sky and t_wall < seg.stream_done:
        phase = "stream_exec"
    else:
        phase = "exec"

    lines = seg.code_lines
    if is_sky:
        # Show lines streaming in progressively!
        n_vis = max(1, min(len(lines), int(math.ceil(prog * len(lines) + 0.35))))
        active_line = n_vis - 1
        shown_lines = lines[:n_vis]
    else:
        shown_lines = lines
        active_line = min(len(lines) - 1, int(prog * len(lines)))

    return {
        "frame_idx": fidx,
        "phase": phase,
        "turn": seg.turn_idx,
        "steps": int(round(cur_step)),
        "code_lines": shown_lines,
        "active_line": active_line,
        "overlap_cum": overlap_cum + prog * seg.overlap_s,
        "t_shown": t_wall,
    }


def _draw_rounded_rect(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], r: int, fill: Any, outline: Any = None, width: int = 1) -> None:
    draw.rounded_rectangle(xy, radius=r, fill=fill, outline=outline, width=width)


def render_side_by_side_robodojo(
    left: EpisodeTrack,
    right: EpisodeTrack,
    *,
    title: str,
    subtitle: str,
    out_mp4: Path,
    out_gif: Path,
    playback_speed: float = 1.0,
    fps: int = 20,
    gif_fps: int = 12,
    gif_width: int = 960,
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    W, H = 1360, 790
    PAD = 24
    HEADER_H = 74
    CAM_W, CAM_H = 640, 480
    LEFT_X = PAD
    RIGHT_X = PAD + CAM_W + 32
    CAM_Y = HEADER_H + 46
    TERM_Y = CAM_Y + CAM_H + 14
    TERM_H = 152

    f_title = _font(FONT_BOLD, 21)
    f_sub = _font(FONT_REG, 13)
    f_clock = _font(FONT_MONO_BOLD, 24)
    f_hdr = _font(FONT_BOLD, 17)
    f_pill = _font(FONT_BOLD, 13)
    f_mono = _font(FONT_MONO, 13)
    f_stat = _font(FONT_MONO_BOLD, 14)
    f_big = _font(FONT_BOLD, 28)

    max_wall = max(left.policy_wall_s, right.policy_wall_s)
    hold_end_s = 2.4 * playback_speed
    total_sim_t = max_wall + hold_end_s
    total_video_s = total_sim_t / playback_speed
    total_frames = max(1, int(math.ceil(total_video_s * fps)))
    speedup = left.policy_wall_s / max(0.1, right.policy_wall_s)

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    for fi in range(total_frames):
        t_wall = min(max_wall, (fi / fps) * playback_speed)
        img = Image.new("RGB", (W, H), (10, 14, 22))
        draw = ImageDraw.Draw(img, "RGBA")

        # Top header bar
        draw.rectangle((0, 0, W, HEADER_H), fill=(15, 22, 36))
        draw.line((0, HEADER_H, W, HEADER_H), fill=(38, 52, 78), width=2)
        draw.text((PAD, 12), title, font=f_title, fill=(242, 246, 252))
        draw.text((PAD, 43), subtitle, font=f_sub, fill=(148, 166, 195))

        # Live synced stopwatch pill on top right
        pb_tag = f"{playback_speed:g}x PLAYBACK · " if playback_speed != 1.0 else "1x REAL-TIME · "
        clock_str = f"WALL {t_wall:05.1f}s"
        _draw_rounded_rect(draw, (W - 390, 15, W - PAD, 59), 10, fill=(20, 31, 52), outline=(56, 189, 248), width=2)
        draw.text((W - 374, 29), pb_tag, font=f_pill, fill=(125, 211, 252))
        draw.text((W - 210, 22), clock_str, font=f_clock, fill=(248, 250, 252))

        for side_idx, (track, px) in enumerate(((left, LEFT_X), (right, RIGHT_X))):
            is_sky = side_idx == 1
            st = sample_track_at(track, t_wall)
            accent = (16, 185, 129) if is_sky else (245, 158, 11)
            border_col = (16, 185, 129) if (is_sky and st["phase"] in ("stream_exec", "done_ok")) else (65, 82, 110)
            if not is_sky and st["phase"] == "wait":
                border_col = (245, 158, 11)
            elif st["phase"] == "done_fail":
                border_col = (239, 68, 68)

            # Column title + phase pill
            draw.text((px, HEADER_H + 14), track.label, font=f_hdr, fill=(238, 244, 252) if is_sky else (203, 213, 225))
            phase = st["phase"]
            if phase == "wait":
                ptxt, pbg, pfg = "BLOCKED · WAITING FOR LLM", (120, 53, 15, 235), (253, 230, 138)
            elif phase == "ttft":
                ptxt, pbg, pfg = "STREAMING TTFT (~0.2s)", (14, 116, 144, 235), (165, 243, 252)
            elif phase == "stream_exec":
                ptxt, pbg, pfg = "STREAMING + MOVING (OVERLAP!)", (6, 95, 70, 245), (110, 231, 183)
            elif phase == "exec":
                ptxt = "5Hz CHUNK + EXEC" if is_sky else "EXECUTING (1-STEP WS)"
                pbg = (15, 118, 110, 235) if is_sky else (30, 58, 138, 235)
                pfg = (204, 251, 241) if is_sky else (191, 219, 254)
            elif phase == "done_ok":
                ptxt = f"SOLVED · {track.policy_wall_s:.1f}s" + (f" ({speedup:.2f}x FASTER!)" if is_sky and speedup > 1.02 else "")
                pbg, pfg = (5, 150, 105, 245), (255, 255, 255)
            else:
                ptxt, pbg, pfg = f"FAILED · {track.policy_wall_s:.1f}s", (185, 28, 28, 245), (254, 226, 226)

            pw = int(draw.textlength(ptxt, font=f_pill)) + 22
            _draw_rounded_rect(draw, (px + CAM_W - pw, HEADER_H + 10, px + CAM_W, HEADER_H + 36), 8, fill=pbg)
            draw.text((px + CAM_W - pw + 11, HEADER_H + 15), ptxt, font=f_pill, fill=pfg)

            # Camera image + border
            fidx = st["frame_idx"]
            frame = track.frames_head[min(fidx, len(track.frames_head) - 1)]
            cam_im = Image.fromarray(frame)
            img.paste(cam_im, (px, CAM_Y))

            # Wrist PiP overlays (bottom-left and bottom-right corners)
            if track.frames_lw:
                lw_im = Image.fromarray(track.frames_lw[min(fidx, len(track.frames_lw) - 1)])
                img.paste(lw_im, (px + 10, CAM_Y + CAM_H - 118))
                draw.rectangle((px + 10, CAM_Y + CAM_H - 118, px + 154, CAM_Y + CAM_H - 10), outline=(148, 163, 184), width=1)
                draw.rectangle((px + 10, CAM_Y + CAM_H - 118, px + 88, CAM_Y + CAM_H - 102), fill=(10, 14, 22, 190))
                draw.text((px + 14, CAM_Y + CAM_H - 117), "L-WRIST", font=_font(FONT_MONO_BOLD, 11), fill=(226, 232, 240))
            if track.frames_rw:
                rw_im = Image.fromarray(track.frames_rw[min(fidx, len(track.frames_rw) - 1)])
                img.paste(rw_im, (px + CAM_W - 154, CAM_Y + CAM_H - 118))
                draw.rectangle((px + CAM_W - 154, CAM_Y + CAM_H - 118, px + CAM_W - 10, CAM_Y + CAM_H - 10), outline=(148, 163, 184), width=1)
                draw.rectangle((px + CAM_W - 154, CAM_Y + CAM_H - 118, px + CAM_W - 76, CAM_Y + CAM_H - 102), fill=(10, 14, 22, 190))
                draw.text((px + CAM_W - 150, CAM_Y + CAM_H - 117), "R-WRIST", font=_font(FONT_MONO_BOLD, 11), fill=(226, 232, 240))

            # Subtle dimmed banner when waiting for LLM on Release or victory badge when finished!
            if not is_sky and phase == "wait":
                _draw_rounded_rect(draw, (px + 14, CAM_Y + 14, px + 266, CAM_Y + 46), 8, fill=(120, 53, 15, 215), outline=(251, 191, 36), width=1)
                draw.text((px + 26, CAM_Y + 22), "FROZEN: WAITING FOR LLM...", font=f_pill, fill=(254, 243, 199))
            elif is_sky and phase == "stream_exec":
                _draw_rounded_rect(draw, (px + 14, CAM_Y + 14, px + 324, CAM_Y + 46), 8, fill=(6, 78, 59, 225), outline=(52, 211, 153), width=1)
                draw.text((px + 26, CAM_Y + 22), "FULL-DUPLEX: DECODE + ACT OVERLAP", font=f_pill, fill=(167, 243, 208))

            if phase == "done_ok":
                draw.rectangle((px, CAM_Y, px + CAM_W, CAM_Y + CAM_H), fill=(5, 46, 22, 48))
                badge_w = 430 if is_sky else 300
                bx0 = px + (CAM_W - badge_w) // 2
                by0 = CAM_Y + 28
                _draw_rounded_rect(draw, (bx0, by0, bx0 + badge_w, by0 + 82), 14, fill=(6, 78, 59, 238), outline=(52, 211, 153), width=3)
                top_l = f"SOLVED IN {track.policy_wall_s:.1f}s"
                sub_l = (
                    f"{speedup:.2f}x FASTER THAN RELEASE!" if (is_sky and left.solved) else
                    (f"SOLVED WHERE RELEASE FAILED ({speedup:.2f}x FASTER)" if is_sky else f"{track.calls} turns · {track.env_steps} steps")
                )
                tw = draw.textlength(top_l, font=f_big)
                sw = draw.textlength(sub_l, font=f_pill)
                draw.text((bx0 + (badge_w - tw) / 2, by0 + 12), top_l, font=f_big, fill=(255, 255, 255))
                draw.text((bx0 + (badge_w - sw) / 2, by0 + 50), sub_l, font=f_pill, fill=(167, 243, 208))
            elif phase == "done_fail":
                draw.rectangle((px, CAM_Y, px + CAM_W, CAM_Y + CAM_H), fill=(69, 10, 10, 68))
                bx0, by0 = px + 150, CAM_Y + 28
                _draw_rounded_rect(draw, (bx0, by0, bx0 + 340, by0 + 78), 14, fill=(127, 29, 29, 238), outline=(248, 113, 113), width=3)
                top_l = f"FAILED · {track.policy_wall_s:.1f}s"
                sub_l = f"{track.calls} turns · {track.env_steps} steps (budget/finish miss)"
                draw.text((bx0 + (340 - draw.textlength(top_l, font=f_big)) / 2, by0 + 10), top_l, font=f_big, fill=(255, 255, 255))
                draw.text((bx0 + (340 - draw.textlength(sub_l, font=f_pill)) / 2, by0 + 48), sub_l, font=f_pill, fill=(254, 202, 202))

            draw.rectangle((px, CAM_Y, px + CAM_W, CAM_Y + CAM_H), outline=border_col, width=3)

            # Bottom streaming code terminal + live telemetry strip
            _draw_rounded_rect(draw, (px, TERM_Y, px + CAM_W, TERM_Y + TERM_H), 10, fill=(15, 23, 42), outline=(42, 58, 86), width=1)
            # Telemetry strip at top of terminal
            draw.rectangle((px + 1, TERM_Y + 1, px + CAM_W - 1, TERM_Y + 32), fill=(21, 32, 56))
            if is_sky:
                t_str = (
                    f"t={st['t_shown']:5.1f}s | Turn {st['turn']:2d}/{track.calls} | "
                    f"Steps {st['steps']:3d} | Overlap +{st['overlap_cum']:.1f}s | KV {track.kv_hit_pct:.0f}%"
                )
            else:
                t_str = (
                    f"t={st['t_shown']:5.1f}s | Turn {st['turn']:2d}/{track.calls} | "
                    f"Steps {st['steps']:3d} | Mode: Synchronous Turn-Based"
                )
            draw.text((px + 12, TERM_Y + 8), t_str, font=f_stat, fill=(167, 243, 208) if is_sky else (253, 230, 138))

            # Code lines (last 5 lines)
            vis_lines = st["code_lines"][-5:]
            offset = max(0, len(st["code_lines"]) - 5)
            for li, ln in enumerate(vis_lines):
                abs_idx = offset + li
                is_cur = abs_idx == st["active_line"]
                ly = TERM_Y + 40 + li * 21
                if is_cur:
                    draw.rectangle((px + 6, ly - 1, px + CAM_W - 6, ly + 18), fill=(16, 185, 129, 45) if is_sky else (59, 130, 246, 40))
                txt_cut = ln[:74] + ("…" if len(ln) > 74 else "")
                col = (110, 231, 183) if (is_cur and is_sky) else ((191, 219, 254) if is_cur else (148, 163, 184))
                if txt_cut.startswith("#"):
                    col = (125, 211, 252) if is_sky else (148, 163, 184)
                prefix = "▶ " if is_cur else "  "
                draw.text((px + 10, ly), prefix + txt_cut, font=f_mono, fill=col)

        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg failed with rc={rc}")

    # Convert MP4 -> crisp palette-optimized GIF!
    gif_cmd = [
        "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(out_mp4),
        "-vf", f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=192:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
        str(out_gif),
    ]
    subprocess.run(gif_cmd, check=True)
    print(f"Rendered {out_mp4.name} ({out_mp4.stat().st_size/1e6:.2f} MB) & {out_gif.name} ({out_gif.stat().st_size/1e6:.2f} MB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render side-by-side synced RoboDojo comparison videos")
    parser.add_argument("--out", default="./demos/robodojo")
    parser.add_argument("--eval-result-root", default="./runs/robodojo_bench/eval_result/RoboDojo")
    parser.add_argument("--runs-root", default="./runs/robodojo_paired")
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    out_dir = Path(args.out)
    eval_root = Path(args.eval_result_root)
    runs_root = Path(args.runs_root)
    v2 = runs_root
    final = runs_root
    ext2 = runs_root

    specs = [
        (
            "demo_robodojo_conveyor_l1",
            "match_and_pick_from_conveyor", 1, v2, final, 2.0,
            "RoboDojo · Moving Conveyor Pick (Layout 1 · Warm)",
            "Same Qwen3.8-27B BF16+MTP Weights · Synced Wall-Clock · 51.4s vs 128.3s (2.50x Faster)",
        ),
        (
            "demo_robodojo_stack_blocks_l2",
            "stack_blocks", 2, v2, final, 1.0,
            "RoboDojo · Stack Three Blocks (Layout 2 · 1x Real-Time)",
            "Exact Same 10 Turns & Model · 41.6s vs 61.9s (1.49x Faster via Streaming + 5Hz Chunking)",
        ),
        (
            "demo_robodojo_cover_blocks_l2",
            "cover_blocks", 2, ext2, ext2, 1.5,
            "RoboDojo · Cover Blocks (Layout 2 · Warm)",
            "Same Qwen3.8-27B BF16+MTP Weights · 67.1s vs 122.1s (1.82x Faster · Both 3/3 Solved)",
        ),
        (
            "demo_robodojo_pickup_l2",
            "general_pickup", 2, v2, final, 2.0,
            "RoboDojo · General Pickup (Layout 2 · Accuracy + Speed Win)",
            "Skydive-Duplex SOLVES in 79.3s vs Release FAILS at 138.7s (50 Calls, Context Bloat)",
        ),
        (
            "demo_robodojo_bottles_l0",
            "put_bottles_into_dustbin", 0, v2, v2, 3.0,
            "RoboDojo · Put 3 Bottles Into Dustbin (Long-Horizon 700-Step)",
            "Skydive-Duplex SOLVES in 154.7s (1.82x Faster) vs Release FAILS at 282.0s / 700 Steps",
        ),
    ]
    wanted = {x.strip() for x in args.only.split(",") if x.strip()}

    for slug, task, lid, rel_root, sky_root, pb_speed, title, sub in specs:
        if wanted and slug not in wanted:
            continue
        print(f"Compositing {slug} ({task} l{lid})...", flush=True)
        left = load_robodojo_track(task=task, layout=lid, mode="release", run_root=rel_root, eval_result_root=eval_root)
        right = load_robodojo_track(task=task, layout=lid, mode="skydive_duplex", run_root=sky_root, eval_result_root=eval_root)
        render_side_by_side_robodojo(
            left, right,
            title=title, subtitle=sub,
            out_mp4=out_dir / f"{slug}.mp4",
            out_gif=out_dir / f"{slug}.gif",
            playback_speed=pb_speed,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
