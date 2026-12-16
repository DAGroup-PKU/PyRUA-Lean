#!/usr/bin/env python3
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Render cinema-grade 1x real-time side-by-side LIBERO-MAX demo MP4 + lightweight GIFs.

Reads paired recorded ``frames.npz`` + ``lm_result.json`` from ``benchmarks/libero_max_bench.py
--record-frames`` for ``release`` (left) vs ``pyrua_duplex`` (right), annotating the exact
mid-execution LIBERO-MAX intervention moment, real-time clocks, step counts, reflex triggers,
and terminal verdicts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

EVENT_LABELS = {
    "target_relocation": "TARGET RELOCATED (+12 cm)",
    "receptacle_relocation": "RECEPTACLE RELOCATED",
    "obstacle_insertion": "OBSTACLE INSERTED IN APPROACH RING",
    "distractor_burst": "5 DISTRACTORS SPAWNED MID-TASK",
    "camera_shift": "CAMERA VIEWPOINT SHIFTED (+18 deg, +12 FOV)",
    "sensor_noise_onset": "SENSOR NOISE (std=36) + 16% OCCLUSION",
    "illumination_switch": "SUDDEN ILLUMINATION SWITCH",
    "visual_theme_switch": "VISUAL THEME / COLOR PERMUTATION",
}


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for p in candidates:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def _load_ep(ep_dir: Path) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    res = json.loads((ep_dir / "lm_result.json").read_text(encoding="utf-8"))
    npz = np.load(ep_dir / "frames.npz")
    return res, npz["times"], npz["steps"], npz["frames"]


def _frame_at(times: np.ndarray, steps: np.ndarray, frames: np.ndarray, t: float) -> tuple[np.ndarray, int]:
    idx = int(np.searchsorted(times, t, side="right")) - 1
    idx = max(0, min(len(frames) - 1, idx))
    return frames[idx], int(steps[idx])


def render_pair(
    rel_dir: Path,
    dup_dir: Path,
    out_mp4: Path,
    out_gif: Path | None = None,
    *,
    fps: int = 12,
    speed: float = 1.0,
    title: str | None = None,
) -> None:
    rel_res, rel_t, rel_s, rel_f = _load_ep(rel_dir)
    dup_res, dup_t, dup_s, dup_f = _load_ep(dup_dir)

    ev_type = str(rel_res.get("change_type") or dup_res.get("change_type") or "dynamic")
    ev_label = EVENT_LABELS.get(ev_type, ev_type.upper())
    lang = str(rel_res.get("language") or dup_res.get("language") or "")

    pw, ph = 640, 480
    pad = 16
    top_h = 84
    bot_h = 82
    w = pw * 2 + pad * 3
    h = top_h + ph + bot_h + pad

    f_title = _font(22, bold=True)
    f_sub = _font(15, bold=False)
    f_badge = _font(18, bold=True)
    f_stat = _font(15, bold=True)
    f_small = _font(13, bold=False)

    t_max = max(float(rel_res["wall_s"]), float(dup_res["wall_s"]))
    hold_s = 2.0
    n_frames = max(12, int(round((t_max / speed + hold_s) * fps)))

    rendered_pil: list[Image.Image] = []
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{w}x{h}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "22",
        "-preset",
        "fast",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    rel_trig_t = rel_res.get("trigger_wall_s")
    dup_trig_t = dup_res.get("trigger_wall_s")
    dup_reflex = dup_res.get("reflex_counts") or {}
    reflex_summary = ", ".join(f"{k}:{v}" for k, v in sorted(dup_reflex.items())) or "streaming+visual_servo"

    for fi in range(n_frames):
        sim_t = min(t_max, (fi / fps) * speed)
        canvas = Image.new("RGB", (w, h), (15, 18, 25))
        draw = ImageDraw.Draw(canvas)

        # Header
        hdr = title or f"LIBERO-MAX Dynamic Benchmark — {ev_label}"
        draw.text((pad, 12), hdr, fill=(245, 248, 255), font=f_title)
        draw.text((pad, 42), f"Task: {lang[:110]}", fill=(165, 180, 205), font=f_sub)
        draw.text(
            (w - 220, 16),
            f"{speed:.1f}x REAL-TIME  t = {sim_t:5.1f}s",
            fill=(110, 225, 255),
            font=f_stat,
        )

        # Left (Release) & Right (PyRUA-Duplex)
        panels = [
            ("PyRUA-Coder Release (Turn-Based)", rel_res, rel_t, rel_s, rel_f, rel_trig_t, pad, (255, 130, 95)),
            ("PyRUA-Duplex (Ours — Full-Duplex)", dup_res, dup_t, dup_s, dup_f, dup_trig_t, pad * 2 + pw, (70, 230, 165)),
        ]
        for label, res, ts, ss, fs, trig_t, x0, accent in panels:
            done_t = float(res["wall_s"])
            panel_t = min(sim_t, done_t)
            rgb, st = _frame_at(ts, ss, fs, panel_t)
            img = Image.fromarray(rgb)
            if img.size != (pw, ph):
                img = img.resize((pw, ph), Image.Resampling.BILINEAR)
            canvas.paste(img, (x0, top_h))

            # Panel top bar
            draw.rectangle([x0, top_h, x0 + pw, top_h + 34], fill=(15, 18, 25))
            draw.text((x0 + 10, top_h + 7), label, fill=accent, font=f_badge)
            draw.text((x0 + pw - 190, top_h + 9), f"t={panel_t:4.1f}s | step={st:3d}", fill=(230, 235, 245), font=f_stat)

            # Live LIBERO-MAX perturbation flash banner
            if trig_t is not None and trig_t <= sim_t <= trig_t + 3.0:
                draw.rectangle([x0 + 12, top_h + 44, x0 + pw - 12, top_h + 76], fill=(195, 45, 35))
                draw.text(
                    (x0 + 22, top_h + 51),
                    f"EVENT FIRED @ step {res.get('trigger_step')}: {ev_label}",
                    fill=(255, 255, 255),
                    font=f_stat,
                )

            # Terminal verdict overlay once finished
            if sim_t >= done_t:
                ok = bool(res.get("success"))
                col = (28, 155, 90) if ok else (185, 48, 48)
                vtxt = f"SOLVED in {done_t:.1f}s ({res['turns']} turns)" if ok else f"FAILED @ {done_t:.1f}s ({res['turns']} turns)"
                draw.rectangle([x0 + 14, top_h + ph - 52, x0 + pw - 14, top_h + ph - 12], fill=col)
                draw.text((x0 + 26, top_h + ph - 43), vtxt, fill=(255, 255, 255), font=f_badge)

            # Footer stats
            fy = top_h + ph + 10
            trig_txt = f"event@step {res.get('trigger_step')}" if res.get("triggered") else "no trigger"
            draw.text(
                (x0 + 6, fy),
                f"Verdict: {'PASS' if res.get('success') else 'FAIL'} | Wall: {res['wall_s']:.1f}s | Turns: {res['turns']} | {trig_txt}",
                fill=(230, 235, 245),
                font=f_stat,
            )
            sub_line = (
                f"Active reflexes: {reflex_summary[:75]}"
                if "Duplex" in label
                else "Half-duplex: waits for full cell completion before re-observing"
            )
            draw.text((x0 + 6, fy + 26), sub_line, fill=(155, 175, 200), font=f_small)

        proc.stdin.write(canvas.tobytes())
        if out_gif is not None and (fi % 2 == 0 or fi == n_frames - 1):
            rendered_pil.append(canvas.resize((680, int(round(h * 680 / w))), Image.Resampling.BILINEAR))

    proc.stdin.close()
    proc.wait()

    if out_gif is not None and rendered_pil:
        # Shared global 96-color MEDIANCUT palette -> crisp < 4.5 MB GitHub GIF!
        idxs = np.linspace(0, len(rendered_pil) - 1, min(4, len(rendered_pil))).astype(int)
        sample = Image.new("RGB", (rendered_pil[0].width * len(idxs), rendered_pil[0].height))
        for k, idx in enumerate(idxs):
            sample.paste(rendered_pil[idx], (k * rendered_pil[0].width, 0))
        pal = sample.quantize(colors=96, method=Image.Quantize.MEDIANCUT)
        q_frames = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in rendered_pil]
        out_gif.parent.mkdir(parents=True, exist_ok=True)
        q_frames[0].save(
            out_gif,
            save_all=True,
            append_images=q_frames[1:],
            duration=int(round(1000 / max(1, fps // 2))),
            loop=0,
            optimize=True,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Render side-by-side LIBERO-MAX demo MP4 + GIF")
    parser.add_argument("--release-dir", required=True)
    parser.add_argument("--duplex-dir", required=True)
    parser.add_argument("--out-mp4", required=True)
    parser.add_argument("--out-gif", default="")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--title", default="")
    args = parser.parse_args()
    render_pair(
        Path(args.release_dir),
        Path(args.duplex_dir),
        Path(args.out_mp4),
        Path(args.out_gif) if args.out_gif else None,
        fps=args.fps,
        speed=args.speed,
        title=args.title or None,
    )
    print(f"Rendered {args.out_mp4}" + (f" + {args.out_gif}" if args.out_gif else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
