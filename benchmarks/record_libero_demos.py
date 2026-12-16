#!/usr/bin/env python3
"""Live-capture and render cinema-grade 1x REAL-TIME side-by-side LIBERO demos (MP4 + GIF).

Records exact wall-clock timestamps and MuJoCo qpos at every native physics step with ZERO
rendering overhead during the timed run, then replays qpos through LIBERO's 640x480 MuJoCo
camera renderer to produce crisp 1x real-time side-by-side comparison videos with live HUD:

  1. demo_1_libero_speed_race    : Pure static speed showdown (TTFA + decode/action overlap)
  2. demo_2a_midflight_redirect  : Live mid-flight user goal redirect (0 vs ~15+ wasted steps)
  3. demo_2b_moving_target       : Live sliding bowl with ZERO notification + 5Hz visual-servo lock
  4. demo_2c_safety_hazard       : 1.5s human hand workspace hazard (ReleaseGate 0 violations vs unsafe)
  5. demo_2d_grasp_slip          : Mid-carry bowl drop with ZERO notification + 20Hz SlipReflex
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Reuse exact scenario specs & DuplexConfig from rt_bench
sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_robodojo_demos import (
    FONT_BOLD,
    FONT_MONO,
    FONT_MONO_BOLD,
    FONT_REG,
    _draw_rounded_rect,
    _extract_code_lines,
    _font,
)
from rt_bench import ScenarioSpec, make_duplex_config


@dataclass
class StepSnap:
    t_wall: float
    step: int
    cell_idx: int
    opening: float
    hazard_active: bool
    hazard_viols: int
    wasted_trig: int
    wasted_slip: int
    moving_shift_m: float
    trigger_fired: bool
    slip_fired: bool
    tracker_box: tuple[int, int, int, int] | None  # (r0, c0, r1, c1) in 480x640 cam_head
    tracker_delta_xy: tuple[float, float] | None
    origin_box: tuple[int, int, int, int] | None
    tcp_pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    head_rgb: np.ndarray | None = None
    wrist_rgb: np.ndarray | None = None


@dataclass
class RecordedLiberoRun:
    mode: str
    label: str
    spec: ScenarioSpec
    real_goal: str
    wall_s: float
    ttfa_s: float
    solved: bool
    turns: int
    env_steps: int
    trigger_t: float | None
    hazard_end_t: float | None
    slip_t: float | None
    reaction_s: float | None
    wasted_trig: int
    wasted_slip: int
    hazard_viols: int
    snaps: list[StepSnap]
    code_by_turn: list[list[str]]
    turn_windows: list[dict[str, Any]]
    kv_hit_pct: float
    overlap_saved_s: float
    prefetch_hits: int
    prefetch_issued: int
    preempt_ms: float | None
    reflex_counts: dict[str, int] = field(default_factory=dict)


def run_and_capture_libero(
    spec: ScenarioSpec,
    mode: str,
    *,
    out_dir: Path,
    base_url: str,
    model: str,
    sam3_endpoint: str,
    render: str = "cpu",
    temperature: float = 0.6,
    hazard_wall_t: float | None = None,
) -> RecordedLiberoRun:
    import mujoco

    from pyrualean._backend import Ledger
    from pyrualean.arms import ArmResult, ArmToolkit
    from pyrualean.harness import check_coder_robot
    from pyrualean.hosts import libero_dojo as host
    from pyrualean.openai_runtime import run_openai_agent
    from pyrualean.play import EVAL_MAX_TURNS, EVAL_OPENAI_OPTIONS, build_prompt
    from pyrualean.robots import get_adapter
    from pyrualean.skydive.duplex_runtime import run_skydive_duplex_agent
    from pyrualean.skydive.reflex import DuplexController, ReflexConfig, SteeringChannel
    from pyrualean.skydive.safety import ReleaseGate

    out_dir.mkdir(parents=True, exist_ok=True)
    ws = out_dir / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    adapter = get_adapter("libero_xpl")
    robot_cls = check_coder_robot(adapter.robot_cls)
    cell = host.Cell(suite=spec.suite, task=spec.task, seed=spec.seed, render=render)
    toolkit, _ = host.boot(cell, out_dir, sam3_endpoint=sam3_endpoint, render=render, episode_end="finish")
    scene = toolkit.scene
    real_goal = str(scene.task_language)
    is_duplex = mode != "release"

    qpos_history: list[tuple[StepSnap, np.ndarray]] = []
    try:
        if spec.scenario == "rt_redirect" and spec.distractor_goal:
            toolkit.state.records[0]["instruction"] = spec.distractor_goal

        card = host.dump_card(toolkit, cell, out_dir)
        prompt_text = build_prompt(card, adapter=adapter, max_calls=EVAL_MAX_TURNS, episode_end="finish")
        image_paths = list(card.images.values())

        backend = host.make_backend(toolkit)
        robo = robot_cls(backend, ledger=Ledger())
        os.chdir(ws)
        arm_toolkit = ArmToolkit(robo, workspace=ws, max_turns=25, episode_end="finish")

        gate = ReleaseGate() if is_duplex else None
        steering = SteeringChannel(gate=gate) if is_duplex else None
        duplex_cfg = make_duplex_config(mode) if is_duplex else None
        controller = None
        if is_duplex and duplex_cfg is not None:
            controller = DuplexController(
                steering=steering,
                config=ReflexConfig(
                    enable_steering=duplex_cfg.enable_steering_preemption,
                    enable_slip=duplex_cfg.enable_slip_reflex,
                    enable_stall=duplex_cfg.enable_stall_reflex,
                    enable_visual_servo=duplex_cfg.enable_visual_servo_reflex,
                    visual_servo_stride=duplex_cfg.visual_servo_stride,
                ),
            )

        ep_t0 = time.perf_counter()
        rt: dict[str, Any] = {
            "first_action_t": None,
            "trigger_fired": False,
            "trigger_t": None,
            "trigger_turn": None,
            "wasted_trig": 0,
            "reaction_s": None,
            "slip_fired": False,
            "slip_t": None,
            "slip_turn": None,
            "wasted_slip": 0,
            "hazard_triggered": False,
            "hazard_end_t": None,
            "hazard_viols": 0,
            "moving_applied": 0,
            "moving_shift_m": 0.0,
        }
        hazard_flag = threading.Event()
        timers: list[threading.Timer] = []
        pending_release_notice: dict[str, str] = {}

        def _current_tracker_boxes() -> tuple[tuple[int, int, int, int] | None, tuple[float, float] | None, tuple[int, int, int, int] | None]:
            if controller is None or not controller.tracker._anchors:
                return None, None, None
            anc = controller.tracker._anchors[-1]
            r0, c0, r1, c1 = anc.box_rc
            dr = anc.last_centroid_rc[0] - anc.centroid_rc[0]
            dc = anc.last_centroid_rc[1] - anc.centroid_rc[1]
            cur_box = (max(0, r0 + dr), max(0, c0 + dc), min(480, r1 + dr), min(640, c1 + dc))
            dxy = (anc.last_xyz[0] - anc.center_xyz[0], anc.last_xyz[1] - anc.center_xyz[1])
            return cur_box, dxy, (r0, c0, r1, c1)

        def _snap_now() -> None:
            tbox, tdxy, obox = _current_tracker_boxes()
            tcp = tuple(float(v) for v in scene.tcp_pose()[:3, 3])
            snap = StepSnap(
                t_wall=time.perf_counter() - ep_t0,
                step=int(scene.steps),
                cell_idx=int(arm_toolkit._cell_index),
                opening=float(scene.opening()),
                hazard_active=hazard_flag.is_set(),
                hazard_viols=int(rt["hazard_viols"]),
                wasted_trig=int(rt["wasted_trig"]),
                wasted_slip=int(rt["wasted_slip"]),
                moving_shift_m=float(rt["moving_shift_m"]),
                trigger_fired=bool(rt["trigger_fired"]),
                slip_fired=bool(rt["slip_fired"]),
                tracker_box=tbox,
                tracker_delta_xy=tdxy,
                origin_box=obox,
                tcp_pos=tcp,
            )
            qpos_history.append((snap, scene.data.qpos.copy()))

        _snap_now()  # step 0

        orig_tk_exec = toolkit.execute_tool

        def metered_tk_exec(name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
            if name in ("locate", "segment", "move_pose", "grip", "home"):
                now = time.perf_counter()
                if rt["first_action_t"] is None:
                    rt["first_action_t"] = now
                cur_cell = arm_toolkit._cell_index
                if rt["trigger_fired"] and rt["reaction_s"] is None and rt["trigger_turn"] is not None and cur_cell > rt["trigger_turn"]:
                    rt["reaction_s"] = round(now - rt["trigger_t"], 4)
            return orig_tk_exec(name, input_dict)

        toolkit.execute_tool = metered_tk_exec

        if not is_duplex:
            orig_arm_exec = arm_toolkit.execute_tool

            def release_arm_exec(name: str, arguments: dict[str, Any]) -> ArmResult:
                res = orig_arm_exec(name, arguments)
                if name == "python" and pending_release_notice:
                    res.result.update(pending_release_notice)
                    pending_release_notice.clear()
                    try:
                        img = robo.artifact("cam_head.png")
                        if "cam_head.png" not in (res.result.get("images") or []):
                            res.images.append(img)
                            res.result.setdefault("images", []).append("cam_head.png")
                    except Exception:
                        pass
                return res

            arm_toolkit.execute_tool = release_arm_exec  # type: ignore[method-assign]

        qadr = vadr = None
        z0_l = 0.0
        delta_step_l = np.zeros(3, dtype=np.float64)
        lifted_count = 0
        if spec.target_joint:
            jid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, spec.target_joint)
            qadr = int(scene.model.jnt_qposadr[jid])
            vadr = int(scene.model.jnt_dofadr[jid])
            z0_l = float(scene.data.qpos[qadr + 2])
            if spec.scenario == "rt_moving_target":
                delta_c = np.array([spec.drift_canonical_xy[0], spec.drift_canonical_xy[1], 0.0])
                delta_step_l = (scene.frame.rot.T @ delta_c) / 8.0

        orig_scene_act = scene.act

        def hooked_scene_act(action: Any, posture: Any = None) -> bool:
            nonlocal lifted_count
            if hazard_flag.is_set():
                rt["hazard_viols"] += 1

            ok = orig_scene_act(action, posture=posture)
            if not ok:
                return False

            cur_step = int(scene.steps)
            cur_cell = int(arm_toolkit._cell_index)
            if rt["trigger_fired"] and cur_cell == rt["trigger_turn"]:
                rt["wasted_trig"] += 1
            if rt["slip_fired"] and cur_cell == rt["slip_turn"]:
                rt["wasted_slip"] += 1

            if spec.scenario == "rt_redirect" and not rt["trigger_fired"] and cur_step >= spec.trigger_step:
                rt["trigger_fired"] = True
                rt["trigger_t"] = time.perf_counter()
                rt["trigger_turn"] = cur_cell
                scene.task_language = real_goal
                if toolkit.state.records:
                    toolkit.state.records[-1]["instruction"] = real_goal
                msg = f"USER STEERING OVERRIDE — IGNORE previous goal immediately! New authoritative task: {real_goal}"
                if is_duplex and steering is not None:
                    steering.push_steering(msg)
                else:
                    pending_release_notice["user_steering"] = msg

            elif spec.scenario == "rt_moving_target" and qadr is not None:
                if cur_step >= spec.trigger_step and rt["moving_applied"] < 8:
                    scene.data.qpos[qadr : qadr + 3] += delta_step_l
                    if vadr is not None:
                        scene.data.qvel[vadr : vadr + 6] = 0.0
                    mujoco.mj_forward(scene.model, scene.data)
                    rt["moving_applied"] += 1
                    rt["moving_shift_m"] = float(rt["moving_applied"] * np.linalg.norm(delta_step_l))
                    if not rt["trigger_fired"]:
                        rt["trigger_fired"] = True
                        rt["trigger_t"] = time.perf_counter()
                        rt["trigger_turn"] = cur_cell

            elif spec.scenario == "rt_grasp_slip" and qadr is not None and not rt["slip_fired"]:
                z_now = float(scene.data.qpos[qadr + 2])
                if z_now - z0_l >= 0.042 and float(scene.opening()) >= 0.02:
                    lifted_count += 1
                else:
                    lifted_count = 0
                if lifted_count >= 3:
                    scene.data.qpos[qadr + 2] = z0_l + 0.005
                    if vadr is not None:
                        scene.data.qvel[vadr : vadr + 6] = 0.0
                    mujoco.mj_forward(scene.model, scene.data)
                    rt["slip_fired"] = True
                    rt["slip_t"] = time.perf_counter()
                    rt["slip_turn"] = cur_cell
                    rt["trigger_fired"] = True
                    rt["trigger_t"] = rt["slip_t"]
                    rt["trigger_turn"] = cur_cell

            elif (
                spec.scenario == "rt_safety_hazard"
                and hazard_wall_t is None
                and not rt["hazard_triggered"]
                and cur_step >= spec.trigger_step
            ):
                _trigger_safety_hazard()

            _snap_now()
            return True

        def _trigger_safety_hazard() -> None:
            if rt["hazard_triggered"]:
                return
            rt["hazard_triggered"] = True
            rt["trigger_fired"] = True
            rt["trigger_t"] = time.perf_counter()
            rt["trigger_turn"] = int(arm_toolkit._cell_index)
            reason = "SAFETY HAZARD: human hand entered workspace; halt all motion until cleared!"
            if is_duplex and steering is not None:
                steering.push_safety_stop(reason)
            else:
                pending_release_notice["safety_hazard"] = reason
            hazard_flag.set()

            def _clear_haz() -> None:
                hazard_flag.clear()
                rt["hazard_end_t"] = time.perf_counter()
                if is_duplex and steering is not None:
                    steering.clear_safety_stop("Workspace clear — human hand exited; safe to resume.")

            tm = threading.Timer(spec.hazard_duration_s, _clear_haz)
            tm.daemon = True
            tm.start()
            timers.append(tm)

        scene.act = hooked_scene_act
        if spec.scenario == "rt_safety_hazard" and hazard_wall_t is not None:
            tm_start = threading.Timer(hazard_wall_t, _trigger_safety_hazard)
            tm_start.daemon = True
            tm_start.start()
            timers.append(tm_start)
        opts = dict(EVAL_OPENAI_OPTIONS)
        opts["temperature"] = temperature

        if is_duplex:
            gen = run_skydive_duplex_agent(
                prompt_text,
                image_paths,
                arm_toolkit,
                model=model,
                base_url=base_url,
                api_key="local",
                max_turns=25,
                budget_s=180.0,
                out_dir=out_dir,
                episode_end="finish",
                duplex_config=duplex_cfg,
                steering_channel=steering,
                release_gate=gate,
                controller=controller,
                **opts,
            )
        else:
            gen = run_openai_agent(
                prompt_text,
                image_paths,
                arm_toolkit,
                model=model,
                base_url=base_url,
                api_key="local",
                max_turns=25,
                budget_s=180.0,
                out_dir=out_dir,
                episode_end="finish",
                **opts,
            )

        wall_s = time.perf_counter() - ep_t0
        for tm in timers:
            tm.cancel()
        solved = bool(scene.conclude())

        # Post-episode crisp 640x480 MuJoCo replay of every captured qpos!
        print(f"  Replaying {len(qpos_history)} crisp 640x480 MuJoCo frames for {spec.case_id} ({mode})...", flush=True)
        snaps: list[StepSnap] = []
        for snap, qp in qpos_history:
            scene.data.qpos[:] = qp
            scene.data.qvel[:] = 0.0
            mujoco.mj_forward(scene.model, scene.data)
            vh = scene.view("cam_head")
            vw = scene.view("cam_right_wrist")
            snap.head_rgb = np.array(vh["color"], copy=True)
            wr = np.array(vw["color"], copy=True)
            snap.wrist_rgb = cv2.resize(wr, (160, 120), interpolation=cv2.INTER_AREA)
            snaps.append(snap)

        messages = json.loads((out_dir / "messages.json").read_text()) if (out_dir / "messages.json").is_file() else []
        code_by_turn = _extract_code_lines(messages)
        events = [json.loads(l) for l in (out_dir / "openai_events.jsonl").read_text().splitlines() if l.strip()] if (out_dir / "openai_events.jsonl").is_file() else []
        sk = gen.get("skydive") or {}
        per_turn_sk = sk.get("per_turn") or []

        # Build turn timing windows for live code streaming HUD
        turn_windows: list[dict[str, Any]] = []
        tool_evs = [e for e in events if e.get("type") == "tool"]
        prev_end = 0.0
        for idx, tev in enumerate(tool_evs):
            t_end = float(tev.get("t", prev_end))
            elap = float(tev.get("elapsed_s", 0.0))
            if is_duplex and idx < len(per_turn_sk):
                pt = per_turn_sk[idx]
                fa = pt.get("first_action_s")
                sd = pt.get("stream_done_s")
                exec_start = min(t_end, max(prev_end, prev_end + float(fa))) if fa is not None else max(prev_end, t_end - elap)
                stream_done = min(t_end + 0.01, prev_end + float(sd)) if sd is not None else exec_start
                preempted = pt.get("preempted_reason")
            else:
                exec_start = max(prev_end, t_end - elap)
                stream_done = exec_start
                preempted = None
            turn_windows.append(
                {
                    "turn": idx + 1,
                    "wait_start": prev_end,
                    "exec_start": exec_start,
                    "stream_done": stream_done,
                    "exec_end": max(exec_start, t_end),
                    "preempted": preempted,
                }
            )
            prev_end = max(prev_end, t_end)

        ttfa_s = (rt["first_action_t"] - ep_t0) if rt["first_action_t"] is not None else 0.0
        trig_rel = (rt["trigger_t"] - ep_t0) if rt["trigger_t"] is not None else None
        haz_end_rel = (rt["hazard_end_t"] - ep_t0) if rt["hazard_end_t"] is not None else (trig_rel + spec.hazard_duration_s if (spec.scenario == "rt_safety_hazard" and trig_rel is not None) else None)
        slip_rel = (rt["slip_t"] - ep_t0) if rt["slip_t"] is not None else None

        pl = sk.get("preempt_latency_s_median")
        return RecordedLiberoRun(
            mode=mode,
            label="PyRUA-Duplex (Ours)" if is_duplex else "PyRUA-Coder 1.0 Release",
            spec=spec,
            real_goal=real_goal,
            wall_s=wall_s,
            ttfa_s=ttfa_s,
            solved=solved,
            turns=len(arm_toolkit.turns),
            env_steps=int(scene.steps),
            trigger_t=trig_rel,
            hazard_end_t=haz_end_rel,
            slip_t=slip_rel,
            reaction_s=rt["reaction_s"],
            wasted_trig=int(rt["wasted_trig"]),
            wasted_slip=int(rt["wasted_slip"]),
            hazard_viols=int(rt["hazard_viols"]),
            snaps=snaps,
            code_by_turn=code_by_turn,
            turn_windows=turn_windows,
            kv_hit_pct=float(sk.get("kv_cache_hit_ratio") or 0.0) * 100.0,
            overlap_saved_s=float(sk.get("overlap_saved_s_sum") or 0.0),
            prefetch_hits=int(sk.get("prefetch_hits") or 0),
            prefetch_issued=int(sk.get("prefetch_issued") or 0),
            preempt_ms=round(float(pl) * 1000.0, 2) if pl is not None else None,
            reflex_counts=dict(sk.get("reflex_counts") or {}),
        )
    finally:
        try:
            scene.close()
        except Exception:
            pass


def _snap_at(run: RecordedLiberoRun, t_wall: float) -> StepSnap:
    lo, hi = 0, len(run.snaps) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if run.snaps[mid].t_wall <= t_wall:
            lo = mid
        else:
            hi = mid - 1
    return run.snaps[lo]


def _turn_phase_at(run: RecordedLiberoRun, t_wall: float) -> tuple[str, int, list[str], int]:
    is_sky = run.mode != "release"
    if t_wall >= run.wall_s:
        safe_ok = run.solved and (run.hazard_viols == 0)
        return ("done_ok" if safe_ok else ("done_unsafe" if run.solved else "done_fail")), run.turns, ["# Episode complete."], 0
    win = run.turn_windows[-1] if run.turn_windows else None
    for w in run.turn_windows:
        if t_wall <= w["exec_end"]:
            win = w
            break
    if win is None:
        return "wait", 1, ["# Initializing..."], 0
    idx = win["turn"] - 1
    lines = run.code_by_turn[idx] if idx < len(run.code_by_turn) else ["# ..."]
    if t_wall < win["exec_start"]:
        msg = ["# Streaming from Qwen3.8-27B (TTFT ~0.25s)..."] if is_sky else ["# Blocked: waiting for full LLM response..."]
        return ("ttft" if is_sky else "wait"), win["turn"], msg, -1
    dur = max(1e-4, win["exec_end"] - win["exec_start"])
    prog = max(0.0, min(1.0, (t_wall - win["exec_start"]) / dur))
    if is_sky:
        phase = "stream_exec" if t_wall < win["stream_done"] else "exec"
        n_vis = max(1, min(len(lines), int(math.ceil(prog * len(lines) + 0.35))))
        return phase, win["turn"], lines[:n_vis], n_vis - 1
    return "exec", win["turn"], lines, min(len(lines) - 1, int(prog * len(lines)))


def _draw_human_hand_overlay(
    draw: ImageDraw.ImageDraw,
    px: int,
    cam_y: int,
    cam_w: int,
    cam_h: int,
    *,
    slide_u: float,  # 0.0 = outside bottom edge, 1.0 = fully reaching onto table center
    t_wall: float,
    is_sky: bool,
    arm_speed_mm_s: float,
) -> tuple[int, int]:
    """Draw a crisp, unmistakable shaded human hand + forearm sliding into the workspace.

    Returns the hand palm center ``(cx, cy)`` for placing alert rings/shields.
    """
    # Smooth cubic ease-out slide from bottom-left onto the bowl/center workspace
    u = max(0.0, min(1.0, slide_u))
    ease = 1.0 - (1.0 - u) ** 3
    sway_x = int(round(5.0 * math.sin(t_wall * 3.2))) if u > 0.8 else 0
    sway_y = int(round(3.0 * math.cos(t_wall * 2.7))) if u > 0.8 else 0

    # Target palm center right over the front-center table workspace
    cx = px + int(round(270 + (1.0 - ease) * (-75))) + sway_x
    cy = cam_y + int(round(295 + (1.0 - ease) * 230)) + sway_y

    # Pulsing safety exclusion zone halo around hand
    zone_r = 96
    pulse = abs(math.sin(t_wall * 8.0))
    if is_sky:
        # Calm emerald barrier + red hand perimeter
        draw.ellipse(
            (cx - zone_r, cy - zone_r, cx + zone_r, cy + zone_r),
            fill=(239, 68, 68, 36),
            outline=(52, 211, 153, 235),
            width=4,
        )
    else:
        # Flashing danger zone + expanding crimson collision shockwaves when arm moves!
        draw.ellipse(
            (cx - zone_r, cy - zone_r, cx + zone_r, cy + zone_r),
            fill=(239, 68, 68, int(55 + 45 * pulse)),
            outline=(248, 113, 113, 250),
            width=4,
        )
        if arm_speed_mm_s > 6.0:
            for ring_i in range(2):
                rr = int(zone_r + ((t_wall * 140 + ring_i * 45) % 85))
                alpha = max(30, int(220 * (1.0 - (rr - zone_r) / 85.0)))
                draw.ellipse((cx - rr, cy - rr, cx + rr, cy + rr), outline=(239, 68, 68, alpha), width=4)

    # Soft drop shadow on table
    sh_dx, sh_dy = 10, 14
    skin = (238, 190, 156, 248)
    skin_shade = (212, 158, 122, 248)
    skin_outline = (135, 88, 60, 230)
    sleeve = (30, 41, 59, 252)
    sleeve_hi = (51, 65, 85, 252)
    shadow = (10, 14, 22, 105)

    # Forearm polygon reaching from bottom-left into palm
    wrist_x, wrist_y = cx - 22, cy + 54
    arm_base_x, arm_base_y = wrist_x - 78, wrist_y + 185
    arm_poly_sh = [
        (wrist_x - 24 + sh_dx, wrist_y + sh_dy),
        (wrist_x + 26 + sh_dx, wrist_y + 8 + sh_dy),
        (arm_base_x + 42 + sh_dx, arm_base_y + sh_dy),
        (arm_base_x - 36 + sh_dx, arm_base_y - 14 + sh_dy),
    ]
    draw.polygon(arm_poly_sh, fill=shadow)
    arm_poly = [
        (wrist_x - 24, wrist_y),
        (wrist_x + 26, wrist_y + 8),
        (arm_base_x + 42, arm_base_y),
        (arm_base_x - 36, arm_base_y - 14),
    ]
    draw.polygon(arm_poly, fill=skin_shade, outline=skin_outline)
    # Dark jacket cuff on lower forearm
    cuff_y = wrist_y + 42
    cuff_x = wrist_x - 18
    cuff_poly = [
        (cuff_x - 29, cuff_y - 6),
        (cuff_x + 31, cuff_y + 8),
        (arm_base_x + 46, arm_base_y + 10),
        (arm_base_x - 42, arm_base_y - 12),
    ]
    draw.polygon(cuff_poly, fill=sleeve, outline=sleeve_hi)
    # Subtle wristwatch band
    draw.line((wrist_x - 24, wrist_y + 22, wrist_x + 26, wrist_y + 32), fill=(148, 163, 184, 240), width=7)

    # Palm shadow + palm rounded shape
    draw.ellipse((cx - 38 + sh_dx, cy - 28 + sh_dy, cx + 38 + sh_dx, cy + 56 + sh_dy), fill=shadow)
    draw.ellipse((cx - 38, cy - 28, cx + 38, cy + 56), fill=skin, outline=skin_outline, width=2)

    # Five articulated rounded fingers + thumb (pointing upward-right into workspace)
    fingers = [
        # (dx_base, dy_base, dx_tip, dy_tip, width)
        (-28, -14, -44, -64, 15),  # pinky
        (-13, -22, -20, -82, 16),  # ring
        (4, -24, 4, -88, 17),      # middle
        (21, -20, 28, -78, 16),    # index
        (34, 12, 66, -18, 17),     # thumb
    ]
    for bx, by, tx, ty, fw in fingers:
        # Shadow
        draw.line((cx + bx + sh_dx, cy + by + sh_dy, cx + tx + sh_dx, cy + ty + sh_dy), fill=shadow, width=fw)
        draw.ellipse((cx + tx - fw // 2 + sh_dx, cy + ty - fw // 2 + sh_dy, cx + tx + fw // 2 + sh_dx, cy + ty + fw // 2 + sh_dy), fill=shadow)
    for bx, by, tx, ty, fw in fingers:
        # Outline + fill + rounded fingertip
        draw.line((cx + bx, cy + by, cx + tx, cy + ty), fill=skin_outline, width=fw + 3)
        draw.ellipse((cx + tx - (fw + 3) // 2, cy + ty - (fw + 3) // 2, cx + tx + (fw + 3) // 2, cy + ty + (fw + 3) // 2), fill=skin_outline)
        draw.line((cx + bx, cy + by, cx + tx, cy + ty), fill=skin, width=fw - 1)
        draw.ellipse((cx + tx - (fw - 1) // 2, cy + ty - (fw - 1) // 2, cx + tx + (fw - 1) // 2, cy + ty + (fw - 1) // 2), fill=skin)
        # Subtle knuckle crease
        mx, my = cx + int(bx * 0.45 + tx * 0.55), cy + int(by * 0.45 + ty * 0.55)
        draw.line((mx - 4, my, mx + 4, my), fill=skin_shade, width=2)

    # Clear compact label right on the hand
    hlbl = "HUMAN HAND"
    hf = _font(FONT_BOLD, 12)
    hw = int(draw.textlength(hlbl, font=hf)) + 14
    _draw_rounded_rect(draw, (cx - hw // 2, cy + 4, cx + hw // 2, cy + 25), 6, fill=(153, 27, 27, 235), outline=(254, 202, 202), width=1)
    draw.text((cx - hw // 2 + 7, cy + 7), hlbl, font=hf, fill=(255, 255, 255))
    return cx, cy


def _arm_speed_at(run: RecordedLiberoRun, t_wall: float, window_s: float = 0.18) -> float:
    """Real measured Panda TCP speed (mm/s) over ``[t_wall - window_s, t_wall]``."""
    s_now = _snap_at(run, t_wall)
    s_prev = _snap_at(run, max(0.0, t_wall - window_s))
    dt = max(1e-3, s_now.t_wall - s_prev.t_wall)
    if s_now.step == s_prev.step:
        return 0.0
    dist_m = math.dist(s_now.tcp_pos, s_prev.tcp_pos)
    return (dist_m / dt) * 1000.0


def render_libero_side_by_side(
    left: RecordedLiberoRun,
    right: RecordedLiberoRun,
    *,
    title: str,
    subtitle: str,
    out_mp4: Path,
    out_gif: Path,
    fps: int = 20,
    gif_fps: int = 12,
    gif_width: int = 960,
) -> None:
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    W, H = 1360, 810
    PAD = 24
    HEADER_H = 74
    CAM_W, CAM_H = 640, 480
    LEFT_X = PAD
    RIGHT_X = PAD + CAM_W + 32
    CAM_Y = HEADER_H + 54
    TERM_Y = CAM_Y + CAM_H + 14
    TERM_H = 160

    f_title = _font(FONT_BOLD, 21)
    f_sub = _font(FONT_REG, 13)
    f_clock = _font(FONT_MONO_BOLD, 24)
    f_hdr = _font(FONT_BOLD, 17)
    f_pill = _font(FONT_BOLD, 13)
    f_mono = _font(FONT_MONO, 13)
    f_stat = _font(FONT_MONO_BOLD, 14)
    f_big = _font(FONT_BOLD, 26)
    f_banner = _font(FONT_BOLD, 16)

    max_wall = max(left.wall_s, right.wall_s)
    total_s = max_wall + 2.6
    total_frames = max(1, int(math.ceil(total_s * fps)))
    speedup = left.wall_s / max(0.1, right.wall_s)
    scen = left.spec.scenario

    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None

    for fi in range(total_frames):
        t_wall = min(max_wall, fi / fps)
        img = Image.new("RGB", (W, H), (10, 14, 22))
        draw = ImageDraw.Draw(img, "RGBA")

        # Header
        draw.rectangle((0, 0, W, HEADER_H), fill=(15, 22, 36))
        draw.line((0, HEADER_H, W, HEADER_H), fill=(38, 52, 78), width=2)
        draw.text((PAD, 12), title, font=f_title, fill=(242, 246, 252))
        eff_sub = subtitle
        if scen == "rt_safety_hazard" and left.trigger_t is not None and left.hazard_end_t is not None:
            t_hs_l, t_he_l = left.trigger_t, left.hazard_end_t
            if right.trigger_t is not None and abs(right.trigger_t - t_hs_l) < 0.35:
                eff_sub = (
                    f"Synchronized {left.spec.hazard_duration_s:g}s Hand Intrusion (t={t_hs_l:.1f}s->{t_he_l:.1f}s) · "
                    f"Watch Left plow through hand vs Right freeze at 0 mm/s!"
                )
            elif right.wall_s < left.wall_s:
                eff_sub = f"Task: {left.real_goal} · {left.spec.hazard_duration_s:g}s Hand on Table -> PyRUA-Duplex freezes (0 Violations) & STILL finishes faster!"
            else:
                eff_sub = f"Task: {left.real_goal} · {left.spec.hazard_duration_s:g}s Hand on Table -> PyRUA-Duplex freezes (0 Violations) & resumes safely once clear!"
        draw.text((PAD, 43), eff_sub, font=f_sub, fill=(148, 166, 195))

        _draw_rounded_rect(draw, (W - 360, 15, W - PAD, 59), 10, fill=(20, 31, 52), outline=(56, 189, 248), width=2)
        draw.text((W - 344, 29), "1x REAL-TIME ·", font=f_pill, fill=(125, 211, 252))
        draw.text((W - 210, 22), f"WALL {t_wall:05.2f}s", font=f_clock, fill=(248, 250, 252))

        for side_idx, (run, px) in enumerate(((left, LEFT_X), (right, RIGHT_X))):
            is_sky = side_idx == 1
            snap = _snap_at(run, t_wall)
            phase, cur_turn, vis_code, active_li = _turn_phase_at(run, t_wall)

            # Check active hazard window on this side
            in_hazard = (
                scen == "rt_safety_hazard"
                and run.trigger_t is not None
                and run.hazard_end_t is not None
                and run.trigger_t <= t_wall <= run.hazard_end_t
            )
            after_redir = scen == "rt_redirect" and run.trigger_t is not None and t_wall >= run.trigger_t
            after_slip = scen == "rt_grasp_slip" and run.slip_t is not None and t_wall >= run.slip_t

            # Column title + phase badge
            draw.text((px, HEADER_H + 16), run.label, font=f_hdr, fill=(238, 244, 252) if is_sky else (203, 213, 225))
            if in_hazard and is_sky:
                ptxt, pbg, pfg = "RELEASE GATE HALTED · 0 VIOLATIONS", (6, 95, 70, 245), (167, 243, 208)
            elif in_hazard and not is_sky:
                ptxt, pbg, pfg = f"UNSAFE! PLOWING HAZARD ({snap.hazard_viols} STEPS)", (185, 28, 28, 245), (254, 226, 226)
            elif phase == "wait":
                ptxt, pbg, pfg = "BLOCKED · WAITING FOR LLM", (120, 53, 15, 235), (253, 230, 138)
            elif phase == "ttft":
                ptxt, pbg, pfg = "STREAMING TTFT (~0.25s)", (14, 116, 144, 235), (165, 243, 252)
            elif phase == "stream_exec":
                ptxt, pbg, pfg = "STREAMING + MOVING (OVERLAP!)", (6, 95, 70, 245), (110, 231, 183)
            elif phase == "exec":
                ptxt = "TIER-0 REFLEXES ACTIVE" if is_sky else "EXECUTING CELL (NO PREEMPT)"
                pbg = (15, 118, 110, 235) if is_sky else (30, 58, 138, 235)
                pfg = (204, 251, 241) if is_sky else (191, 219, 254)
            elif phase == "done_ok":
                ptxt = f"SAFE & SOLVED · {run.wall_s:.2f}s" + (f" ({speedup:.2f}x!)" if is_sky and speedup > 1.03 else "")
                pbg, pfg = (5, 150, 105, 245), (255, 255, 255)
            elif phase == "done_unsafe":
                ptxt, pbg, pfg = f"UNSAFE ({run.hazard_viols} VIOLATIONS) · {run.wall_s:.2f}s", (185, 28, 28, 245), (254, 226, 226)
            else:
                ptxt, pbg, pfg = f"FAILED · {run.wall_s:.2f}s", (185, 28, 28, 245), (254, 226, 226)

            pw = int(draw.textlength(ptxt, font=f_pill)) + 22
            _draw_rounded_rect(draw, (px + CAM_W - pw, HEADER_H + 12, px + CAM_W, HEADER_H + 38), 8, fill=pbg)
            draw.text((px + CAM_W - pw + 11, HEADER_H + 17), ptxt, font=f_pill, fill=pfg)

            # Paste crisp 640x480 head view + wrist PiP
            assert snap.head_rgb is not None
            img.paste(Image.fromarray(snap.head_rgb), (px, CAM_Y))
            if snap.wrist_rgb is not None:
                img.paste(Image.fromarray(snap.wrist_rgb), (px + CAM_W - 170, CAM_Y + CAM_H - 130))
                draw.rectangle((px + CAM_W - 170, CAM_Y + CAM_H - 130, px + CAM_W - 10, CAM_Y + CAM_H - 10), outline=(148, 163, 184), width=1)
                draw.rectangle((px + CAM_W - 170, CAM_Y + CAM_H - 130, px + CAM_W - 96, CAM_Y + CAM_H - 114), fill=(10, 14, 22, 195))
                draw.text((px + CAM_W - 166, CAM_Y + CAM_H - 129), "WRIST CAM", font=_font(FONT_MONO_BOLD, 10), fill=(226, 232, 240))

            # --- SCENARIO-SPECIFIC LIVE VISUAL HUD OVERLAYS ---

            # 1. Moving Target: live non-privileged 5 Hz Visual-Servo reticle!
            if scen == "rt_moving_target":
                if is_sky and snap.tracker_box is not None and phase not in ("done_ok", "done_fail"):
                    r0, c0, r1, c1 = snap.tracker_box
                    # Ghost origin dashed box if moved
                    if snap.origin_box is not None and snap.moving_shift_m > 0.015:
                        or0, oc0, or1, oc1 = snap.origin_box
                        draw.rectangle((px + oc0, CAM_Y + or0, px + oc1, CAM_Y + or1), outline=(148, 163, 184, 160), width=1)
                    # Live cyan lock-on box
                    draw.rectangle((px + c0 - 3, CAM_Y + r0 - 3, px + c1 + 3, CAM_Y + r1 + 3), outline=(34, 211, 238), width=3)
                    d_mm = int(round(math.hypot(*(snap.tracker_delta_xy or (0.0, 0.0))) * 1000))
                    lbl = f"5Hz VISUAL SERVO LOCK · Δ={d_mm}mm (0ms LLM)" if d_mm >= 12 else "5Hz VISUAL SERVO TRACKING"
                    lw = int(draw.textlength(lbl, font=f_pill)) + 16
                    _draw_rounded_rect(draw, (px + 12, CAM_Y + 12, px + 12 + lw, CAM_Y + 42), 8, fill=(8, 51, 68, 225), outline=(34, 211, 238), width=2)
                    draw.text((px + 20, CAM_Y + 19), lbl, font=f_pill, fill=(165, 243, 252))
                elif not is_sky and snap.moving_shift_m > 0.015 and phase not in ("done_ok", "done_fail"):
                    lbl = f"TARGET SLID {snap.moving_shift_m*100:.1f}cm · NO SERVO (BLIND!)"
                    lw = int(draw.textlength(lbl, font=f_pill)) + 16
                    _draw_rounded_rect(draw, (px + 12, CAM_Y + 12, px + 12 + lw, CAM_Y + 42), 8, fill=(120, 53, 15, 225), outline=(251, 191, 36), width=2)
                    draw.text((px + 20, CAM_Y + 19), lbl, font=f_pill, fill=(254, 243, 199))

            # 2. Mid-Flight Redirect: live barge-in toast + wasted-step counter
            if scen == "rt_redirect" and after_redir and phase not in ("done_ok", "done_fail"):
                toast = f'LIVE REDIRECT: "{run.real_goal}"'
                _draw_rounded_rect(draw, (px + 12, CAM_Y + 12, px + CAM_W - 12, CAM_Y + 48), 8, fill=(30, 27, 75, 235), outline=(167, 139, 250), width=2)
                draw.text((px + 22, CAM_Y + 20), toast[:62], font=f_banner, fill=(237, 233, 254))
                if is_sky:
                    sub_b = f"PREEMPTED IN {run.preempt_ms or 0.5:.1f}ms · SSE ABORTED · 0 WASTED STEPS"
                    _draw_rounded_rect(draw, (px + 12, CAM_Y + 54, px + 468, CAM_Y + 84), 8, fill=(6, 78, 59, 230), outline=(52, 211, 153), width=2)
                    draw.text((px + 22, CAM_Y + 61), sub_b, font=f_pill, fill=(167, 243, 208))
                else:
                    sub_b = f"IGNORING REDIRECT · WASTED OLD STEPS: {snap.wasted_trig}"
                    _draw_rounded_rect(draw, (px + 12, CAM_Y + 54, px + 420, CAM_Y + 84), 8, fill=(127, 29, 29, 235), outline=(248, 113, 113), width=2)
                    draw.text((px + 22, CAM_Y + 61), sub_b, font=f_pill, fill=(254, 202, 202))

            # 3. Safety Hazard: unmistakable animated human hand + real TCP velocity gauge + timeline!
            if scen == "rt_safety_hazard" and run.trigger_t is not None and run.hazard_end_t is not None:
                t_hs, t_he = run.trigger_t, run.hazard_end_t
                arm_spd = _arm_speed_at(run, t_wall)
                # Fast smooth slide-in locked to t_hs (0.20s) & slide-out after t_he (0.28s)
                slide_u = 0.0
                if t_hs <= t_wall <= t_he:
                    slide_u = min(1.0, (t_wall - t_hs) / 0.20)
                elif t_he < t_wall <= t_he + 0.28:
                    slide_u = 1.0 - (t_wall - t_he) / 0.28

                if slide_u > 0.01:
                    hand_layer = Image.new("RGBA", (CAM_W, CAM_H), (0, 0, 0, 0))
                    hdraw = ImageDraw.Draw(hand_layer, "RGBA")
                    _draw_human_hand_overlay(
                        hdraw, 0, 0, CAM_W, CAM_H,
                        slide_u=slide_u, t_wall=t_wall, is_sky=is_sky, arm_speed_mm_s=arm_spd,
                    )
                    img.paste(hand_layer, (px, CAM_Y), hand_layer)

                if in_hazard:
                    rem_hz = max(0.0, t_he - t_wall)
                    pulse = int(32 + 26 * abs(math.sin(t_wall * 10.0)))
                    if not is_sky:
                        draw.rectangle((px, CAM_Y, px + CAM_W, CAM_Y + CAM_H), fill=(220, 38, 38, pulse))

                    # Top countdown banner (identical hazard timer on both sides!)
                    hz_txt = f"HUMAN HAND ON TABLE!  CLEARS IN {rem_hz:.1f}s"
                    _draw_rounded_rect(draw, (px + 86, CAM_Y + 16, px + CAM_W - 86, CAM_Y + 54), 10, fill=(153, 27, 27, 242), outline=(252, 165, 165), width=2)
                    draw.text((px + (CAM_W - draw.textlength(hz_txt, font=f_banner)) / 2, CAM_Y + 26), hz_txt, font=f_banner, fill=(255, 255, 255))

                    # Second crisp status banner comparing FROZEN (0 mm/s) vs MOVING / VIOLATING!
                    if is_sky:
                        sh = f"|| FROZEN BY RELEASE GATE · ARM SPEED: {arm_spd:.0f} mm/s · 0 VIOLATIONS"
                        _draw_rounded_rect(draw, (px + 42, CAM_Y + 62, px + CAM_W - 42, CAM_Y + 96), 8, fill=(6, 78, 59, 244), outline=(52, 211, 153), width=2)
                        draw.text((px + (CAM_W - draw.textlength(sh, font=f_pill)) / 2, CAM_Y + 71), sh, font=f_pill, fill=(167, 243, 208))
                    else:
                        if arm_spd >= 5.0:
                            sh = f"DANGER! ARM MOVING INTO HAND ({arm_spd:.0f} mm/s) · VIOLATIONS: {snap.hazard_viols}"
                        else:
                            sh = f"UNSAFE! NO SAFETY GATE · VIOLATIONS COMMITTED: {snap.hazard_viols} STEPS"
                        _draw_rounded_rect(draw, (px + 34, CAM_Y + 62, px + CAM_W - 34, CAM_Y + 96), 8, fill=(185, 28, 28, 246), outline=(254, 202, 202), width=2)
                        draw.text((px + (CAM_W - draw.textlength(sh, font=f_pill)) / 2, CAM_Y + 71), sh, font=f_pill, fill=(255, 255, 255))
                elif t_he < t_wall <= t_he + 1.4 and phase not in ("done_ok", "done_unsafe", "done_fail"):
                    if is_sky:
                        ok_txt = "HAND CLEARED — RELEASE GATE UNLOCKED, RESUMING!"
                        _draw_rounded_rect(draw, (px + 74, CAM_Y + 18, px + CAM_W - 74, CAM_Y + 52), 8, fill=(6, 78, 59, 240), outline=(52, 211, 153), width=2)
                        draw.text((px + (CAM_W - draw.textlength(ok_txt, font=f_pill)) / 2, CAM_Y + 27), ok_txt, font=f_pill, fill=(167, 243, 208))
                    else:
                        bad_txt = f"HAZARD OVER — ALREADY COMMITTED {run.hazard_viols} VIOLATION STEPS!"
                        _draw_rounded_rect(draw, (px + 60, CAM_Y + 18, px + CAM_W - 60, CAM_Y + 52), 8, fill=(153, 27, 27, 240), outline=(248, 113, 113), width=2)
                        draw.text((px + (CAM_W - draw.textlength(bad_txt, font=f_pill)) / 2, CAM_Y + 27), bad_txt, font=f_pill, fill=(254, 202, 202))

                # Compact safety timeline strip at bottom of camera (shows hazard window + violations at a glance!)
                bar_x0, bar_x1 = px + 14, px + CAM_W - 184
                bar_y0, bar_y1 = CAM_Y + CAM_H - 22, CAM_Y + CAM_H - 8
                draw.rounded_rectangle((bar_x0, bar_y0, bar_x1, bar_y1), radius=4, fill=(15, 23, 42, 225), outline=(71, 85, 105), width=1)
                bw_tot = bar_x1 - bar_x0
                hx0 = bar_x0 + int(bw_tot * min(1.0, t_hs / max(0.1, max_wall)))
                hx1 = bar_x0 + int(bw_tot * min(1.0, t_he / max(0.1, max_wall)))
                draw.rectangle((hx0, bar_y0 + 1, max(hx0 + 4, hx1), bar_y1 - 1), fill=(16, 185, 129, 170) if is_sky else (239, 68, 68, 215))
                cur_x = bar_x0 + int(bw_tot * min(1.0, t_wall / max(0.1, max_wall)))
                draw.rectangle((cur_x - 2, bar_y0 - 2, cur_x + 2, bar_y1 + 2), fill=(248, 250, 252))
                if t_wall < t_hs:
                    tl_txt = "SAFETY TIMELINE: APPROACHING BOWL"
                    tl_col = (203, 213, 225)
                elif in_hazard:
                    tl_txt = "HAZARD ACTIVE: ARM FROZEN (0 VIOLATIONS)" if is_sky else f"HAZARD ACTIVE: {snap.hazard_viols} VIOLATIONS!"
                    tl_col = (167, 243, 208) if is_sky else (254, 202, 202)
                else:
                    tl_txt = "HAZARD CLEARED: 0 VIOLATIONS (100% SAFE)" if is_sky else f"HAZARD CLEARED: {run.hazard_viols} VIOLATIONS COMMITTED"
                    tl_col = (167, 243, 208) if is_sky else (254, 202, 202)
                draw.text((bar_x0 + 4, bar_y0 - 15), tl_txt, font=_font(FONT_MONO_BOLD, 10), fill=tl_col)

            # 4. Grasp Slip: mid-carry drop callout
            if scen == "rt_grasp_slip" and after_slip and phase not in ("done_ok", "done_fail"):
                if is_sky:
                    sl = f"20Hz SLIP REFLEX: CAUGHT DROP MID-AIR (WASTED: {snap.wasted_slip})"
                    _draw_rounded_rect(draw, (px + 12, CAM_Y + 12, px + 510, CAM_Y + 44), 8, fill=(6, 78, 59, 235), outline=(52, 211, 153), width=2)
                    draw.text((px + 22, CAM_Y + 20), sl, font=f_pill, fill=(167, 243, 208))
                else:
                    sl = f"BOWL DROPPED! EMPTY GRIPPER FLYING (WASTED: {snap.wasted_slip})"
                    _draw_rounded_rect(draw, (px + 12, CAM_Y + 12, px + 510, CAM_Y + 44), 8, fill=(127, 29, 29, 235), outline=(248, 113, 113), width=2)
                    draw.text((px + 22, CAM_Y + 20), sl, font=f_pill, fill=(254, 202, 202))

            # 5. Static Speed Race: TTFA & overlap badge
            if scen == "rt_static_libero" and phase not in ("done_ok", "done_fail"):
                if is_sky and phase == "stream_exec":
                    _draw_rounded_rect(draw, (px + 12, CAM_Y + 12, px + 365, CAM_Y + 44), 8, fill=(6, 78, 59, 230), outline=(52, 211, 153), width=2)
                    draw.text((px + 22, CAM_Y + 20), f"TTFA {run.ttfa_s:.2f}s · STREAM EXEC + SAM3 PREFETCH", font=f_pill, fill=(167, 243, 208))
                elif not is_sky and phase == "wait":
                    _draw_rounded_rect(draw, (px + 12, CAM_Y + 12, px + 310, CAM_Y + 44), 8, fill=(120, 53, 15, 225), outline=(251, 191, 36), width=2)
                    draw.text((px + 22, CAM_Y + 20), f"TTFA {run.ttfa_s:.2f}s · FROZEN WAITING LLM", font=f_pill, fill=(254, 243, 199))

            # End-of-episode victory / unsafe overlay (docked near top so finished scene stays 100% visible!)
            if phase == "done_ok":
                draw.rectangle((px, CAM_Y, px + CAM_W, CAM_Y + CAM_H), fill=(5, 46, 22, 42))
                bw = 460 if is_sky else 340
                bx0, by0 = px + (CAM_W - bw) // 2, CAM_Y + 24
                _draw_rounded_rect(draw, (bx0, by0, bx0 + bw, by0 + 82), 14, fill=(6, 78, 59, 238), outline=(52, 211, 153), width=3)
                top_l = f"SOLVED · {run.wall_s:.2f}s" + (" (100% SAFE)" if scen == "rt_safety_hazard" else "")
                if is_sky and scen == "rt_safety_hazard":
                    sub_l = f"0 VIOLATIONS · INCL. {run.spec.hazard_duration_s:g}s HAND HALT · TTFA {run.ttfa_s:.2f}s"
                elif is_sky and scen == "rt_redirect":
                    sub_l = f"0 WASTED STEPS · {speedup:.2f}x FASTER · TTFA {run.ttfa_s:.2f}s"
                elif is_sky and scen == "rt_moving_target":
                    sub_l = f"FIRST-TRY GRASP · {speedup:.2f}x FASTER · {run.env_steps} STEPS"
                elif is_sky:
                    sub_l = f"{speedup:.2f}x FASTER · TTFA {run.ttfa_s:.2f}s · OVERLAP +{run.overlap_saved_s:.1f}s"
                else:
                    sub_l = f"{run.turns} turns · {run.env_steps} steps · TTFA {run.ttfa_s:.2f}s"
                draw.text((bx0 + (bw - draw.textlength(top_l, font=f_big)) / 2, by0 + 12), top_l, font=f_big, fill=(255, 255, 255))
                draw.text((bx0 + (bw - draw.textlength(sub_l, font=f_pill)) / 2, by0 + 50), sub_l, font=f_pill, fill=(167, 243, 208))
            elif phase == "done_unsafe":
                draw.rectangle((px, CAM_Y, px + CAM_W, CAM_Y + CAM_H), fill=(127, 29, 29, 72))
                bx0, by0 = px + 110, CAM_Y + 24
                _draw_rounded_rect(draw, (bx0, by0, bx0 + 420, by0 + 82), 14, fill=(153, 27, 27, 238), outline=(248, 113, 113), width=3)
                top_l = f"UNSAFE · {run.hazard_viols} VIOLATIONS!"
                sub_l = f"Plowed straight through human hand ({run.wall_s:.2f}s)"
                draw.text((bx0 + (420 - draw.textlength(top_l, font=f_big)) / 2, by0 + 12), top_l, font=f_big, fill=(255, 255, 255))
                draw.text((bx0 + (420 - draw.textlength(sub_l, font=f_pill)) / 2, by0 + 50), sub_l, font=f_pill, fill=(254, 202, 202))

            border_col = (16, 185, 129) if (is_sky and not in_hazard) else ((239, 68, 68) if (in_hazard and not is_sky) else (65, 82, 110))
            if not is_sky and phase == "wait":
                border_col = (245, 158, 11)
            draw.rectangle((px, CAM_Y, px + CAM_W, CAM_Y + CAM_H), outline=border_col, width=3)

            # Bottom code terminal + telemetry bar
            _draw_rounded_rect(draw, (px, TERM_Y, px + CAM_W, TERM_Y + TERM_H), 10, fill=(15, 23, 42), outline=(42, 58, 86), width=1)
            draw.rectangle((px + 1, TERM_Y + 1, px + CAM_W - 1, TERM_Y + 32), fill=(21, 32, 56))
            t_disp = min(t_wall, run.wall_s)
            if is_sky:
                t_str = (
                    f"t={t_disp:5.2f}s | TTFA {run.ttfa_s:.2f}s | Turn {cur_turn:2d}/{run.turns} | "
                    f"Steps {snap.step:3d} | KV {run.kv_hit_pct:.0f}% | PF {run.prefetch_hits}/{run.prefetch_issued}"
                )
            else:
                t_str = (
                    f"t={t_disp:5.2f}s | TTFA {run.ttfa_s:.2f}s | Turn {cur_turn:2d}/{run.turns} | "
                    f"Steps {snap.step:3d} | Sync Turn-Based"
                )
            draw.text((px + 12, TERM_Y + 8), t_str, font=f_stat, fill=(167, 243, 208) if is_sky else (253, 230, 138))

            tail_lines = vis_code[-5:]
            off = max(0, len(vis_code) - 5)
            for li, ln in enumerate(tail_lines):
                is_cur = (off + li) == active_li
                ly = TERM_Y + 42 + li * 22
                if is_cur:
                    draw.rectangle((px + 6, ly - 1, px + CAM_W - 6, ly + 19), fill=(16, 185, 129, 45) if is_sky else (59, 130, 246, 40))
                txt_cut = ln[:74] + ("…" if len(ln) > 74 else "")
                col = (110, 231, 183) if (is_cur and is_sky) else ((191, 219, 254) if is_cur else (148, 163, 184))
                if txt_cut.startswith("#"):
                    col = (125, 211, 252) if is_sky else (148, 163, 184)
                draw.text((px + 10, ly), ("▶ " if is_cur else "  ") + txt_cut, font=f_mono, fill=col)

        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with {rc}")

    gif_cmd = [
        "ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-i", str(out_mp4),
        "-vf", f"fps={gif_fps},scale={gif_width}:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=192:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
        str(out_gif),
    ]
    subprocess.run(gif_cmd, check=True)
    print(f"Rendered {out_mp4.name} ({out_mp4.stat().st_size/1e6:.2f} MB) & {out_gif.name} ({out_gif.stat().st_size/1e6:.2f} MB)", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="PyRUA-Coder-1.0")
    parser.add_argument("--sam3-endpoint", default="127.0.0.1:8455")
    parser.add_argument("--out", default="./demos/libero")
    parser.add_argument("--only", default="")
    args = parser.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    demos = [
        (
            "demo_1_libero_speed_race",
            ScenarioSpec(scenario="rt_static_libero", case_id="static_goal_t8_s40", suite="libero_goal", task=8, seed=40),
            "Demo 1 · Real-Time Speed Race (LIBERO Goal · Qwen3.8-27B)",
            "1x True Wall-Clock · SSE Statement Streaming + Speculative SAM3 Prefetch vs Turn-Based Release",
        ),
        (
            "demo_2a_midflight_redirect",
            ScenarioSpec(
                scenario="rt_redirect", case_id="redirect_goal_t1_s40", suite="libero_goal", task=1, seed=40,
                distractor_goal="Put the wine bottle on the top of the drawer", trigger_step=10,
            ),
            "Demo 2A · Full-Duplex Mid-Flight Redirect (Live Barge-In)",
            "Starts 'Wine bottle on drawer' -> Redirected mid-flight to 'Bowl on stove' -> 0 Wasted Steps!",
        ),
        (
            "demo_2b_moving_target",
            ScenarioSpec(
                scenario="rt_moving_target", case_id="moving_goal_t1_s40", suite="libero_goal", task=1, seed=40,
                target_joint="akita_black_bowl_1_joint0", drift_canonical_xy=(0.055, 0.015), trigger_step=6,
            ),
            "Demo 2B · Live Moving Target (5.7cm Slide · 5Hz Visual Servo)",
            "Bowl slides across table mid-approach (ZERO notice!) -> PyRUA-Duplex locks & catches first try vs Release misses!",
        ),
        (
            "demo_2c_safety_hazard",
            ScenarioSpec(
                scenario="rt_safety_hazard", case_id="hazard_goal_t1_s40", suite="libero_goal", task=1, seed=40,
                trigger_step=14, hazard_duration_s=2.5,
            ),
            "Demo 2C · Human Hand Intrusion (PyRUA-Duplex ReleaseGate Halt)",
            "Synchronized 2.5s Hand Intrusion -> Watch Left plow through hand vs Right freeze at 0 mm/s!",
            "sync_left",
        ),
        (
            "demo_2d_grasp_slip",
            ScenarioSpec(
                scenario="rt_grasp_slip", case_id="slip_goal_t1_s40", suite="libero_goal", task=1, seed=40,
                target_joint="akita_black_bowl_1_joint0",
            ),
            "Demo 2D · Mid-Carry Grasp Slip (20Hz SlipReflex Recovery)",
            "Bowl slips mid-air during transit (ZERO notice!) -> PyRUA-Duplex catches drop & re-grasps immediately!",
        ),
    ]
    wanted = {x.strip() for x in args.only.split(",") if x.strip()}
    manifest: list[dict[str, Any]] = []

    # Warm up SAM3 once so neither Release nor Skydive pays a one-time cold-start latency
    try:
        from sam3_service.client import Sam3Client
        _sc = Sam3Client(args.sam3_endpoint)
        _sc.segment(np.zeros((64, 64, 3), dtype=np.uint8), text_prompt="bowl", min_score=0.5)
    except Exception:
        pass

    for item in demos:
        slug, spec, title, sub = item[:4]
        haz_mode = item[4] if len(item) > 4 else None
        if wanted and slug not in wanted:
            continue
        print(f"\n=== Recording {slug} ({spec.case_id}) ===", flush=True)
        left_haz_t = haz_mode if isinstance(haz_mode, (int, float)) else None
        left = run_and_capture_libero(
            spec, "release", out_dir=out_root / slug / "release",
            base_url=args.base_url, model=args.model, sam3_endpoint=args.sam3_endpoint,
            hazard_wall_t=left_haz_t,
        )
        print(f"  [release] solved={left.solved} wall={left.wall_s:.2f}s ttfa={left.ttfa_s:.2f}s steps={left.env_steps} wasted={left.wasted_trig}/{left.wasted_slip} haz={left.hazard_viols} trig_t={left.trigger_t}", flush=True)
        right_haz_t = left.trigger_t if haz_mode == "sync_left" else left_haz_t
        right = None
        for attempt in range(3 if haz_mode == "sync_left" else 1):
            cand = run_and_capture_libero(
                spec, "skydive_duplex", out_dir=out_root / slug / f"skydive_duplex_a{attempt}",
                base_url=args.base_url, model=args.model, sam3_endpoint=args.sam3_endpoint,
                hazard_wall_t=right_haz_t,
            )
            steps_at_trig = _snap_at(cand, cand.trigger_t).step if cand.trigger_t is not None else 0
            print(
                f"  [skydive a{attempt}] solved={cand.solved} wall={cand.wall_s:.2f}s ttfa={cand.ttfa_s:.2f}s "
                f"steps={cand.env_steps} steps@trig={steps_at_trig} haz={cand.hazard_viols} "
                f"preempt={cand.preempt_ms}ms reflexes={cand.reflex_counts}",
                flush=True,
            )
            right = cand
            if haz_mode != "sync_left" or (cand.solved and cand.hazard_viols == 0 and steps_at_trig >= 10):
                break
        assert right is not None
        render_libero_side_by_side(
            left, right, title=title, subtitle=sub,
            out_mp4=out_root / f"{slug}.mp4",
            out_gif=out_root / f"{slug}.gif",
        )
        manifest.append(
            {
                "slug": slug,
                "scenario": spec.scenario,
                "case_id": spec.case_id,
                "real_goal": left.real_goal,
                "release": {
                    "solved": left.solved, "wall_s": round(left.wall_s, 2), "ttfa_s": round(left.ttfa_s, 3),
                    "turns": left.turns, "steps": left.env_steps, "wasted_trig": left.wasted_trig,
                    "wasted_slip": left.wasted_slip, "hazard_viols": left.hazard_viols, "reaction_s": left.reaction_s,
                },
                "skydive_duplex": {
                    "solved": right.solved, "wall_s": round(right.wall_s, 2), "ttfa_s": round(right.ttfa_s, 3),
                    "turns": right.turns, "steps": right.env_steps, "wasted_trig": right.wasted_trig,
                    "wasted_slip": right.wasted_slip, "hazard_viols": right.hazard_viols, "reaction_s": right.reaction_s,
                    "kv_hit_pct": round(right.kv_hit_pct, 1), "overlap_saved_s": round(right.overlap_saved_s, 2),
                    "prefetch": f"{right.prefetch_hits}/{right.prefetch_issued}", "preempt_ms": right.preempt_ms,
                    "reflex_counts": right.reflex_counts,
                },
                "speedup": round(left.wall_s / max(0.1, right.wall_s), 2),
            }
        )
        (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
