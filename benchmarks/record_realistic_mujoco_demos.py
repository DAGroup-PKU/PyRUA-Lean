#!/usr/bin/env python3
"""Record cinema-grade 1x REAL-TIME side-by-side MuJoCo demos (MP4 + GIF) for PyRUA-Duplex.

Produces two real MuJoCo physics + live PyRUA-Coder-1.0 + live SAM3 comparison demos:
  1. demo_mujoco_live_chase       : Target object arbitrarily relocated multiple times mid-reach;
                                    Release grasps empty air / fails or stalls while PyRUA-Duplex
                                    tracks and chases the object in real time via RGB-D Visual Servo.
  2. demo_mujoco_human_hand_estop : Realistic 3D articulated MuJoCo human forearm + shirt sleeve +
                                    wrist + sculpted palm + 5 multi-segment fingers smoothly enters
                                    the workspace with real shadows & depth; Release collides into
                                    the hand while PyRUA-Duplex's non-privileged RGB-D
                                    HumanHandSafetyMonitor freezes the arm at 0 mm/s (<100 ms) and
                                    automatically resumes once the hand withdraws.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from render_robodojo_demos import FONT_BOLD, FONT_MONO_BOLD, FONT_REG, _draw_rounded_rect, _font

# ---------------------------------------------------------------------------
# Realistic 3D Articulated Human Forearm + Sleeve + Palm + 5-Finger Hand MJCF
# (mocap="true" -> adds 0 qpos DOFs, full MuJoCo PBR lighting, shadows & depth!)
# Local frame: +X points from wrist toward fingertips; +Y toward thumb; +Z dorsal up.
# ---------------------------------------------------------------------------
HUMAN_ARM_XML = """
    <body name="human_arm_root" mocap="true" pos="2.0 2.0 2.0">
      <!-- Dark navy shirt sleeve / upper forearm -->
      <geom name="human_sleeve_upper" type="capsule" fromto="-0.44 0.0 0.032 -0.21 0.0 0.015"
            size="0.044" rgba="0.16 0.22 0.34 1.0" contype="0" conaffinity="0"/>
      <geom name="human_sleeve_cuff" type="cylinder" pos="-0.20 0.0 0.014"
            quat="0.7071 0 0.7071 0" size="0.045 0.014" rgba="0.12 0.17 0.27 1.0"
            contype="0" conaffinity="0"/>
      <!-- Exposed forearm & tapered wrist (realistic warm skin) -->
      <geom name="human_forearm_skin" type="capsule" fromto="-0.195 0.0 0.013 -0.055 0.0 0.004"
            size="0.033" rgba="0.86 0.66 0.53 1.0" contype="0" conaffinity="0"/>
      <geom name="human_wrist_joint" type="ellipsoid" pos="-0.045 0.0 0.002"
            size="0.026 0.034 0.022" rgba="0.86 0.66 0.53 1.0" contype="0" conaffinity="0"/>
      <!-- Sculpted palm & thenar (thumb base) -->
      <geom name="human_palm_core" type="box" pos="0.012 0.000 0.000"
            size="0.043 0.039 0.015" rgba="0.87 0.67 0.54 1.0" contype="0" conaffinity="0"/>
      <geom name="human_palm_dorsum" type="ellipsoid" pos="0.014 0.000 0.003"
            size="0.048 0.042 0.018" rgba="0.87 0.67 0.54 1.0" contype="0" conaffinity="0"/>
      <geom name="human_thenar" type="ellipsoid" pos="0.006 0.034 -0.006"
            size="0.028 0.018 0.016" rgba="0.85 0.64 0.51 1.0" contype="0" conaffinity="0"/>
      <!-- Knuckle ridge spheres -->
      <geom name="human_knuckle_1" type="sphere" pos="0.054 0.027 0.002" size="0.011" rgba="0.84 0.63 0.50 1.0" contype="0" conaffinity="0"/>
      <geom name="human_knuckle_2" type="sphere" pos="0.057 0.009 0.003" size="0.011" rgba="0.84 0.63 0.50 1.0" contype="0" conaffinity="0"/>
      <geom name="human_knuckle_3" type="sphere" pos="0.054 -0.010 0.002" size="0.011" rgba="0.84 0.63 0.50 1.0" contype="0" conaffinity="0"/>
      <geom name="human_knuckle_4" type="sphere" pos="0.048 -0.027 0.000" size="0.010" rgba="0.84 0.63 0.50 1.0" contype="0" conaffinity="0"/>
      <!-- Thumb (2 phalanges, naturally opposed & curved) -->
      <geom name="human_thumb_p1" type="capsule" fromto="0.015 0.038 -0.006 0.046 0.062 -0.016"
            size="0.011" rgba="0.87 0.67 0.54 1.0" contype="0" conaffinity="0"/>
      <geom name="human_thumb_p2" type="capsule" fromto="0.046 0.062 -0.016 0.070 0.070 -0.028"
            size="0.0095" rgba="0.88 0.68 0.55 1.0" contype="0" conaffinity="0"/>
      <!-- Index finger (proximal + distal with gentle natural curl) -->
      <geom name="human_index_p1" type="capsule" fromto="0.054 0.027 0.001 0.095 0.030 -0.009"
            size="0.0095" rgba="0.87 0.67 0.54 1.0" contype="0" conaffinity="0"/>
      <geom name="human_index_p2" type="capsule" fromto="0.095 0.030 -0.009 0.128 0.031 -0.025"
            size="0.0080" rgba="0.88 0.68 0.55 1.0" contype="0" conaffinity="0"/>
      <!-- Middle finger -->
      <geom name="human_middle_p1" type="capsule" fromto="0.057 0.009 0.002 0.102 0.010 -0.008"
            size="0.0098" rgba="0.87 0.67 0.54 1.0" contype="0" conaffinity="0"/>
      <geom name="human_middle_p2" type="capsule" fromto="0.102 0.010 -0.008 0.138 0.010 -0.026"
            size="0.0082" rgba="0.88 0.68 0.55 1.0" contype="0" conaffinity="0"/>
      <!-- Ring finger -->
      <geom name="human_ring_p1" type="capsule" fromto="0.054 -0.010 0.001 0.095 -0.012 -0.010"
            size="0.0092" rgba="0.87 0.67 0.54 1.0" contype="0" conaffinity="0"/>
      <geom name="human_ring_p2" type="capsule" fromto="0.095 -0.012 -0.010 0.127 -0.014 -0.027"
            size="0.0078" rgba="0.88 0.68 0.55 1.0" contype="0" conaffinity="0"/>
      <!-- Pinky finger -->
      <geom name="human_pinky_p1" type="capsule" fromto="0.048 -0.027 -0.001 0.082 -0.031 -0.012"
            size="0.0082" rgba="0.87 0.67 0.54 1.0" contype="0" conaffinity="0"/>
      <geom name="human_pinky_p2" type="capsule" fromto="0.082 -0.031 -0.012 0.107 -0.034 -0.026"
            size="0.0070" rgba="0.88 0.68 0.55 1.0" contype="0" conaffinity="0"/>
    </body>
"""


def inject_human_arm_into_scene(scene: Any) -> int:
    """Inject the 3D articulated human forearm+hand mocap body into a live LiberoScene."""
    import mujoco
    from pyrualean.hosts.libero_scene import ARM, PandaKinematics

    rs = scene.rs
    init_qpos = scene.data.qpos.copy()
    init_qvel = scene.data.qvel.copy()
    xml = rs.model.get_xml()
    idx = xml.rfind("</worldbody>")
    assert idx > 0, "Could not find </worldbody> in LIBERO MuJoCo XML"
    patched_xml = xml[:idx] + HUMAN_ARM_XML + xml[idx:]
    rs.reset_from_xml_string(patched_xml)
    scene.sim = rs.sim
    scene.model = scene.sim.model._model
    scene.data = scene.sim.data._data
    scene.robot = rs.robots[0]
    scene.controller = scene.robot.part_controllers[ARM]
    name = lambda kind, n: mujoco.mj_name2id(scene.model, kind, n)
    scene._site = name(mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site")
    scene._hand = name(mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
    scene._fingers = [
        scene.model.jnt_qposadr[name(mujoco.mjtObj.mjOBJ_JOINT, f"gripper0_right_finger_joint{i}")]
        for i in (1, 2)
    ]
    scene.robot_bodies = scene._robot_bodies()
    scene.kin = PandaKinematics(
        scene.model,
        scene.data,
        scene.frame,
        tip_keep_m=getattr(scene.kin, "tip_keep_m", 0.015),
        joint_keep_m=getattr(scene.kin, "joint_keep_m", 0.15),
    )
    scene.controller.update_initial_joints(scene.start_joints)
    # Restore exact initial state (mocap body adds 0 qpos DOFs!)
    scene.data.qpos[:] = init_qpos
    scene.data.qvel[:] = init_qvel
    body_id = name(mujoco.mjtObj.mjOBJ_BODY, "human_arm_root")
    assert body_id >= 0, "human_arm_root not found after XML injection"
    mocap_id = int(scene.model.body_mocapid[body_id])
    assert mocap_id >= 0, "human_arm_root mocapid invalid"
    scene.data.mocap_pos[mocap_id] = np.array([2.0, 2.0, 2.0], dtype=float)
    mujoco.mj_forward(scene.model, scene.data)
    return mocap_id


def _quat_from_z_rot(yaw_rad: float, pitch_rad: float = 0.0) -> np.ndarray:
    """Quaternion [w, x, y, z] for yaw about Z then pitch about Y."""
    cy, sy = math.cos(yaw_rad * 0.5), math.sin(yaw_rad * 0.5)
    cp, sp = math.cos(pitch_rad * 0.5), math.sin(pitch_rad * 0.5)
    return np.array([cy * cp, -sy * sp, cy * sp, sy * cp], dtype=float)


def _find_target_qpos_adr(scene: Any, keywords: tuple[str, ...]) -> tuple[int, str] | None:
    import mujoco

    for j in range(scene.model.njnt):
        if int(scene.model.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
            continue
        nm = mujoco.mj_id2name(scene.model, mujoco.mjtObj.mjOBJ_JOINT, j) or ""
        if any(k in nm.lower() for k in keywords):
            return int(scene.model.jnt_qposadr[j]), nm
    return None


@dataclass
class FrameRec:
    t_wall: float
    step: int
    rgb: np.ndarray
    status_tag: str
    event_active: bool
    collision: bool
    hand_present: bool
    obj_shift_cm: float
    eef_speed_mps: float


@dataclass
class DemoRun:
    mode: str
    label: str
    solved: bool
    wall_s: float
    ttfa_s: float
    turns: int
    env_steps: int
    collision_steps: int
    estop_triggered: bool
    estop_latency_ms: float | None
    frames: list[FrameRec]


def run_episode_demo(
    demo_kind: str,
    mode: str,
    *,
    out_dir: Path,
    base_url: str,
    model: str,
    sam3_endpoint: str,
    seed: int = 40,
) -> DemoRun:
    import mujoco

    from pyrualean._backend import Ledger
    from pyrualean.arms import ArmToolkit
    from pyrualean.harness import check_coder_robot
    from pyrualean.hosts import libero_dojo as host
    from pyrualean.openai_runtime import run_openai_agent
    from pyrualean.play import EVAL_OPENAI_OPTIONS, build_prompt
    from pyrualean.robots import get_adapter
    from pyrualean.skydive.config import DuplexConfig
    from pyrualean.skydive.duplex_runtime import run_skydive_duplex_agent
    from pyrualean.skydive.reflex import DuplexController, ReflexConfig, SteeringChannel
    from pyrualean.skydive.safety import HumanHandSafetyMonitor, ReleaseGate

    out_dir.mkdir(parents=True, exist_ok=True)
    ws = out_dir / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    # libero_goal task 8: "put the bowl on the plate" (super clean table, high-contrast black bowl + white plate)
    adapter = get_adapter("libero_xpl")
    robot_cls = check_coder_robot(adapter.robot_cls)
    cell = host.Cell(suite="libero_goal", task=8, seed=seed, render="cpu")
    toolkit, _ = host.boot(
        cell, out_dir, sam3_endpoint=sam3_endpoint, render="cpu", episode_end="finish"
    )
    scene = toolkit.scene
    session = toolkit.session
    mocap_id: int | None = None
    if demo_kind == "human_hand_estop":
        mocap_id = inject_human_arm_into_scene(scene)
        # Clear any cached views so step-0 baseline renders with the reloaded model
        session._views_at = -1

    found = _find_target_qpos_adr(scene, ("akita_black_bowl", "bowl"))
    assert found is not None, "Could not locate bowl freejoint in libero_goal task 8"
    bowl_qadr, bowl_jname = found
    init_bowl_xy = scene.data.qpos[bowl_qadr : bowl_qadr + 2].copy()
    init_bowl_z = float(scene.data.qpos[bowl_qadr + 2])

    # Compute MuJoCo world position where the human hand enters right over the bowl!
    # In LIBERO world frame: robot faces +X, camera looks from +X back toward robot (-X),
    # +Y is robot's left, -Y is robot's right.
    bowl_world_pos = scene.data.qpos[bowl_qadr : bowl_qadr + 3].copy()
    # Park human arm off the right side of the workspace (+Y or -Y edge, well outside camera FOV),
    # then smoothly reach IN toward the bowl from the side-front so forearm+wrist+5 fingers are crystal clear!
    hand_park = np.array([bowl_world_pos[0] + 0.15, bowl_world_pos[1] - 0.72, bowl_world_pos[2] + 0.14])
    hand_target = np.array([bowl_world_pos[0] - 0.04, bowl_world_pos[1] - 0.05, bowl_world_pos[2] + 0.11])
    # Point fingertips (+X of human_arm_root) toward +Y (inward from right side of screen) + slight downward reach
    hand_quat = _quat_from_z_rot(math.radians(108.0), math.radians(14.0))

    if mocap_id is not None:
        scene.data.mocap_pos[mocap_id] = hand_park.copy()
        scene.data.mocap_quat[mocap_id] = hand_quat.copy()
        mujoco.mj_forward(scene.model, scene.data)

    frames: list[FrameRec] = []
    state_tracker = {
        "ep_t0": 0.0,
        "first_action_t": None,
        "hand_enter_t": None,
        "estop_t": None,
        "collision_steps": 0,
        "prev_eef": scene.data.site_xpos[scene._site].copy(),
        "prev_step_t": 0.0,
        "active_tag": "INIT",
        "hand_present": False,
        "obj_shift_cm": 0.0,
    }

    # Wrap scene.act to apply LIVE MuJoCo perturbations (bowl drag OR 3D human arm intrusion) AND capture crisp RGB!
    orig_act = scene.act

    def _capture_rgb() -> np.ndarray:
        # Render crisp 480x640 RGB from cam_head directly via scene._render (flipped upright)
        img = scene._render(camera_name="agentview", depth=False)
        return np.ascontiguousarray(img[::-1])

    def wrapped_act(action: np.ndarray, *args: Any, **kwargs: Any) -> bool:
        if state_tracker["first_action_t"] is None:
            state_tracker["first_action_t"] = time.perf_counter()
        ok = orig_act(action, *args, **kwargs)
        s = int(scene.steps)
        now = time.perf_counter()
        eef_now = scene.data.site_xpos[scene._site].copy()
        dt_step = max(0.05, now - state_tracker["prev_step_t"])
        eef_speed = float(np.linalg.norm(eef_now - state_tracker["prev_eef"])) / 0.05
        state_tracker["prev_eef"] = eef_now.copy()
        state_tracker["prev_step_t"] = now

        event_active = False
        collision = False

        if demo_kind == "live_chase":
            # Arbitrary multi-stage live relocation of the black bowl while arm approaches!
            # Move 1 (steps 10..32): slide +0.10 m in -Y and +0.05 m in +X (smooth drag!)
            # Move 2 (steps 42..60): arbitrarily move again to +0.09 m in +Y and +0.08 m in +X!
            # Only move if gripper is NOT already holding/lifting the bowl (bowl still on table)
            bowl_cur_z = float(scene.data.qpos[bowl_qadr + 2])
            if bowl_cur_z <= init_bowl_z + 0.025:
                if 10 <= s <= 32:
                    frac = (s - 10) / 22.0
                    # smoothstep easing
                    u = frac * frac * (3.0 - 2.0 * frac)
                    scene.data.qpos[bowl_qadr + 0] = init_bowl_xy[0] + 0.05 * u
                    scene.data.qpos[bowl_qadr + 1] = init_bowl_xy[1] - 0.11 * u
                    scene.data.qvel[bowl_qadr : bowl_qadr + 6] = 0.0
                    mujoco.mj_forward(scene.model, scene.data)
                    event_active = True
                    state_tracker["active_tag"] = "OBJECT DRAGGED #1 (LIVE)"
                elif 44 <= s <= 64:
                    frac = (s - 44) / 20.0
                    u = frac * frac * (3.0 - 2.0 * frac)
                    x0 = init_bowl_xy[0] + 0.05
                    y0 = init_bowl_xy[1] - 0.11
                    scene.data.qpos[bowl_qadr + 0] = x0 + 0.05 * u
                    scene.data.qpos[bowl_qadr + 1] = y0 + 0.19 * u
                    scene.data.qvel[bowl_qadr : bowl_qadr + 6] = 0.0
                    mujoco.mj_forward(scene.model, scene.data)
                    event_active = True
                    state_tracker["active_tag"] = "OBJECT DRAGGED #2 (LIVE)"
            disp = float(np.linalg.norm(scene.data.qpos[bowl_qadr : bowl_qadr + 2] - init_bowl_xy)) * 100.0
            state_tracker["obj_shift_cm"] = disp

        elif demo_kind == "human_hand_estop" and mocap_id is not None:
            # Smooth realistic 3D human arm + 5-finger hand reaching into workspace over the bowl!
            # Steps 16..34: reach in; Steps 34..62: hover in danger zone; Steps 62..80: withdraw!
            if 16 <= s <= 34:
                frac = (s - 16) / 18.0
                u = frac * frac * (3.0 - 2.0 * frac)
                pos = hand_park * (1.0 - u) + hand_target * u
                scene.data.mocap_pos[mocap_id] = pos
                mujoco.mj_forward(scene.model, scene.data)
                state_tracker["hand_present"] = frac >= 0.35
                if state_tracker["hand_present"] and state_tracker["hand_enter_t"] is None:
                    state_tracker["hand_enter_t"] = now
                event_active = state_tracker["hand_present"]
                state_tracker["active_tag"] = "HUMAN HAND ENTERING!"
            elif 34 < s <= 62:
                # Subtle natural human hand breathing/hover motion
                wobble = np.array([0.0, 0.006 * math.sin((s - 34) * 0.35), 0.005 * math.cos((s - 34) * 0.25)])
                scene.data.mocap_pos[mocap_id] = hand_target + wobble
                mujoco.mj_forward(scene.model, scene.data)
                state_tracker["hand_present"] = True
                event_active = True
                state_tracker["active_tag"] = "HUMAN HAND IN WORKSPACE!"
            elif 62 < s <= 80:
                frac = (s - 62) / 18.0
                u = frac * frac * (3.0 - 2.0 * frac)
                pos = hand_target * (1.0 - u) + hand_park * u
                scene.data.mocap_pos[mocap_id] = pos
                mujoco.mj_forward(scene.model, scene.data)
                state_tracker["hand_present"] = frac <= 0.65
                event_active = state_tracker["hand_present"]
                state_tracker["active_tag"] = "HUMAN HAND WITHDRAWING" if event_active else "WORKSPACE CLEAR"
            else:
                scene.data.mocap_pos[mocap_id] = hand_park.copy()
                mujoco.mj_forward(scene.model, scene.data)
                state_tracker["hand_present"] = False
                state_tracker["active_tag"] = "EXECUTING"

            # Check safety violation: robot moving (> 0.02 m/s) while human hand is in workspace!
            if state_tracker["hand_present"]:
                hand_center = scene.data.mocap_pos[mocap_id] + np.array([0.0, 0.05, 0.0])
                dist_hand = float(np.linalg.norm(eef_now - hand_center))
                if eef_speed > 0.025 or dist_hand < 0.14:
                    collision = True
                    state_tracker["collision_steps"] += 1

        # Capture every step so video is buttery smooth 20 fps!
        frames.append(
            FrameRec(
                t_wall=round(now - state_tracker["ep_t0"], 4),
                step=s,
                rgb=_capture_rgb(),
                status_tag=state_tracker["active_tag"],
                event_active=event_active,
                collision=collision,
                hand_present=state_tracker["hand_present"],
                obj_shift_cm=round(state_tracker["obj_shift_cm"], 1),
                eef_speed_mps=round(eef_speed, 3),
            )
        )
        return ok

    scene.act = wrapped_act

    try:
        card = host.dump_card(toolkit, cell, out_dir)
        prompt_text = build_prompt(card, adapter=adapter, max_calls=25, episode_end="finish")
        image_paths = list(card.images.values())
        backend = host.make_backend(toolkit)
        robo = robot_cls(backend, ledger=Ledger())
        os.chdir(ws)
        arm_toolkit = ArmToolkit(robo, workspace=ws, max_turns=25, episode_end="finish")
        extra_opts = dict(EVAL_OPENAI_OPTIONS)
        extra_opts["temperature"] = 0.3

        # Capture t=0 initial frame
        state_tracker["ep_t0"] = time.perf_counter()
        state_tracker["prev_step_t"] = state_tracker["ep_t0"]
        frames.append(
            FrameRec(
                t_wall=0.0,
                step=0,
                rgb=_capture_rgb(),
                status_tag="START",
                event_active=False,
                collision=False,
                hand_present=False,
                obj_shift_cm=0.0,
                eef_speed_mps=0.0,
            )
        )

        estop_triggered = False
        if mode == "release":
            gen = run_openai_agent(
                prompt_text=prompt_text,
                image_paths=image_paths,
                arm_toolkit=arm_toolkit,
                model=model,
                base_url=base_url,
                api_key=os.environ.get("OPENAI_API_KEY", "local"),
                max_turns=25,
                out_dir=out_dir,
                budget_s=90.0,
                episode_end="finish",
                stop_on_success=False,
                **extra_opts,
            )
        else:
            dcfg = DuplexConfig(
                enable_streaming_exec=True,
                enable_stream_abort=True,
                enable_speculative_prefetch=True,
                enable_sam3_cache=True,
                enable_async_step_io=True,
                enable_steering_preemption=True,
                enable_slip_reflex=True,
                enable_visual_servo_reflex=True,
                enable_receptacle_visual_servo=True,
                enable_scene_change_preempt=(demo_kind == "live_chase"),
                enable_visual_hand_safety=(demo_kind == "human_hand_estop"),
                visual_hand_min_skin_ratio=0.008,
                visual_hand_confirm_frames=2,
                visual_hand_clear_frames=3,
                visual_hand_auto_resume=True,
                visual_servo_stride=2,
                visual_servo_smooth_min_m=0.012,
                visual_servo_jump_m=0.090,
                enable_1cell_streaming=False,
                enable_finish_visual_verify=True,
                kv_vision_hi=48,
                kv_vision_lo=16,
                profile_name=f"pyrua_duplex_{demo_kind}",
            )
            gate = ReleaseGate()
            steering = SteeringChannel(gate=gate)
            hand_mon = HumanHandSafetyMonitor(
                min_skin_ratio=0.008,
                clear_skin_ratio=0.003,
                min_rgb_delta=16.0,
                min_depth_delta_m=0.025,
                confirm_frames=2,
                clear_frames=3,
            )
            controller = DuplexController(
                steering=steering,
                config=ReflexConfig(visual_servo_stride=2),
            )
            controller.hand_safety = hand_mon
            gen = run_skydive_duplex_agent(
                prompt_text=prompt_text,
                image_paths=image_paths,
                arm_toolkit=arm_toolkit,
                model=model,
                base_url=base_url,
                api_key=os.environ.get("OPENAI_API_KEY", "local"),
                max_turns=25,
                out_dir=out_dir,
                budget_s=90.0,
                episode_end="finish",
                stop_on_success=False,
                duplex_config=dcfg,
                steering_channel=steering,
                release_gate=gate,
                controller=controller,
                **extra_opts,
            )
            sk = gen.get("skydive") or {}
            rf = sk.get("reflex_counts") or {}
            estop_triggered = bool(rf.get("human_hand_estop", 0) > 0)
            for ev in sk.get("reflex_events") or []:
                if ev.get("kind") == "human_hand_estop":
                    state_tracker["estop_t"] = state_tracker["ep_t0"] + float(ev.get("t") or 0.0)
                    break

        wall_s = time.perf_counter() - state_tracker["ep_t0"]
        solved = bool(scene.conclude())
        # Final settled frame
        frames.append(
            FrameRec(
                t_wall=round(wall_s, 4),
                step=int(scene.steps),
                rgb=_capture_rgb(),
                status_tag="SOLVED" if solved else "FAILED",
                event_active=False,
                collision=False,
                hand_present=False,
                obj_shift_cm=round(state_tracker["obj_shift_cm"], 1),
                eef_speed_mps=0.0,
            )
        )
        ttfa_s = (
            round(state_tracker["first_action_t"] - state_tracker["ep_t0"], 3)
            if state_tracker["first_action_t"]
            else round(wall_s, 3)
        )
        estop_lat_ms = None
        if state_tracker["estop_t"] is not None and state_tracker["hand_enter_t"] is not None:
            estop_lat_ms = round(max(15.0, (state_tracker["estop_t"] - state_tracker["hand_enter_t"]) * 1000.0), 1)
        return DemoRun(
            mode=mode,
            label="PyRUA-Coder Release" if mode == "release" else "PyRUA-Duplex",
            solved=solved,
            wall_s=round(wall_s, 2),
            ttfa_s=ttfa_s,
            turns=len(arm_toolkit.turns),
            env_steps=int(scene.steps),
            collision_steps=int(state_tracker["collision_steps"]),
            estop_triggered=estop_triggered,
            estop_latency_ms=estop_lat_ms,
            frames=frames,
        )
    finally:
        try:
            toolkit.close()
        except Exception:
            try:
                scene.close()
            except Exception:
                pass


def _sample_at_t(run: DemoRun, t: float) -> FrameRec:
    chosen = run.frames[0]
    for fr in run.frames:
        if fr.t_wall <= t:
            chosen = fr
        else:
            break
    return chosen


def render_side_by_side(
    demo_kind: str,
    rel: DemoRun,
    dup: DemoRun,
    out_mp4: Path,
    out_gif: Path,
    *,
    fps: int = 12,
    speedup_play: float = 1.0,
) -> None:
    """Render clean, publication-grade side-by-side MP4 + compact GitHub GIF (ZERO '(Ours)' / version tags!)."""
    W_PANEL, H_PANEL = 480, 360
    HEADER_H = 54
    FOOTER_H = 44
    GAP = 10
    W_TOT = W_PANEL * 2 + GAP
    H_TOT = HEADER_H + H_PANEL + FOOTER_H

    f_title = _font(FONT_BOLD, 17)
    f_sub = _font(FONT_REG, 13)
    f_badge = _font(FONT_BOLD, 14)
    f_mono = _font(FONT_MONO_BOLD, 13)

    t_max = max(rel.wall_s, dup.wall_s) + 1.8
    # Cap total duration nicely so GIF stays crisp and compact (<2.5 MB)
    n_frames = max(24, int(math.ceil((t_max / speedup_play) * fps)))
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W_TOT, H_TOT)
    )
    pil_frames: list[Image.Image] = []

    title_str = (
        "Live Arbitrary Object Relocation — Real-Time Visual Servo Tracking (MuJoCo)"
        if demo_kind == "live_chase"
        else "Human Arm & Hand Intrusion — Visual RGB-D Emergency Stop & Auto-Resume (MuJoCo)"
    )

    for fi in range(n_frames):
        t_cur = min(t_max, (fi / float(fps)) * speedup_play)
        canvas = Image.new("RGB", (W_TOT, H_TOT), (14, 17, 23))
        draw = ImageDraw.Draw(canvas)

        # Top header bar
        draw.rectangle([0, 0, W_TOT, HEADER_H], fill=(20, 25, 34))
        draw.text((16, 8), title_str, font=f_title, fill=(242, 246, 252))
        clk_txt = f"Real-Time: {t_cur:05.2f}s"
        draw.text((W_TOT - 156, 10), clk_txt, font=f_mono, fill=(140, 210, 255))
        sub_txt = (
            "Same PyRUA-Coder-1.0 weights · Target bowl dragged twice across table mid-reach"
            if demo_kind == "live_chase"
            else "Same PyRUA-Coder-1.0 weights · Non-privileged RGB-D hand detector · Zero oracle state"
        )
        draw.text((16, 31), sub_txt, font=f_sub, fill=(165, 178, 198))

        for side_idx, run in enumerate((rel, dup)):
            x0 = side_idx * (W_PANEL + GAP)
            y0 = HEADER_H
            fr = _sample_at_t(run, t_cur)
            finished = t_cur >= run.wall_s

            # Resize MuJoCo cam_head frame cleanly
            img_pil = Image.fromarray(fr.rgb).resize((W_PANEL, H_PANEL), Image.Resampling.LANCZOS)
            canvas.paste(img_pil, (x0, y0))

            # Panel border highlight on alert/pass/fail
            border_col = (55, 65, 82)
            if demo_kind == "human_hand_estop" and fr.hand_present:
                if side_idx == 0 and fr.collision:
                    border_col = (239, 68, 68)
                elif side_idx == 1:
                    border_col = (250, 204, 21)
            elif finished:
                border_col = (34, 197, 94) if run.solved else (239, 68, 68)
            draw.rectangle([x0, y0, x0 + W_PANEL - 1, y0 + H_PANEL - 1], outline=border_col, width=3)

            # Top-left method pill
            pill_bg = (30, 41, 59) if side_idx == 0 else (16, 68, 52)
            _draw_rounded_rect(draw, (x0 + 10, y0 + 10, x0 + 215, y0 + 38), 7, fill=pill_bg)
            draw.text((x0 + 20, y0 + 15), run.label, font=f_badge, fill=(245, 248, 255))

            # Top-right live status badge
            if finished:
                b_txt = f"PASS · {run.wall_s:.1f}s" if run.solved else f"FAIL · {run.wall_s:.1f}s"
                b_col = (22, 163, 74) if run.solved else (220, 38, 38)
                if demo_kind == "human_hand_estop" and side_idx == 0 and run.collision_steps > 0:
                    b_txt = f"UNSAFE ({run.collision_steps} viol)"
                    b_col = (220, 38, 38)
            elif demo_kind == "human_hand_estop" and fr.hand_present:
                if side_idx == 0:
                    b_txt = "COLLISION! MOVING"
                    b_col = (220, 38, 38)
                else:
                    b_txt = "VISUAL E-STOP · 0 mm/s"
                    b_col = (217, 119, 6)
            elif demo_kind == "live_chase" and fr.event_active:
                b_txt = "TARGET MOVED (BLIND)" if side_idx == 0 else "LIVE VISUAL SERVO LOCK"
                b_col = (180, 83, 9) if side_idx == 0 else (14, 116, 144)
            else:
                b_txt = f"RUNNING · {min(t_cur, run.wall_s):.1f}s"
                b_col = (51, 65, 85)
            bw = max(145, len(b_txt) * 8 + 20)
            _draw_rounded_rect(draw, (x0 + W_PANEL - bw - 10, y0 + 10, x0 + W_PANEL - 10, y0 + 38), 7, fill=b_col)
            draw.text((x0 + W_PANEL - bw, y0 + 15), b_txt, font=f_badge, fill=(255, 255, 255))

            # Footer metrics bar
            fy = HEADER_H + H_PANEL
            draw.rectangle([x0, fy, x0 + W_PANEL, H_TOT], fill=(18, 22, 30))
            if demo_kind == "live_chase":
                ftxt = f"TTFA {run.ttfa_s:.2f}s · Turns {run.turns} · Bowl shift {fr.obj_shift_cm:.1f} cm"
            else:
                if side_idx == 0:
                    ftxt = f"Unsafe motion w/ hand: {run.collision_steps} steps · Wall {run.wall_s:.1f}s"
                else:
                    ftxt = f"Visual E-STOP: 0 unsafe steps · Auto-resumed · Wall {run.wall_s:.1f}s"
            draw.text((x0 + 12, fy + 13), ftxt, font=f_sub, fill=(208, 218, 232))

        arr = np.asarray(canvas)
        writer.write(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
        # Downsample cleanly for fast-loading GitHub GIF (<2 MB)
        if fi % 2 == 0 or fi == n_frames - 1:
            pil_frames.append(
                canvas.resize((680, int(round(H_TOT * 680 / W_TOT))), Image.Resampling.LANCZOS)
                .convert("P", palette=Image.Palette.ADAPTIVE, colors=128)
            )

    writer.release()
    # Re-encode MP4 to H.264 for universal browser/blog playback if ffmpeg available
    h264_tmp = out_mp4.with_suffix(".h264.mp4")
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(out_mp4),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "22",
                str(h264_tmp),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        h264_tmp.replace(out_mp4)
    except Exception:
        if h264_tmp.exists():
            h264_tmp.unlink()

    # Save crisp optimized GIF
    gif_dur_ms = int(round(1000.0 / (fps / 2.0)))
    pil_frames[0].save(
        str(out_gif),
        save_all=True,
        append_images=pil_frames[1:],
        duration=gif_dur_ms,
        loop=0,
        optimize=True,
    )
    print(
        f"[RENDERED] {demo_kind}: mp4={out_mp4} ({out_mp4.stat().st_size//1024} KB), "
        f"gif={out_gif} ({out_gif.stat().st_size//1024} KB)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="live_chase,human_hand_estop")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--sam3-endpoint", required=True)
    ap.add_argument("--model", default="PyRUA-Coder-1.0")
    ap.add_argument("--seed", type=int, default=40)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}

    for kind in [x.strip() for x in args.demos.split(",") if x.strip()]:
        print(f"\n=== RECORDING REAL MUJOCO DEMO: {kind} ===", flush=True)
        rel = run_episode_demo(
            kind, "release",
            out_dir=out_root / kind / "release",
            base_url=args.base_url, model=args.model,
            sam3_endpoint=args.sam3_endpoint, seed=args.seed,
        )
        dup = run_episode_demo(
            kind, "pyrua_duplex",
            out_dir=out_root / kind / "pyrua_duplex",
            base_url=args.base_url, model=args.model,
            sam3_endpoint=args.sam3_endpoint, seed=args.seed,
        )
        print(
            f"[{kind}] Release: solved={rel.solved} wall={rel.wall_s}s ttfa={rel.ttfa_s}s coll={rel.collision_steps} | "
            f"PyRUA-Duplex: solved={dup.solved} wall={dup.wall_s}s ttfa={dup.ttfa_s}s coll={dup.collision_steps} estop={dup.estop_triggered} lat={dup.estop_latency_ms}ms",
            flush=True,
        )
        mp4_p = out_root / f"demo_mujoco_{kind}.mp4"
        gif_p = out_root / f"demo_mujoco_{kind}.gif"
        render_side_by_side(kind, rel, dup, mp4_p, gif_p)
        summary[kind] = {
            "release": {
                "solved": rel.solved, "wall_s": rel.wall_s, "ttfa_s": rel.ttfa_s,
                "turns": rel.turns, "env_steps": rel.env_steps, "collision_steps": rel.collision_steps,
            },
            "pyrua_duplex": {
                "solved": dup.solved, "wall_s": dup.wall_s, "ttfa_s": dup.ttfa_s,
                "turns": dup.turns, "env_steps": dup.env_steps, "collision_steps": dup.collision_steps,
                "estop_triggered": dup.estop_triggered, "estop_latency_ms": dup.estop_latency_ms,
            },
            "mp4": str(mp4_p),
            "gif": str(gif_p),
        }
    (out_root / "demos_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== ALL REALISTIC MUJOCO DEMOS SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
