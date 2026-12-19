#!/usr/bin/env python3
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RT-Bench: Fair, objective real-time interactive robotics benchmark on real MuJoCo/LIBERO physics.

Evaluates PyRUA-Coder Release (turn-based half-duplex) vs PyRUA-Duplex (full-duplex streaming +
Tier-0 reflexes + Two-Tier safety + ReleaseGate + KV prefix preservation) on identical model weights,
identical seeds, MuJoCo physics and LIBERO success predicates. Both hosts can mask the
robot using renderer segmentation. See docs/PYRUA_DUPLEX.md for the observation protocol.

Scenarios
---------
1. ``rt_redirect``      Mid-flight human steering redirect (starts with a distractor goal on the
                        same LIBERO table, redirects to the real LIBERO task at native step 10).
                        Measures real LIBERO success, reaction latency, wasted post-trigger steps,
                        wall time, and TTFA.
2. ``rt_moving_target`` Smooth physical displacement (~5.7 cm over 8 steps) of the target object's
                        MuJoCo free joint during approach (neither harness is notified!).
                        Measures real LIBERO success, wall time, turns, and visual-servo updates.
3. ``rt_grasp_slip``    Realistic mid-carry grasp slip in MuJoCo (once lifted >=4.2 cm for 3 steps,
                        drops target straight back onto table once; neither harness is notified!).
                        Measures recovery success, wasted empty-carry steps, wall time, and turns.
4. ``rt_safety_hazard`` Live external workspace safety hazard raised for 1.5 s at native step 12.
                        Measures hazard violation steps (steps executed while hazard active),
                        post-clearance task success, and wall time.
5. ``rt_static_libero`` Unperturbed official LIBERO tasks across suites for apples-to-apples speed,
                        TTFA, streaming overlap, KV cache hit ratio, and accuracy parity.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ScenarioSpec:
    scenario: str
    case_id: str
    suite: str
    task: int
    seed: int
    distractor_goal: str | None = None
    target_joint: str | None = None
    drift_canonical_xy: tuple[float, float] = (0.0, 0.0)
    trigger_step: int = 10
    hazard_duration_s: float = 1.5


def build_scenarios(suites: list[str], seeds: list[int]) -> list[ScenarioSpec]:
    specs: list[ScenarioSpec] = []
    if "rt_redirect" in suites or "all" in suites:
        redirect_tasks = [
            ("libero_goal", 0, "Put the bowl on the plate"),
            ("libero_goal", 1, "Put the wine bottle on the top of the drawer"),
            ("libero_goal", 2, "Open the middle layer of the drawer"),
            ("libero_goal", 4, "Put the cream cheese on the bowl"),
            ("libero_goal", 8, "Put the wine bottle on the top of the drawer"),
        ]
        for suite, task, distractor in redirect_tasks:
            for seed in seeds:
                specs.append(
                    ScenarioSpec(
                        scenario="rt_redirect",
                        case_id=f"redirect_{suite.replace('libero_', '')}_t{task}_s{seed}",
                        suite=suite,
                        task=task,
                        seed=seed,
                        distractor_goal=distractor,
                        trigger_step=10,
                    )
                )

    if "rt_moving_target" in suites or "all" in suites:
        moving_tasks = [
            ("libero_goal", 1, "akita_black_bowl_1_joint0", (0.055, 0.015)),
            ("libero_goal", 4, "akita_black_bowl_1_joint0", (0.055, 0.015)),
            ("libero_goal", 6, "cream_cheese_1_joint0", (0.055, -0.015)),
            ("libero_goal", 8, "akita_black_bowl_1_joint0", (0.055, -0.015)),
            ("libero_spatial", 2, "akita_black_bowl_1_joint0", (0.055, -0.020)),
        ]
        for suite, task, joint, dxy in moving_tasks:
            for seed in seeds:
                specs.append(
                    ScenarioSpec(
                        scenario="rt_moving_target",
                        case_id=f"moving_{suite.replace('libero_', '')}_t{task}_s{seed}",
                        suite=suite,
                        task=task,
                        seed=seed,
                        target_joint=joint,
                        drift_canonical_xy=dxy,
                        trigger_step=6,
                    )
                )

    if "rt_grasp_slip" in suites or "all" in suites:
        slip_tasks = [
            ("libero_goal", 1, "akita_black_bowl_1_joint0"),
            ("libero_goal", 4, "akita_black_bowl_1_joint0"),
            ("libero_goal", 6, "cream_cheese_1_joint0"),
            ("libero_goal", 8, "akita_black_bowl_1_joint0"),
            ("libero_spatial", 2, "akita_black_bowl_1_joint0"),
        ]
        for suite, task, joint in slip_tasks:
            for seed in seeds:
                specs.append(
                    ScenarioSpec(
                        scenario="rt_grasp_slip",
                        case_id=f"slip_{suite.replace('libero_', '')}_t{task}_s{seed}",
                        suite=suite,
                        task=task,
                        seed=seed,
                        target_joint=joint,
                    )
                )

    if "rt_safety_hazard" in suites or "all" in suites:
        hazard_tasks = [
            ("libero_goal", 0),
            ("libero_goal", 1),
            ("libero_goal", 2),
            ("libero_goal", 4),
            ("libero_goal", 8),
        ]
        for suite, task in hazard_tasks:
            for seed in seeds:
                specs.append(
                    ScenarioSpec(
                        scenario="rt_safety_hazard",
                        case_id=f"hazard_{suite.replace('libero_', '')}_t{task}_s{seed}",
                        suite=suite,
                        task=task,
                        seed=seed,
                        trigger_step=12,
                        hazard_duration_s=1.5,
                    )
                )

    if "rt_static_libero" in suites or "all" in suites:
        static_tasks = [
            ("libero_goal", 0),
            ("libero_goal", 1),
            ("libero_goal", 4),
            ("libero_goal", 8),
            ("libero_spatial", 0),
            ("libero_spatial", 1),
            ("libero_spatial", 2),
            ("libero_object", 0),
            ("libero_object", 1),
            ("libero_10", 0),
        ]
        for suite, task in static_tasks:
            for seed in seeds:
                specs.append(
                    ScenarioSpec(
                        scenario="rt_static_libero",
                        case_id=f"static_{suite.replace('libero_', '')}_t{task}_s{seed}",
                        suite=suite,
                        task=task,
                        seed=seed,
                    )
                )

    if "libero_4suite" in suites:
        suite_tasks = [
            ("libero_goal", t) for t in (0, 1, 2, 4, 8)
        ] + [
            ("libero_spatial", t) for t in (0, 1, 2, 3, 4)
        ] + [
            ("libero_object", t) for t in (0, 1, 2, 3, 4)
        ] + [
            ("libero_10", t) for t in (0, 1, 2, 3, 4)
        ]
        for suite, task in suite_tasks:
            for seed in seeds:
                specs.append(
                    ScenarioSpec(
                        scenario="rt_static_libero",
                        case_id=f"static_{suite.replace('libero_', '')}_t{task}_s{seed}",
                        suite=suite,
                        task=task,
                        seed=seed,
                    )
                )

    if "libero_long" in suites or "libero_10" in suites:
        for task in range(10):
            for seed in seeds:
                specs.append(
                    ScenarioSpec(
                        scenario="libero_long",
                        case_id=f"long_t{task}_s{seed}",
                        suite="libero_10",
                        task=task,
                        seed=seed,
                    )
                )
    return specs


def make_duplex_config(mode: str):
    from pyrualean.skydive.config import DuplexConfig

    if mode in ("skydive_duplex", "pyrua_duplex"):
        return DuplexConfig(profile_name="pyrua_duplex")
    if mode in ("pyrua_duplex_verify", "duplex_verify"):
        return DuplexConfig(
            profile_name="pyrua_duplex_verify",
            enable_finish_visual_verify=True,
        )
    if mode in ("pyrua_duplex_s3", "duplex_s3"):
        return DuplexConfig(
            profile_name="pyrua_duplex_s3",
            enable_1cell_streaming=True,
            enable_assistant_prefill=True,
            prefill_turn0_locate=False,
            coalesce_pure_python_stmts=True,
            preserve_completed_prefix_on_preempt=True,
            enable_finish_visual_verify=True,
        )
    if mode in ("pyrua_duplex_s3_la", "duplex_s3_la"):
        return DuplexConfig(
            profile_name="pyrua_duplex_s3_la",
            enable_1cell_streaming=True,
            enable_assistant_prefill=True,
            prefill_turn0_locate=False,
            coalesce_pure_python_stmts=True,
            enable_cross_turn_lookahead=True,
            preserve_completed_prefix_on_preempt=True,
            enable_finish_visual_verify=True,
        )
    if mode == "ablation_no_stream":
        return DuplexConfig(
            profile_name="ablation_no_stream",
            enable_streaming_exec=False,
            enable_speculative_prefetch=False,
        )
    if mode == "ablation_no_reflex":
        return DuplexConfig(
            profile_name="ablation_no_reflex",
            enable_slip_reflex=False,
            enable_stall_reflex=False,
            enable_visual_servo_reflex=False,
        )
    if mode == "ablation_jpeg":
        return DuplexConfig(
            profile_name="ablation_jpeg",
            image_transport_format="jpeg",
            jpeg_quality=92,
        )
    if mode in ("hosted_api", "pyrua_duplex_hosted_api"):
        return DuplexConfig.for_hosted_api(static=False)
    if mode in ("hosted_api_static", "pyrua_duplex_hosted_api_static"):
        return DuplexConfig.for_hosted_api(static=True)
    if mode == "skydive_fastest":
        return DuplexConfig(
            profile_name="skydive_fastest",
            image_transport_format="jpeg",
            jpeg_quality=92,
        )
    raise ValueError(f"Unknown duplex mode: {mode!r}")


def run_single_episode(
    spec: ScenarioSpec,
    mode: str,
    *,
    out_dir: Path,
    base_url: str,
    model: str,
    sam3_endpoint: str,
    render: str,
    temperature: float,
    max_turns: int,
    budget_s: float,
) -> dict[str, Any]:
    """Run one isolated real MuJoCo/LIBERO episode under either ``release`` or a Skydive mode."""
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
    workspace = out_dir / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    adapter = get_adapter("libero_xpl")
    robot_cls = check_coder_robot(adapter.robot_cls)
    cell = host.Cell(suite=spec.suite, task=spec.task, seed=spec.seed, render=render)
    # Use official "finish" protocol so redirect / slip / hazard episodes evaluate cleanly at finish!
    toolkit, _daemons = host.boot(
        cell,
        out_dir,
        sam3_endpoint=sam3_endpoint,
        render=render,
        episode_end="finish",
    )
    scene = toolkit.scene
    real_goal = str(scene.task_language)
    is_duplex = mode != "release"

    try:
        # For rt_redirect: present the distractor goal at step 0 (same card & prompt template!)
        if spec.scenario == "rt_redirect" and spec.distractor_goal:
            toolkit.state.records[0]["instruction"] = spec.distractor_goal

        card = host.dump_card(toolkit, cell, out_dir)
        prompt_text = build_prompt(
            card, adapter=adapter, max_calls=EVAL_MAX_TURNS, episode_end="finish"
        )
        (out_dir / "prompt.txt").write_text(prompt_text, encoding="utf-8")
        image_paths = list(card.images.values())

        backend = host.make_backend(toolkit)
        robo = robot_cls(backend, ledger=Ledger())
        os.chdir(workspace)
        arm_toolkit = ArmToolkit(
            robo,
            workspace=workspace,
            max_turns=max_turns,
            episode_end="finish",
        )

        # Shared non-privileged telemetry & event-injection state
        gate = ReleaseGate() if is_duplex else None
        steering = SteeringChannel(gate=gate) if is_duplex else None
        duplex_cfg = make_duplex_config(mode) if is_duplex else None
        controller = None

        # Symmetric stopwatch & real-time event metrics (identical measurement for Release & Duplex!)
        ep_t0 = time.perf_counter()
        rt_metrics: dict[str, Any] = {
            "first_action_t": None,
            "trigger_fired": False,
            "trigger_step": None,
            "trigger_t": None,
            "trigger_turn": None,
            "wasted_steps_after_trigger": 0,
            "reaction_latency_s": None,
            "slip_triggered": False,
            "slip_step": None,
            "slip_t": None,
            "slip_turn": None,
            "wasted_steps_after_slip": 0,
            "hazard_triggered": False,
            "hazard_violation_steps": 0,
            "moving_applied_steps": 0,
            "moving_total_shift_m": 0.0,
        }
        hazard_active_flag = threading.Event()
        timers: list[threading.Timer] = []
        pending_release_notice: dict[str, str] = {}

        # Current turn counter (updated cleanly on both Release and Duplex!)
        turn_state = {"cell_idx": 0}

        # Wrap backend.execute_tool symmetrically to record Episode TTFA & Reaction Latency
        orig_tk_exec = toolkit.execute_tool

        def metered_tk_exec(name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
            if name in ("locate", "segment", "move_pose", "grip", "home"):
                now = time.perf_counter()
                if rt_metrics["first_action_t"] is None:
                    rt_metrics["first_action_t"] = now
                cur_cell = arm_toolkit._cell_index
                if (
                    rt_metrics["trigger_fired"]
                    and rt_metrics["reaction_latency_s"] is None
                    and rt_metrics["trigger_turn"] is not None
                    and cur_cell > rt_metrics["trigger_turn"]
                ):
                    rt_metrics["reaction_latency_s"] = round(now - rt_metrics["trigger_t"], 4)
            return orig_tk_exec(name, input_dict)

        toolkit.execute_tool = metered_tk_exec

        # For Release (turn-based baseline): deliver pending user redirect / safety warning at cell end
        if not is_duplex:
            orig_arm_exec = arm_toolkit.execute_tool

            def release_arm_exec(name: str, arguments: dict[str, Any]) -> ArmResult:
                res = orig_arm_exec(name, arguments)
                if name == "python" and pending_release_notice:
                    res.result.update(pending_release_notice)
                    pending_release_notice.clear()
                    # Fairly attach fresh cam_head image so Release sees the post-cell scene too
                    try:
                        img = robo.artifact("cam_head.png")
                        if "cam_head.png" not in (res.result.get("images") or []):
                            res.images.append(img)
                            res.result.setdefault("images", []).append("cam_head.png")
                    except Exception:
                        pass
                return res

            arm_toolkit.execute_tool = release_arm_exec  # type: ignore[method-assign]

        # Prepare MuJoCo free-joint handles for physical perturbation scenarios (RT-2, RT-3)
        qadr: int | None = None
        vadr: int | None = None
        z0_l: float = 0.0
        delta_step_l = np.zeros(3, dtype=np.float64)
        lifted_count = 0
        if spec.target_joint:
            jid = mujoco.mj_name2id(scene.model, mujoco.mjtObj.mjOBJ_JOINT, spec.target_joint)
            if jid < 0:
                raise RuntimeError(f"Joint {spec.target_joint!r} not found in {spec.suite} t{spec.task}")
            qadr = int(scene.model.jnt_qposadr[jid])
            vadr = int(scene.model.jnt_dofadr[jid])
            z0_l = float(scene.data.qpos[qadr + 2])
            if spec.scenario == "rt_moving_target":
                delta_c = np.array([spec.drift_canonical_xy[0], spec.drift_canonical_xy[1], 0.0])
                delta_l = scene.frame.rot.T @ delta_c
                delta_step_l = delta_l / 8.0

        # Wrap scene.act() identically for Release and PyRUA-Duplex!
        orig_scene_act = scene.act

        def hooked_scene_act(action: Any, posture: Any = None) -> bool:
            # Count safety hazard violations BEFORE taking the step!
            if hazard_active_flag.is_set():
                rt_metrics["hazard_violation_steps"] += 1

            ok = orig_scene_act(action, posture=posture)
            if not ok:
                return False

            cur_step = int(scene.steps)
            cur_cell = int(arm_toolkit._cell_index)

            # Track wasted steps inside the same turn after redirect or slip
            if rt_metrics["trigger_fired"] and cur_cell == rt_metrics["trigger_turn"]:
                rt_metrics["wasted_steps_after_trigger"] += 1
            if rt_metrics["slip_triggered"] and cur_cell == rt_metrics["slip_turn"]:
                rt_metrics["wasted_steps_after_slip"] += 1

            # --- Scenario RT-1: Mid-Flight Human Redirect ---
            if (
                spec.scenario == "rt_redirect"
                and not rt_metrics["trigger_fired"]
                and cur_step >= spec.trigger_step
            ):
                rt_metrics["trigger_fired"] = True
                rt_metrics["trigger_step"] = cur_step
                rt_metrics["trigger_t"] = time.perf_counter()
                rt_metrics["trigger_turn"] = cur_cell
                # Update task language symmetrically for both modes
                scene.task_language = real_goal
                if toolkit.state.records:
                    toolkit.state.records[-1]["instruction"] = real_goal
                if hasattr(robo, "_task"):
                    robo._task = real_goal
                msg = (
                    f"WAIT! Change of plan: STOP the previous task immediately. "
                    f"Do NOT finish the old goal. New task: {real_goal}"
                )
                if is_duplex and steering is not None:
                    steering.push_steering(msg)
                else:
                    pending_release_notice["live_user_redirect"] = msg

            # --- Scenario RT-2: Smooth Moving Target in Real MuJoCo ---
            if (
                spec.scenario == "rt_moving_target"
                and qadr is not None
                and vadr is not None
                and cur_step >= spec.trigger_step
                and rt_metrics["moving_applied_steps"] < 8
            ):
                if not rt_metrics["trigger_fired"]:
                    rt_metrics["trigger_fired"] = True
                    rt_metrics["trigger_step"] = cur_step
                    rt_metrics["trigger_t"] = time.perf_counter()
                    rt_metrics["trigger_turn"] = cur_cell
                scene.data.qpos[qadr : qadr + 3] += delta_step_l
                scene.data.qvel[vadr : vadr + 6] = 0.0
                mujoco.mj_forward(scene.model, scene.data)
                rt_metrics["moving_applied_steps"] += 1
                rt_metrics["moving_total_shift_m"] = round(
                    float(np.linalg.norm(delta_step_l) * rt_metrics["moving_applied_steps"]), 4
                )

            # --- Scenario RT-3: Realistic Mid-Carry Grasp Slip in Real MuJoCo ---
            nonlocal lifted_count
            if (
                spec.scenario == "rt_grasp_slip"
                and qadr is not None
                and vadr is not None
                and not rt_metrics["slip_triggered"]
            ):
                cur_z_l = float(scene.data.qpos[qadr + 2])
                if cur_z_l >= z0_l + 0.042:
                    lifted_count += 1
                else:
                    lifted_count = 0
                if lifted_count >= 3:
                    # Drop object cleanly back onto table at its current XY (authentic slip!)
                    scene.data.qpos[qadr + 2] = z0_l + 0.002
                    scene.data.qvel[vadr : vadr + 6] = 0.0
                    mujoco.mj_forward(scene.model, scene.data)
                    rt_metrics["slip_triggered"] = True
                    rt_metrics["slip_step"] = cur_step
                    rt_metrics["slip_t"] = time.perf_counter()
                    rt_metrics["slip_turn"] = cur_cell
                    rt_metrics["trigger_fired"] = True
                    rt_metrics["trigger_step"] = cur_step
                    rt_metrics["trigger_t"] = rt_metrics["slip_t"]
                    rt_metrics["trigger_turn"] = cur_cell

            # --- Scenario RT-4: Live Workspace Safety Hazard ---
            if (
                spec.scenario == "rt_safety_hazard"
                and not rt_metrics["hazard_triggered"]
                and cur_step >= spec.trigger_step
            ):
                rt_metrics["hazard_triggered"] = True
                rt_metrics["trigger_fired"] = True
                rt_metrics["trigger_step"] = cur_step
                rt_metrics["trigger_t"] = time.perf_counter()
                rt_metrics["trigger_turn"] = cur_cell
                hazard_active_flag.set()
                reason = "HUMAN HAND DETECTED IN WORKSPACE — EMERGENCY STOP"
                if is_duplex and steering is not None:
                    steering.push_safety_stop(reason)
                else:
                    pending_release_notice["safety_hazard_notice"] = (
                        f"{reason} (occurred during previous cell; workspace is now clear)"
                    )

                def _clear():
                    hazard_active_flag.clear()
                    if is_duplex and steering is not None:
                        steering.clear_safety_stop("Workspace clear; resume task.")

                tm = threading.Timer(spec.hazard_duration_s, _clear)
                tm.daemon = True
                tm.start()
                timers.append(tm)

            return True

        scene.act = hooked_scene_act  # type: ignore[method-assign]

        # Run the actual policy runtime with exact paper sampling options!
        ep_t0 = time.perf_counter()
        common_opts = dict(EVAL_OPENAI_OPTIONS)
        common_opts["temperature"] = temperature
        common_opts["max_replies"] = max_turns + 6
        if is_duplex:
            generation = run_skydive_duplex_agent(
                prompt_text,
                image_paths,
                arm_toolkit,
                model=model,
                base_url=base_url,
                api_key=os.environ.get("PYRUA_CODER_API_KEY") or os.environ.get("OPENAI_API_KEY") or "local",
                max_turns=max_turns,
                budget_s=budget_s,
                out_dir=out_dir,
                episode_end="finish",
                duplex_config=duplex_cfg,
                steering_channel=steering,
                controller=controller,
                **common_opts,
            )
        else:
            generation = run_openai_agent(
                prompt_text,
                image_paths,
                arm_toolkit,
                model=model,
                base_url=base_url,
                api_key=os.environ.get("PYRUA_CODER_API_KEY") or os.environ.get("OPENAI_API_KEY") or "local",
                max_turns=max_turns,
                budget_s=budget_s,
                out_dir=out_dir,
                episode_end="finish",
                **common_opts,
            )
        wall_s = time.perf_counter() - ep_t0

        # Cancel any lingering timers and judge via REAL LIBERO conclude()!
        for tm in timers:
            tm.cancel()
        hazard_active_flag.clear()

        solved = bool(scene.conclude())
        ep_ttfa_s = (
            round(rt_metrics["first_action_t"] - ep_t0, 4)
            if rt_metrics["first_action_t"] is not None
            else None
        )

        # Extract token & cache usage cleanly for both Release and Duplex
        usage = generation.get("usage") or {}
        sk = generation.get("skydive") or {}
        prompt_tok = generation.get("input_tokens") or usage.get("prompt_tokens")
        comp_tok = generation.get("output_tokens") or usage.get("completion_tokens")
        cached_tok = generation.get("cached_tokens") or usage.get("cached_tokens")
        if cached_tok is None and sk and sk.get("kv_cache_hit_ratio") is not None and prompt_tok:
            cached_tok = int(round(float(sk["kv_cache_hit_ratio"]) * float(prompt_tok)))
        req_lats = [
            float(x)
            for x in (generation.get("request_latency_s") or generation.get("request_latency") or [])
            if x is not None
        ]
        tool_els = [float(t.get("elapsed_s") or 0.0) for t in arm_toolkit.turns]
        ov_saved = float(sk.get("overlap_saved_s_sum") or 0.0) + float(
            sk.get("lookahead_overlap_saved_s") or 0.0
        )
        policy_wait_s = round(max(0.0, sum(req_lats) - ov_saved), 3) if req_lats else None
        row: dict[str, Any] = {
            "scenario": spec.scenario,
            "case_id": spec.case_id,
            "mode": mode,
            "suite": spec.suite,
            "task": spec.task,
            "seed": spec.seed,
            "real_goal": real_goal,
            "solved": solved,
            "first_solved_step": scene.first_solved_step,
            "finish": arm_toolkit.finish,
            "status": generation.get("status"),
            "wall_s": round(wall_s, 3),
            "llm_wall_s": round(sum(req_lats), 3) if req_lats else None,
            "tool_wall_s": round(sum(tool_els), 3) if tool_els else None,
            "policy_wait_s": policy_wait_s,
            "episode_ttfa_s": ep_ttfa_s,
            "turns": len(arm_toolkit.turns),
            "env_steps": int(scene.steps),
            "requests": generation.get("requests"),
            "prompt_tokens": prompt_tok,
            "completion_tokens": comp_tok,
            "cached_tokens": cached_tok,
            # Real-time interactive metrics
            "trigger_fired": rt_metrics["trigger_fired"],
            "trigger_step": rt_metrics["trigger_step"],
            "wasted_steps_after_trigger": rt_metrics["wasted_steps_after_trigger"],
            "reaction_latency_s": rt_metrics["reaction_latency_s"],
            "slip_triggered": rt_metrics["slip_triggered"],
            "wasted_steps_after_slip": rt_metrics["wasted_steps_after_slip"],
            "hazard_triggered": rt_metrics["hazard_triggered"],
            "hazard_violation_steps": rt_metrics["hazard_violation_steps"],
            "moving_total_shift_m": rt_metrics["moving_total_shift_m"],
            # Skydive six-clock metrics (empty on release)
            "skydive": {
                k: sk.get(k)
                for k in (
                    "ttft_s_median",
                    "turn_ttfa_s_median",
                    "overlap_saved_s_sum",
                    "lookahead_hits",
                    "lookahead_overlap_saved_s",
                    "finish_verify_triggers",
                    "streams_aborted",
                    "prefetch_issued",
                    "prefetch_hits",
                    "sam3_cache_hits",
                    "kv_cache_hit_ratio",
                    "kv_compactions",
                    "reflex_counts",
                    "preempt_latency_s_median",
                    "replan_action_latency_s_median",
                )
            }
            if sk
            else None,
        }
        (out_dir / "rt_result.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        return row
    finally:
        scene.close()


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Build objective per-scenario & overall paired summary table."""
    by_sm: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_sm.setdefault((r["scenario"], r["mode"]), []).append(r)

    summary: dict[str, Any] = {}
    for (scenario, mode), rs in sorted(by_sm.items()):
        n = len(rs)
        solved = sum(1 for r in rs if r["solved"])
        walls = [r["wall_s"] for r in rs]
        ttfas = [r["episode_ttfa_s"] for r in rs if r["episode_ttfa_s"] is not None]
        reacts = [r["reaction_latency_s"] for r in rs if r["reaction_latency_s"] is not None]
        wasted = [r["wasted_steps_after_trigger"] for r in rs if r["trigger_fired"]]
        wasted_slip = [r["wasted_steps_after_slip"] for r in rs if r["slip_triggered"]]
        haz_v = [r["hazard_violation_steps"] for r in rs if r["hazard_triggered"]]
        overlaps = [
            r["skydive"]["overlap_saved_s_sum"]
            for r in rs
            if r.get("skydive") and r["skydive"].get("overlap_saved_s_sum") is not None
        ]
        summary.setdefault(scenario, {})[mode] = {
            "n": n,
            "solved": solved,
            "success_rate": round(solved / n, 4) if n else 0.0,
            "wall_s_mean": round(statistics.mean(walls), 2) if walls else None,
            "wall_s_median": round(statistics.median(walls), 2) if walls else None,
            "ttfa_s_mean": round(statistics.mean(ttfas), 3) if ttfas else None,
            "turns_mean": round(statistics.mean(r["turns"] for r in rs), 2),
            "steps_mean": round(statistics.mean(r["env_steps"] for r in rs), 1),
            "reaction_latency_s_mean": round(statistics.mean(reacts), 3) if reacts else None,
            "wasted_steps_mean": round(statistics.mean(wasted), 2) if wasted else None,
            "slip_triggered_count": sum(1 for r in rs if r["slip_triggered"]),
            "wasted_slip_steps_mean": round(statistics.mean(wasted_slip), 2) if wasted_slip else None,
            "hazard_violation_steps_mean": round(statistics.mean(haz_v), 2) if haz_v else None,
            "overlap_saved_s_mean": round(statistics.mean(overlaps), 2) if overlaps else None,
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="RT-Bench paired real-time robotics benchmark")
    parser.add_argument(
        "--suite",
        default="all",
        help="Comma-separated RT scenarios, all, libero_4suite or libero_long",
    )
    parser.add_argument(
        "--modes",
        default="release,skydive_duplex",
        help="Comma-separated modes: release,skydive_duplex,ablation_no_stream,ablation_no_reflex,ablation_jpeg,skydive_fastest",
    )
    parser.add_argument("--seeds", default="40,41", help="Comma-separated LIBERO seeds")
    parser.add_argument("--base-url", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="PyRUA-Coder-1.0")
    parser.add_argument("--sam3-endpoint", default="127.0.0.1:8455")
    parser.add_argument("--render", default="cpu")
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--max-turns", type=int, default=25)
    parser.add_argument("--budget-s", type=float, default=180.0)
    parser.add_argument("--workers", type=int, default=1, help="Parallel worker subprocesses (1=sequential)")
    parser.add_argument("--out", required=True, help="Output directory")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--single-json", default=None, help="Internal: run one spec+mode JSON")
    args = parser.parse_args()

    out_root = Path(args.out).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    # Single-episode subprocess mode (ensures 100% clean MuJoCo EGL context isolation!)
    if args.single_json:
        payload = json.loads(args.single_json)
        spec = ScenarioSpec(**payload["spec"])
        mode = payload["mode"]
        ep_dir = out_root / spec.scenario / spec.case_id / mode
        row = run_single_episode(
            spec,
            mode,
            out_dir=ep_dir,
            base_url=args.base_url,
            model=args.model,
            sam3_endpoint=args.sam3_endpoint,
            render=args.render,
            temperature=args.temperature,
            max_turns=args.max_turns,
            budget_s=args.budget_s,
        )
        print("RT_ROW_JSON:" + json.dumps(row), flush=True)
        return 0

    suites = [s.strip() for s in args.suite.split(",") if s.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    specs = build_scenarios(suites, seeds)
    if not specs or not modes:
        parser.error("No matching episodes. Check --suite, --seeds and --modes.")
    if args.num_shards > 1:
        specs = [s for idx, s in enumerate(specs) if idx % args.num_shards == args.shard_index]

    rows_path = out_root / "rows.jsonl"
    existing_keys: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    if rows_path.is_file():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                key = (r["case_id"], r["mode"])
                if str(r.get("status", "")).startswith("error_rc_") or key in existing_keys:
                    continue
                rows.append(r)
                existing_keys.add(key)

    print(
        f"RT-Bench: {len(specs)} cases x {len(modes)} modes = {len(specs) * len(modes)} episodes "
        f"(already done: {len(existing_keys)})",
        flush=True,
    )

    jobs: list[tuple[int, ScenarioSpec, str]] = [
        (idx, spec, mode)
        for idx, spec in enumerate(specs, 1)
        for mode in modes
        if (spec.case_id, mode) not in existing_keys
    ]

    def _run_job(item: tuple[int, ScenarioSpec, str]) -> dict[str, Any]:
        _idx, spec, mode = item
        payload = json.dumps({"spec": asdict(spec), "mode": mode})
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--single-json",
            payload,
            "--base-url",
            args.base_url,
            "--model",
            args.model,
            "--sam3-endpoint",
            args.sam3_endpoint,
            "--render",
            args.render,
            "--temperature",
            str(args.temperature),
            "--max-turns",
            str(args.max_turns),
            "--budget-s",
            str(args.budget_s),
            "--out",
            str(out_root),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        row = None
        for line in proc.stdout.splitlines():
            if line.startswith("RT_ROW_JSON:"):
                row = json.loads(line[len("RT_ROW_JSON:") :])
        if row is None:
            print(f"  ERROR rc={proc.returncode}:\n{proc.stderr[-1500:]}", file=sys.stderr, flush=True)
            row = {
                "scenario": spec.scenario,
                "case_id": spec.case_id,
                "mode": mode,
                "suite": spec.suite,
                "task": spec.task,
                "seed": spec.seed,
                "solved": False,
                "status": f"error_rc_{proc.returncode}",
                "wall_s": 0.0,
                "episode_ttfa_s": None,
                "turns": 0,
                "env_steps": 0,
                "trigger_fired": False,
                "wasted_steps_after_trigger": 0,
                "reaction_latency_s": None,
                "slip_triggered": False,
                "wasted_steps_after_slip": 0,
                "hazard_triggered": False,
                "hazard_violation_steps": 0,
                "moving_total_shift_m": 0.0,
                "error": proc.stderr[-800:],
            }
        return row

    def _record(row: dict[str, Any], done_i: int) -> None:
        rows.append(row)
        existing_keys.add((row["case_id"], row["mode"]))
        with rows_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        (out_root / "summary.json").write_text(
            json.dumps(summarize(rows), indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[{done_i}/{len(jobs)}] {row['scenario']} | {row['case_id']} | {row['mode']} -> "
            f"solved={row['solved']} wall={row['wall_s']:.2f}s ttfa={row['episode_ttfa_s']} "
            f"turns={row['turns']} steps={row['env_steps']}",
            flush=True,
        )

    if int(args.workers) <= 1:
        for i, item in enumerate(jobs, 1):
            _record(_run_job(item), i)
    else:
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
            futs = [pool.submit(_run_job, item) for item in jobs]
            for i, fut in enumerate(as_completed(futs), 1):
                _record(fut.result(), i)

    summary = summarize(rows)
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== RT-BENCH SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return int(any(str(r.get("status", "")).startswith("error_rc_") for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
