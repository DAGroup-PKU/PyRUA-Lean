#!/usr/bin/env python3
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Official LIBERO-MAX paired Base/Dynamic benchmark runner (Release vs PyRUA-Duplex).

Evaluates Official PyRUA-Coder Release (turn-based half-duplex) vs PyRUA-Duplex (full-duplex
streaming + Tier-0 reflexes + non-robot SceneChangeMonitor + non-privileged quality-gated
visual restoration + KV prefix cache preservation) on the official LIBERO-MAX Lite manifest
(arXiv:2609.36518) across all 8 mid-execution dynamic event families:

1. ``target_relocation``
2. ``receptacle_relocation``
3. ``obstacle_insertion``
4. ``distractor_burst``
5. ``camera_shift``
6. ``sensor_noise_onset``
7. ``illumination_switch``
8. ``visual_theme_switch``

Strictly fair protocol:
- Identical model weights (PyRUA-Coder-1.0) on identical SGLang server and SAM3 service;
- Identical official LIBERO-MAX ProSubstrateEnv + LiberoMujocoBackend + InterventionRuntime;
- Identical paired Base (control) and Dynamic (intervention) arms per case;
- Zero privileged event notifications or ground-truth leaks to either harness.
"""

from __future__ import annotations

import argparse
import random
import collections
import importlib.util
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

ALL_EVENTS = [
    "target_relocation",
    "receptacle_relocation",
    "obstacle_insertion",
    "distractor_burst",
    "camera_shift",
    "sensor_noise_onset",
    "illumination_switch",
    "visual_theme_switch",
]


def _patch_libero_pro_runtime(pro_repo: Path, pro_data: Path) -> dict[str, Any]:
    """Attach pinned LIBERO-MAX PRO robustness helpers & data roots onto ``liberopro``."""
    from pyrualean.hosts.libero_scene import libero_pro

    lib = libero_pro()
    pro_envs_dir = pro_repo / "libero" / "libero" / "envs"
    for modname in ("perturbation_config", "robustness_perturbations"):
        fq = f"libero.libero.envs.{modname}"
        if fq not in sys.modules:
            spec = importlib.util.spec_from_file_location(fq, str(pro_envs_dir / f"{modname}.py"))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Could not load {pro_envs_dir / f'{modname}.py'}")
            mod = importlib.util.module_from_spec(spec)
            sys.modules[fq] = mod
            spec.loader.exec_module(mod)
            setattr(lib["envs"], modname, mod)

    pro_pkg = pro_repo / "libero" / "libero"
    orig_get = getattr(lib["core"], "_orig_get_libero_path", lib["core"].get_libero_path)
    lib["core"]._orig_get_libero_path = orig_get
    overrides = {
        "bddl_files": str((pro_data / "bddl_files").resolve()),
        "init_states": str((pro_data / "init_files").resolve()),
        "assets": str((pro_pkg / "assets").resolve()),
        "datasets": str(pro_data.resolve()),
    }

    def patched_get(key: str) -> str:
        return overrides.get(key, orig_get(key))

    lib["core"].get_libero_path = patched_get
    return lib


def build_libero_max_scene(
    case: dict[str, Any],
    *,
    arm: str,
    pro_repo: Path,
    pro_data: Path,
    render: str = "cpu",
    end_on_success: bool = False,
    record_frames: bool = False,
) -> Any:
    """Construct a ``LiberoScene``-compatible official LIBERO-MAX environment wrapper."""
    import mujoco
    from libero_max.libero_backend import LiberoMujocoBackend
    from libero_max.pro_runtime import ProSubstrateEnv
    from libero_max.runtime import InterventionRuntime, TriggerContext
    from libero_max.substrate import load_case_task, variant_path
    from pyrualean.hosts.libero_scene import (
        ARM,
        HEAD_CAMERA,
        IMAGE_COLS,
        IMAGE_ROWS,
        SETTLE_ACTIONS,
        Frame,
        LiberoScene,
        PandaKinematics,
        configure_rendering,
        suite_steps,
        surface_height,
    )

    render_mode = configure_rendering(render)
    lib = _patch_libero_pro_runtime(pro_repo, pro_data)

    task_obj, inits = load_case_task(case, lib["bench"])
    variant = case.get("substrate_variant")
    if variant and variant.get("benchmark") == "LIBERO-PRO":
        bddl = str(variant_path(lib["core"].get_libero_path("bddl_files"), variant["bddl_file"]))
    else:
        bddl = os.path.join(
            lib["core"].get_libero_path("bddl_files"),
            task_obj.problem_folder,
            task_obj.bddl_file,
        )

    init_idx = int(case.get("init_state_index", 0))
    policy_seed = int(case.get("policy_seed", 0))
    suite_name = str(case["task_suite_name"])
    task_id = int(case.get("task_index", 0))

    raw_env = None
    env = None
    for attempt in range(1, 11):
        try:
            det_seed = policy_seed + (attempt - 1)
            random.seed(det_seed)
            np.random.seed(det_seed)
            raw_env = lib["envs"].OffScreenRenderEnv(
                bddl_file_name=bddl,
                use_camera_obs=False,
                camera_heights=IMAGE_ROWS,
                camera_widths=IMAGE_COLS,
                horizon=100000,
            )
            env = ProSubstrateEnv(raw_env, case) if variant else raw_env
            env.seed(det_seed)
            env.reset()
            break
        except Exception as exc:
            if raw_env is not None:
                try:
                    raw_env.close()
                except Exception:
                    pass
            if "Cannot place all objects" not in str(exc) or attempt == 10:
                raise
    assert env is not None and raw_env is not None
    random.seed(policy_seed)
    np.random.seed(policy_seed)
    env.seed(policy_seed)
    env.set_init_state(inits[init_idx])

    backend = LiberoMujocoBackend(env)
    runtime = InterventionRuntime(case["scenario"], backend)
    runtime.reset(str(task_obj.language))
    setup_events = runtime.apply_setup()

    # Official LiberoScene settle steps (15 open-gripper zero actions, identical for both arms!)
    for _ in range(SETTLE_ACTIONS):
        raw_env.step(np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]))

    class LiberoMaxScene(LiberoScene):
        """Official LIBERO-MAX scene exposing the exact ``LiberoScene`` host interface."""

        def __init__(self) -> None:
            self.render_mode = render_mode
            self.mujoco = mujoco
            self.suite_name = suite_name
            self.task_id = task_id
            self.seed = policy_seed
            self.rows, self.cols = IMAGE_ROWS, IMAGE_COLS
            self.task_name = str(task_obj.name)
            self.task_language = str(task_obj.language)
            self.bddl = bddl
            self.trial = init_idx
            self.limit = suite_steps(suite_name)
            self.env = raw_env
            self.pro_env = env
            self.rs = raw_env.env
            self.sim = self.rs.sim
            self.model = self.sim.model._model
            self.data = self.sim.data._data
            self.robot = self.rs.robots[0]
            self.controller = self.robot.part_controllers[ARM]
            name_fn = lambda kind, n: mujoco.mj_name2id(self.model, kind, n)  # noqa: E731
            self._site = name_fn(mujoco.mjtObj.mjOBJ_SITE, "gripper0_right_grip_site")
            self._hand = name_fn(mujoco.mjtObj.mjOBJ_BODY, "robot0_right_hand")
            base = name_fn(mujoco.mjtObj.mjOBJ_BODY, self.robot.robot_model.root_body)
            self._fingers = [
                self.model.jnt_qposadr[
                    name_fn(mujoco.mjtObj.mjOBJ_JOINT, f"gripper0_right_finger_joint{i}")
                ]
                for i in (1, 2)
            ]
            self.robot_bodies = self._robot_bodies()
            movable = {
                i
                for i in range(self.model.nbody)
                if self.model.body_jntnum[i] and int(self.model.body_parentid[i]) == 0
            }
            centre = self.data.xpos[base][:2] + self.data.xmat[base].reshape(3, 3)[:2, 0] * 0.66
            table = surface_height(self.model, self.data, centre, self.robot_bodies | movable)
            self.base_rot = self.data.xmat[base].reshape(3, 3).copy()
            self.frame = Frame.of(self.data.xpos[base].copy(), self.base_rot, table)
            if HEAD_CAMERA == "robot_side":
                self._place_head_camera()
            self.kin = PandaKinematics(
                self.model, self.data, self.frame, tip_keep_m=0.002, joint_keep_m=0.015
            )
            self.start_joints = self.joints().copy()
            self.controller.update_initial_joints(self.start_joints)
            self._posture = self.start_joints.copy()
            self.open_gap = self.finger_gap()
            self.steps = 0
            self.solved = False
            self.end_on_success = bool(end_on_success)
            self.first_solved_step: int | None = None
            self.concluded = False
            self.actions: list[list[float]] = []

            # Official LIBERO-MAX runtime state
            self.lm_arm = arm
            self.lm_case = case
            self.lm_scenario = case["scenario"]
            self.lm_backend = backend
            self.lm_runtime = runtime
            self.lm_setup_events = setup_events
            self.lm_events: list[dict[str, Any]] = []
            self.lm_trigger_step: int | None = None
            self.lm_trigger_wall_t: float | None = None
            self.record_frames = bool(record_frames)
            self.recorded_frames: list[tuple[float, int, np.ndarray]] = []
            self._ep_start_t = time.perf_counter()

        def view(self, camera: str) -> dict[str, Any]:
            v = super().view(camera)
            rgb = v["color"]
            # Apply PRO static observation perturbation (if any) and LIBERO-MAX dynamic
            # sensor/brightness perturbation symmetrically to the rendered RGB!
            if hasattr(self.pro_env, "transform_observation"):
                obs = self.pro_env.transform_observation({"agentview_image": rgb})
                rgb = obs["agentview_image"]
            if self.lm_runtime.applied:
                obs = self.lm_backend.transform_observation({"agentview_image": rgb})
                rgb = obs["agentview_image"]
            v["color"] = np.ascontiguousarray(rgb)
            return v

        def _maybe_record(self, force: bool = False) -> None:
            if not self.record_frames:
                return
            if force or (self.steps % 2 == 0):
                try:
                    v = self.view("cam_head")
                    self.recorded_frames.append(
                        (time.perf_counter() - self._ep_start_t, int(self.steps), v["color"].copy())
                    )
                except Exception:
                    pass

        def act(self, action: Any, posture: Any = None) -> bool:
            ok = super().act(action, posture=posture)
            if not ok:
                return False

            # Evaluate official LIBERO-MAX trigger after every native physics step!
            if self.lm_arm == "dynamic" and not self.lm_runtime.applied and not self.over():
                trigger = self.lm_scenario["trigger"]
                ttype = trigger["type"]
                tval = trigger["value"]
                obs_min = {"robot0_eef_pos": np.asarray(self.data.site_xpos[self._site], dtype=np.float64).copy()}
                trigger_events: frozenset[str] = frozenset()
                try:
                    if ttype == "on_proximity":
                        dist = self.lm_backend.distance_to_entity(obs_min, tval)
                        if dist <= float(trigger["distance_m"]):
                            trigger_events = frozenset({f"proximity:{tval}"})
                    elif ttype == "after_grasp":
                        if self.lm_backend.is_grasping(trigger.get("target_entity", tval)):
                            trigger_events = frozenset({f"grasp:{tval}"})
                    elif ttype == "before_grasp":
                        if not self.lm_backend.is_grasping(trigger.get("target_entity", tval)):
                            if self.lm_backend.distance_to_entity(obs_min, tval) <= float(
                                trigger.get("distance_m", 0.18)
                            ):
                                trigger_events = frozenset({f"pregrasp:{tval}"})
                    elif ttype == "before_place":
                        if self.lm_backend.is_grasping(trigger.get("target_entity", tval)):
                            if self.lm_backend.distance_to_entity(obs_min, tval) <= float(
                                trigger["distance_m"]
                            ):
                                trigger_events = frozenset({f"preplace:{tval}"})
                except Exception:
                    trigger_events = frozenset()

                if trigger_events:
                    ev = self.lm_runtime.maybe_apply(
                        TriggerContext(
                            step=int(self.steps),
                            max_steps=int(self.limit),
                            events=trigger_events,
                        )
                    )
                    if ev is not None:
                        self.lm_trigger_step = int(self.steps)
                        self.lm_trigger_wall_t = time.perf_counter()
                        self.lm_events.append(ev)
                        self._maybe_record(force=True)
            self._maybe_record(force=False)
            return True

    scene = LiberoMaxScene()
    scene._maybe_record(force=True)
    return scene


def run_single_episode(
    case: dict[str, Any],
    *,
    arm: str,
    mode: str,
    out_dir: Path,
    base_url: str,
    model: str,
    sam3_endpoint: str,
    pro_repo: Path,
    pro_data: Path,
    render: str = "cpu",
    max_turns: int = 35,
    budget_s: float = 180.0,
    record_frames: bool = False,
    api_protocol: str = "qwen",
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
    episode_end: str = "evaluator",
) -> dict[str, Any]:
    """Run one official LIBERO-MAX episode under ``release`` or ``pyrua_duplex``."""
    from pyrualean._backend import Ledger
    from pyrualean.arms import ArmToolkit
    from pyrualean.harness import check_coder_robot
    from pyrualean.hosts import libero_dojo as host
    from pyrualean.hosts.libero_dojo_tools import LiberoToolkit
    from pyrualean.openai_runtime import estimate_api_cost_usd, run_openai_agent
    from pyrualean.play import EVAL_MAX_TURNS, EVAL_OPENAI_OPTIONS, build_prompt
    from pyrualean.robots import get_adapter
    from pyrualean.skydive.config import DuplexConfig
    from pyrualean.skydive.duplex_runtime import run_skydive_duplex_agent
    from pyrualean.skydive.safety import ReleaseGate
    from pyrualean.skydive.reflex import SteeringChannel

    out_dir.mkdir(parents=True, exist_ok=True)
    workspace = out_dir / "workspace"
    workspace.mkdir(parents=True, exist_ok=True)
    adapter = get_adapter("libero_xpl")
    robot_cls = check_coder_robot(adapter.robot_cls)

    end_on_success = episode_end == "evaluator"
    scene = build_libero_max_scene(
        case,
        arm=arm,
        pro_repo=pro_repo,
        pro_data=pro_data,
        render=render,
        end_on_success=end_on_success,
        record_frames=record_frames,
    )
    toolkit = LiberoToolkit(scene, host.sam3_client(sam3_endpoint, None), out_dir)
    is_duplex = mode != "release"

    try:
        cell = host.Cell(
            suite=str(case["task_suite_name"]),
            task=int(case.get("task_index", 0)),
            seed=int(case.get("policy_seed", 0)),
            render=render,
        )
        card = host.dump_card(toolkit, cell, out_dir)
        prompt_text = build_prompt(
            card, adapter=adapter, max_calls=EVAL_MAX_TURNS, episode_end=episode_end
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
            episode_end=episode_end,
        )

        ep_t0 = time.perf_counter()
        first_action_t: dict[str, float | None] = {"t": None}
        orig_tk_exec = toolkit.execute_tool

        def metered_exec(name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
            if name in ("locate", "segment", "move_pose", "grip", "home") and first_action_t["t"] is None:
                first_action_t["t"] = time.perf_counter()
            return orig_tk_exec(name, input_dict)

        toolkit.execute_tool = metered_exec

        extra_opts = dict(EVAL_OPENAI_OPTIONS)
        extra_opts["max_replies"] = max_turns + 6
        extra_opts["api_protocol"] = api_protocol
        if reasoning_effort:
            extra_opts["reasoning_effort"] = reasoning_effort
        if max_tokens and max_tokens > 0:
            extra_opts["max_tokens"] = int(max_tokens)
        elif api_protocol == "openai_tools" and reasoning_effort in ("high", "xhigh"):
            extra_opts["max_tokens"] = 16384
        api_key_val = os.environ.get("PYRUA_CODER_API_KEY") or os.environ.get("OPENAI_API_KEY", "local")
        if not is_duplex:
            generation = run_openai_agent(
                prompt_text=prompt_text,
                image_paths=image_paths,
                arm_toolkit=arm_toolkit,
                model=model,
                base_url=base_url,
                api_key=api_key_val,
                max_turns=max_turns,
                out_dir=out_dir,
                budget_s=budget_s,
                episode_end=episode_end,
                stop_on_success=end_on_success,
                **extra_opts,
            )
        else:
            if mode in ("hosted_api", "pyrua_duplex_hosted_api"):
                dcfg = DuplexConfig.for_hosted_api(
                    static=False,
                    enable_receptacle_visual_servo=True,
                    enable_quality_gated_restore=True,
                    visual_servo_stride=4,
                    kv_vision_hi=64 if api_protocol == "openai_tools" else 48,
                    kv_vision_lo=16,
                    kv_max_prompt_tokens=200000 if api_protocol == "openai_tools" else 128000,
                    profile_name="hosted_api_libero_max",
                )
            else:
                is_s3 = mode in ("pyrua_duplex_s3", "pyrua_duplex_s3_la")
                is_s3_la = mode == "pyrua_duplex_s3_la"
                dcfg = DuplexConfig(
                    enable_streaming_exec=True,
                    enable_stream_abort=True,
                    enable_speculative_prefetch=True,
                    enable_sam3_cache=True,
                    enable_async_step_io=True,
                    enable_steering_preemption=True,
                    enable_slip_reflex=True,
                    enable_stall_reflex=True,
                    enable_visual_servo_reflex=True,
                    enable_receptacle_visual_servo=True,
                    enable_scene_change_preempt=True,
                    enable_quality_gated_restore=True,
                    enable_1cell_streaming=is_s3,
                    enable_assistant_prefill=is_s3,
                    prefill_turn0_locate=False,
                    coalesce_pure_python_stmts=is_s3,
                    enable_cross_turn_lookahead=is_s3_la,
                    preserve_completed_prefix_on_preempt=is_s3,
                    enable_finish_visual_verify=(is_s3 or mode == "pyrua_duplex_verify"),
                    visual_servo_stride=4,
                    kv_vision_hi=64 if api_protocol == "openai_tools" else 48,
                    kv_vision_lo=16,
                    kv_max_prompt_tokens=200000 if api_protocol == "openai_tools" else 128000,
                    profile_name="pyrua_duplex_libero_max_s3" if is_s3 else "pyrua_duplex_libero_max",
                )
            gate = ReleaseGate()
            steering = SteeringChannel(gate=gate)
            generation = run_skydive_duplex_agent(
                prompt_text=prompt_text,
                image_paths=image_paths,
                arm_toolkit=arm_toolkit,
                model=model,
                base_url=base_url,
                api_key=api_key_val,
                max_turns=max_turns,
                out_dir=out_dir,
                budget_s=budget_s,
                episode_end=episode_end,
                stop_on_success=end_on_success,
                duplex_config=dcfg,
                steering_channel=steering,
                release_gate=gate,
                **extra_opts,
            )

        wall_s = time.perf_counter() - ep_t0
        finish_solved = bool(scene.conclude())
        any_solved = bool(scene.first_solved_step is not None or finish_solved)
        scene._maybe_record(force=True)

        sk = (generation.get("skydive") or {}) if isinstance(generation, dict) else {}
        usage = (generation.get("usage") or {}) if isinstance(generation, dict) else {}
        input_tokens = int(generation.get("input_tokens") or usage.get("input_tokens") or 0)
        output_tokens = int(generation.get("output_tokens") or usage.get("output_tokens") or 0)
        cached_tokens = int(
            generation.get("cached_input_tokens") or usage.get("cached_tokens") or 0
        )
        reasoning_tokens = int(generation.get("reasoning_output_tokens") or 0)
        est_cost = estimate_api_cost_usd(
            model,
            input_tokens=input_tokens,
            cached_input_tokens=cached_tokens,
            output_tokens=output_tokens,
        )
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
        row = {
            "case_id": case["case_id"],
            "change_type": case["scenario"]["change_type"],
            "change_family": case["scenario"].get("change_family"),
            "task_suite_name": case["task_suite_name"],
            "substrate_category": case.get("substrate_category"),
            "arm": arm,
            "mode": mode,
            "api_protocol": api_protocol,
            "reasoning_effort": reasoning_effort,
            "success": finish_solved,
            "any_solved": any_solved,
            "first_solved_step": scene.first_solved_step,
            "env_steps": int(scene.steps),
            "step_limit": int(scene.limit),
            "turns": len(arm_toolkit.turns),
            "requests": int(generation.get("requests", 0)),
            "wall_s": round(wall_s, 3),
            "llm_wall_s": round(sum(req_lats), 3) if req_lats else None,
            "tool_wall_s": round(sum(tool_els), 3) if tool_els else None,
            "policy_wait_s": policy_wait_s,
            "ttfa_s": round(first_action_t["t"] - ep_t0, 4) if first_action_t["t"] else None,
            "triggered": bool(scene.lm_runtime.applied),
            "trigger_step": scene.lm_trigger_step,
            "trigger_wall_s": round(scene.lm_trigger_wall_t - ep_t0, 3) if scene.lm_trigger_wall_t else None,
            "status": generation.get("status"),
            "errors": list(generation.get("errors") or []),
            "warnings": list(generation.get("warnings") or []),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cached_tokens": cached_tokens,
            "reasoning_tokens": reasoning_tokens,
            "est_cost_usd": est_cost,
            "reflex_counts": sk.get("reflex_counts") or {},
            "overlap_saved_s": ov_saved,
            "finish_verify_triggers": int(sk.get("finish_verify_triggers") or 0),
            "kv_cache_hit_ratio": sk.get("kv_cache_hit_ratio"),
            "language": scene.task_language,
        }
        (out_dir / "lm_result.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        if record_frames and scene.recorded_frames:
            np.savez_compressed(
                out_dir / "frames.npz",
                times=np.array([t for t, _, _ in scene.recorded_frames], dtype=np.float32),
                steps=np.array([s for _, s, _ in scene.recorded_frames], dtype=np.int32),
                frames=np.stack([f for _, _, f in scene.recorded_frames], axis=0),
            )
        return row
    finally:
        scene.close()


def select_cases(
    manifest_path: Path, *, source: str, events: list[str], per_event: int, case_ids: list[str]
) -> list[dict[str, Any]]:
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = data["cases"]
    if case_ids:
        wanted = set(case_ids)
        return [c for c in cases if c["case_id"] in wanted]
    if source == "pro":
        cases = [c for c in cases if c.get("substrate_variant", {}).get("benchmark") == "LIBERO-PRO"]
    elif source == "plus":
        cases = [c for c in cases if not c.get("substrate_variant")]
    wanted_events = set(events)
    counts: dict[str, int] = collections.defaultdict(int)
    selected: list[dict[str, Any]] = []
    # Interleave across all selected events so early progress covers every event type!
    buckets: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for c in cases:
        ct = c["scenario"]["change_type"]
        if ct in wanted_events and len(buckets[ct]) < per_event:
            buckets[ct].append(c)
    for idx in range(per_event):
        for ev in events:
            if idx < len(buckets[ev]):
                selected.append(buckets[ev][idx])
    return selected


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {"total_episodes": len(rows), "by_mode": {}, "by_event": {}}
    modes = sorted({r["mode"] for r in rows})
    events = sorted({r["change_type"] for r in rows})

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"n": 0}
        walls = [r["wall_s"] for r in sub if r.get("wall_s") is not None]
        ttfas = [r["ttfa_s"] for r in sub if r.get("ttfa_s") is not None]
        costs = [r["est_cost_usd"] for r in sub if r.get("est_cost_usd") is not None]
        in_toks = sum(int(r.get("input_tokens") or 0) for r in sub)
        cache_toks = sum(int(r.get("cached_tokens") or 0) for r in sub)
        out_toks = sum(int(r.get("output_tokens") or 0) for r in sub)
        reas_toks = sum(int(r.get("reasoning_tokens") or 0) for r in sub)
        err_eps = sum(1 for r in sub if r.get("errors") or str(r.get("status", "")).startswith(("error", "worker_error")))
        return {
            "n": len(sub),
            "sr": round(sum(1 for r in sub if r.get("success")) / len(sub), 4),
            "any_sr": round(sum(1 for r in sub if r.get("any_solved")) / len(sub), 4),
            "triggered_rate": round(sum(1 for r in sub if r.get("triggered")) / len(sub), 4),
            "wall_s_mean": round(statistics.mean(walls), 2) if walls else None,
            "wall_s_median": round(statistics.median(walls), 2) if walls else None,
            "ttfa_s_mean": round(statistics.mean(ttfas), 3) if ttfas else None,
            "ttfa_s_median": round(statistics.median(ttfas), 3) if ttfas else None,
            "turns_mean": round(statistics.mean(r["turns"] for r in sub), 2),
            "steps_mean": round(statistics.mean(r["env_steps"] for r in sub), 1),
            "error_episodes": err_eps,
            "input_tokens_sum": in_toks,
            "cached_tokens_sum": cache_toks,
            "output_tokens_sum": out_toks,
            "reasoning_tokens_sum": reas_toks,
            "est_cost_usd_sum": round(sum(costs), 4) if costs else None,
            "est_cost_usd_mean": round(statistics.mean(costs), 4) if costs else None,
        }

    for mode in modes:
        base_rows = [r for r in rows if r["mode"] == mode and r["arm"] == "base"]
        dyn_rows = [r for r in rows if r["mode"] == mode and r["arm"] == "dynamic"]
        b_agg = _agg(base_rows)
        d_agg = _agg(dyn_rows)
        out["by_mode"][mode] = {
            "base": b_agg,
            "dynamic": d_agg,
            "paired_delta_sr": round((d_agg.get("sr", 0.0) - b_agg.get("sr", 0.0)), 4)
            if base_rows and dyn_rows
            else None,
        }

    for ev in events:
        out["by_event"][ev] = {}
        for mode in modes:
            b = _agg([r for r in rows if r["change_type"] == ev and r["mode"] == mode and r["arm"] == "base"])
            d = _agg([r for r in rows if r["change_type"] == ev and r["mode"] == mode and r["arm"] == "dynamic"])
            out["by_event"][ev][mode] = {
                "base_sr": b.get("sr"),
                "dynamic_sr": d.get("sr"),
                "delta_sr": round(d["sr"] - b["sr"], 4) if b.get("n") and d.get("n") else None,
                "n_base": b.get("n", 0),
                "n_dynamic": d.get("n", 0),
                "dynamic_wall_s": d.get("wall_s_mean"),
                "triggered_rate": d.get("triggered_rate"),
            }

    if "release" in out["by_mode"] and "pyrua_duplex" in out["by_mode"]:
        rb = out["by_mode"]["release"]["base"].get("wall_s_mean")
        db = out["by_mode"]["pyrua_duplex"]["base"].get("wall_s_mean")
        rd = out["by_mode"]["release"]["dynamic"].get("wall_s_mean")
        dd = out["by_mode"]["pyrua_duplex"]["dynamic"].get("wall_s_mean")
        out["comparison"] = {
            "base_sr_gain_pp": round(
                (
                    (out["by_mode"]["pyrua_duplex"]["base"].get("sr") or 0)
                    - (out["by_mode"]["release"]["base"].get("sr") or 0)
                )
                * 100.0,
                2,
            ),
            "dynamic_sr_gain_pp": round(
                (
                    (out["by_mode"]["pyrua_duplex"]["dynamic"].get("sr") or 0)
                    - (out["by_mode"]["release"]["dynamic"].get("sr") or 0)
                )
                * 100.0,
                2,
            ),
            "base_speedup_x": round(rb / db, 3) if rb and db else None,
            "dynamic_speedup_x": round(rd / dd, 3) if rd and dd else None,
        }
    return out


def _run_worker_subproc(
    script_path: Path,
    manifest_path: Path,
    case_id: str,
    arm: str,
    mode: str,
    out_dir: Path,
    args: argparse.Namespace,
    *,
    job_idx: int = 0,
) -> dict[str, Any]:
    """Run one episode in an isolated child process so MuJoCo EGL contexts stay 100% clean."""
    ep_dir = out_dir / "episodes" / f"{case_id}__{arm}__{mode}"
    renders = [r.strip() for r in str(args.render).split(",") if r.strip()] or ["cpu"]
    sam3s = [s.strip() for s in str(args.sam3_endpoint).split(",") if s.strip()] or [""]
    chosen_render = renders[job_idx % len(renders)]
    chosen_sam3 = sam3s[job_idx % len(sam3s)]
    cmd = [
        sys.executable,
        str(script_path),
        "--worker-case",
        case_id,
        "--worker-arm",
        arm,
        "--worker-mode",
        mode,
        "--worker-out",
        str(ep_dir),
        "--manifest",
        str(manifest_path),
        "--pro-repo",
        str(args.pro_repo),
        "--pro-data",
        str(args.pro_data),
        "--base-url",
        args.base_url,
        "--model",
        args.model,
        "--sam3-endpoint",
        chosen_sam3,
        "--render",
        chosen_render,
        "--max-turns",
        str(args.max_turns),
        "--budget-s",
        str(args.budget_s),
        "--api-protocol",
        str(args.api_protocol),
        "--episode-end",
        str(args.episode_end),
    ]
    if args.reasoning_effort:
        cmd.extend(["--reasoning-effort", str(args.reasoning_effort)])
    if args.max_tokens:
        cmd.extend(["--max-tokens", str(args.max_tokens)])
    if args.record_frames:
        cmd.append("--record-frames")
    env = dict(os.environ)
    shards = int(getattr(args, "cache_shards", 0) or 0)
    if shards > 1 and not env.get("PYRUALEAN_PROMPT_CACHE_KEY"):
        shard_id = sum(ord(ch) for ch in case_id) % shards
        env["PYRUALEAN_PROMPT_CACHE_KEY"] = f"pyrua-lm-s{shard_id}"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=args.budget_s + 90, env=env)
    except subprocess.TimeoutExpired:
        return {
            "case_id": case_id,
            "change_type": "unknown",
            "arm": arm,
            "mode": mode,
            "success": False,
            "any_solved": False,
            "env_steps": 0,
            "turns": 0,
            "wall_s": float(args.budget_s),
            "triggered": False,
            "status": "worker_timeout",
            "error": f"worker exceeded subprocess timeout ({args.budget_s + 90}s)",
        }
    res_path = ep_dir / "lm_result.json"
    if proc.returncode == 0 and res_path.is_file():
        return json.loads(res_path.read_text(encoding="utf-8"))
    err = (proc.stderr or proc.stdout or "")[-800:]
    return {
        "case_id": case_id,
        "change_type": "unknown",
        "arm": arm,
        "mode": mode,
        "success": False,
        "any_solved": False,
        "env_steps": 0,
        "turns": 0,
        "wall_s": 0.0,
        "triggered": False,
        "status": f"worker_error_rc{proc.returncode}",
        "error": err,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Official LIBERO-MAX paired benchmark runner")
    parser.add_argument(
        "--manifest",
        default=os.environ.get("LIBERO_MAX_MANIFEST", ""),
        help="Path to libero_max_lite.json",
    )
    parser.add_argument(
        "--pro-repo",
        default=os.environ.get("LIBERO_MAX_PRO_REPO", ""),
        help="Path to pinned LIBERO-PRO checkout",
    )
    parser.add_argument(
        "--pro-data",
        default=os.environ.get("LIBERO_MAX_PRO_DATA", ""),
        help="Path to downloaded LIBERO-Pro dataset (bddl_files + init_files)",
    )
    parser.add_argument("--source", default="pro", choices=("pro", "plus", "all"))
    parser.add_argument("--events", default=",".join(ALL_EVENTS))
    parser.add_argument("--per-event", type=int, default=5)
    parser.add_argument("--case-ids", default="")
    parser.add_argument("--arms", default="base,dynamic")
    parser.add_argument("--modes", default="release,pyrua_duplex")
    parser.add_argument("--base-url", default=os.environ.get("PYRUALEAN_BASE_URL", "http://127.0.0.1:30000/v1"))
    parser.add_argument("--model", default="PyRUA-Coder-1.0")
    parser.add_argument(
        "--api-protocol",
        choices=("qwen", "openai_tools"),
        default=os.environ.get("PYRUALEAN_API_PROTOCOL", "qwen"),
    )
    parser.add_argument(
        "--reasoning-effort",
        default=os.environ.get("PYRUALEAN_REASONING_EFFORT", ""),
    )
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument(
        "--episode-end",
        choices=("evaluator", "finish"),
        default=os.environ.get("PYRUALEAN_EPISODE_END", "evaluator"),
    )
    parser.add_argument("--sam3-endpoint", default=os.environ.get("PYRUALEAN_SAM3_ENDPOINT", "127.0.0.1:8455"))
    parser.add_argument("--render", default="cpu")
    parser.add_argument("--max-turns", type=int, default=35)
    parser.add_argument("--budget-s", type=float, default=180.0)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--cache-shards",
        type=int,
        default=0,
        help="Optional prompt_cache_key shard count (>1 spreads high-concurrency workers cleanly)",
    )
    parser.add_argument("--record-frames", action="store_true")
    parser.add_argument("--out", default="")
    # Internal single-episode worker flags
    parser.add_argument("--worker-case", default="")
    parser.add_argument("--worker-arm", default="")
    parser.add_argument("--worker-mode", default="")
    parser.add_argument("--worker-out", default="")
    args = parser.parse_args()

    manifest_path = Path(args.manifest).expanduser().resolve()
    pro_repo = Path(args.pro_repo).expanduser().resolve()
    pro_data = Path(args.pro_data).expanduser().resolve()
    if not manifest_path.is_file():
        parser.error("Set --manifest to the LIBERO-MAX Lite JSON manifest.")
    if not args.pro_repo or not (pro_repo / "libero/libero/envs/perturbation_config.py").is_file():
        parser.error("Set --pro-repo to the LIBERO-PRO checkout with robustness helpers.")
    if not args.pro_data or not all((pro_data / part).is_dir() for part in ("bddl_files", "init_files")):
        parser.error("Set --pro-data to the LIBERO-PRO data root with bddl_files and init_files.")
    if not args.worker_case and not args.out:
        parser.error("--out is required for a benchmark run.")

    if args.worker_case:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        case = next(c for c in data["cases"] if c["case_id"] == args.worker_case)
        run_single_episode(
            case,
            arm=args.worker_arm,
            mode=args.worker_mode,
            out_dir=Path(args.worker_out).expanduser().resolve(),
            base_url=args.base_url,
            model=args.model,
            sam3_endpoint=args.sam3_endpoint,
            pro_repo=pro_repo,
            pro_data=pro_data,
            render=args.render,
            max_turns=args.max_turns,
            budget_s=args.budget_s,
            record_frames=args.record_frames,
            api_protocol=args.api_protocol,
            reasoning_effort=args.reasoning_effort or None,
            max_tokens=args.max_tokens or None,
            episode_end=args.episode_end,
        )
        return 0

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    events = [e.strip() for e in args.events.split(",") if e.strip()]
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    case_ids = [c.strip() for c in args.case_ids.split(",") if c.strip()]

    cases = select_cases(
        manifest_path, source=args.source, events=events, per_event=args.per_event, case_ids=case_ids
    )
    if not cases:
        parser.error("No matching cases. Check the manifest, source, events and case IDs.")
    if args.num_shards > 1:
        cases = [c for idx, c in enumerate(cases) if idx % args.num_shards == args.shard_index]
    rows_path = out_dir / "rows.jsonl"
    rows: list[dict[str, Any]] = []
    done_keys: set[tuple[str, str, str]] = set()
    if rows_path.is_file():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                st = str(r.get("status", ""))
                if not st.startswith(("worker_error", "error")) and not r.get("errors"):
                    rows.append(r)
                    done_keys.add((r["case_id"], r["arm"], r["mode"]))

    jobs: list[tuple[dict[str, Any], str, str]] = []
    for c in cases:
        for arm in arms:
            for mode in modes:
                if (c["case_id"], arm, mode) not in done_keys:
                    jobs.append((c, arm, mode))

    print(
        f"LIBERO-MAX Bench: {len(cases)} cases x {len(arms)} arms x {len(modes)} modes "
        f"= {len(cases) * len(arms) * len(modes)} episodes (todo: {len(jobs)}, workers={args.workers})",
        flush=True,
    )

    script_path = Path(__file__).resolve()
    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = {
            pool.submit(
                _run_worker_subproc,
                script_path,
                manifest_path,
                c["case_id"],
                arm,
                mode,
                out_dir,
                args,
                job_idx=j_idx,
            ): (
                c,
                arm,
                mode,
            )
            for j_idx, (c, arm, mode) in enumerate(jobs)
        }
        for fut in as_completed(futs):
            c, arm, mode = futs[fut]
            row = fut.result()
            if row.get("change_type") == "unknown":
                row["change_type"] = c["scenario"]["change_type"]
            completed += 1
            rows.append(row)
            with rows_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            summary = summarize(rows)
            (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print(
                f"[{completed}/{len(jobs)}] {row['change_type']:21s} | {arm:7s} | {mode:12s} | "
                f"ok={str(row['success']):5s} | trig={str(row['triggered']):5s} | "
                f"wall={row['wall_s']:5.1f}s | turns={row['turns']:2d} | steps={row['env_steps']:3d} | "
                f"reflex={row.get('reflex_counts', {})}",
                flush=True,
            )

    summary = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== LIBERO-MAX SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return int(any(r.get("errors") or str(r.get("status", "")).startswith(("worker_error", "error")) for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
