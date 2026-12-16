# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Non-invasive Skydive reflex, caching, async-IO, and streaming hooks for PyRUA-Coder backends.

Wires :class:`DuplexController`, :class:`CachedSam3Client`, :class:`AsyncStepImageWriter`,
:class:`SlipMonitor`, :class:`StallMonitor`, :class:`VisualTargetTracker`, and 5 Hz
RoboDojo transit micro-chunking cleanly into existing ``NativeToolkit``, ``LiberoToolkit``,
``RobotBase``, and ``ArmToolkit`` instances without altering the model-facing ``robo`` API.
"""

from __future__ import annotations

import ast
import contextlib
import io
import math
import time
import traceback
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._backend import EpisodeFinished
from ..arms import ArmResult, ArmToolkit, _blocked_message, _to_png, _trim
from ..sandbox import audit_source, blocked_names
from .config import DuplexConfig
from .perception import CachedSam3Client, encode_image_fast, install_async_step_store
from .reflex import DuplexController, SlipMonitor, StallMonitor, TurnPreempted
from .safety import SafetyStack


# -- Fast streaming statement executor over ArmToolkit's persistent sandbox ------


@dataclass
class StreamingCellSession:
    """In-flight streaming execution of one ``python(code)`` cell statement-by-statement."""

    arm_toolkit: ArmToolkit
    cell_index: int
    safety: SafetyStack
    controller: DuplexController
    config: DuplexConfig
    started: float = field(default_factory=time.perf_counter)
    stdout: io.StringIO = field(default_factory=io.StringIO)
    stderr: io.StringIO = field(default_factory=io.StringIO)
    calls_before: int = 0
    steps_before: int | None = None
    executed_chunks: list[str] = field(default_factory=list)
    sandbox_flags: list[str] = field(default_factory=list)
    exception_text: str | None = None
    episode_finished_reason: str | None = None
    preempted_event: Any = None
    last_expr_value: Any = None
    has_last_expr_value: bool = False
    had_blocked: bool = False
    aborted: bool = False
    # a statement refused before it ran (sandbox / T1 block / SyntaxError): kept for the transcript
    failed_chunk: str = ""

    def _stopped_before(self, stmt_code: str, text: str) -> None:
        """Refuse ``stmt_code``; earlier statements of the cell have already run."""
        if "".join(self.executed_chunks).strip():
            text += " (the statements before it in this cell already ran; nothing after it ran)"
        self.exception_text = text
        self.failed_chunk = stmt_code
        self.aborted = True

    def execute_statement(self, stmt_code: str) -> bool:
        """Run one complete top-level statement chunk.

        Returns True to keep streaming, False if the cell must stop (exception,
        T1 block, preemption, or episode finished).
        """
        if self.aborted:
            return False

        # T1 fast pre-execution safety & hazard probe (<0.5 ms)
        verdict = self.safety.t1_probe(stmt_code)
        if verdict.action == "preempt":
            self.controller.telemetry.record_safety("T1", "preempt", verdict.reason)
            ev = self.controller.steering.peek()
            if ev is not None:
                self.preempted_event = ev
            else:
                self.preempted_event = self.controller.steering.push_safety_stop(verdict.reason)
            self.aborted = True
            return False
        if verdict.action == "block":
            self.controller.telemetry.record_safety("T1", "block", verdict.reason)
            self._stopped_before(stmt_code, verdict.reason)
            return False

        # Preemption check before starting statement
        try:
            self.controller.check_preempt()
        except TurnPreempted as exc:
            self.preempted_event = exc.event
            self.aborted = True
            return False

        self.sandbox_flags.extend(
            f for f in audit_source(stmt_code, workspace=self.arm_toolkit.workspace)
            if f not in self.sandbox_flags
        )
        blocked = blocked_names(stmt_code)
        if blocked:
            self._stopped_before(stmt_code, _blocked_message(blocked, "cell"))
            return False

        # Parse at the statement's own line in the cell, so tracebacks and SyntaxErrors name the
        # cell's line numbers as the turn-based harness does
        offset = "".join(self.executed_chunks).count("\n")
        try:
            tree = ast.parse("\n" * offset + stmt_code, filename=f"<cell {self.cell_index}>")
        except SyntaxError as exc:
            self._stopped_before(stmt_code, f"SyntaxError: {exc}")
            return False

        if not tree.body:
            self.executed_chunks.append(stmt_code)
            return True

        tail: ast.Expr | None = None
        if isinstance(tree.body[-1], ast.Expr):
            tail = tree.body.pop()  # type: ignore[assignment]

        self.executed_chunks.append(stmt_code)
        self.has_last_expr_value = False
        self.last_expr_value = None

        try:
            with contextlib.redirect_stdout(self.stdout), contextlib.redirect_stderr(self.stderr):
                if tree.body:
                    exec(  # noqa: S102
                        compile(tree, f"<cell {self.cell_index}>", "exec"),
                        self.arm_toolkit._globals,
                    )
                if tail is not None:
                    val = eval(  # noqa: S307
                        compile(
                            ast.Expression(tail.value),
                            f"<cell {self.cell_index}>",
                            "eval",
                        ),
                        self.arm_toolkit._globals,
                    )
                    if val is not None:
                        self.last_expr_value = val
                        self.has_last_expr_value = True
                        if getattr(val, "blocked", False):
                            self.had_blocked = True
        except TurnPreempted as exc:
            self.preempted_event = exc.event
            self.aborted = True
            return False
        except EpisodeFinished as exc:
            self.episode_finished_reason = exc.reason
            self.aborted = True
            return False
        except SystemExit as exc:
            self.exception_text = f"SystemExit: {exc}"
            self.aborted = True
            return False
        except Exception:  # noqa: BLE001
            self.exception_text = _trim(traceback.format_exc(), 4000)
            self.aborted = True
            return False

        return True

    def finalize(self, full_code: str) -> ArmResult:
        """Write cell file, build ``ArmResult`` + images, and record turn metrics."""
        tk = self.arm_toolkit
        executed_src = "".join(self.executed_chunks) if self.aborted else full_code
        (tk.workspace / f"cell_{self.cell_index:03d}.py").write_text(
            executed_src, encoding="utf-8"
        )
        extra: dict[str, Any] = {"cell": self.cell_index}
        if self.has_last_expr_value and self.last_expr_value is not None and not self.aborted:
            extra["value"] = _trim(repr(self.last_expr_value), 4000)
        if self.episode_finished_reason is not None:
            extra["episode_finished"] = self.episode_finished_reason
        if self.exception_text is not None:
            extra["exception"] = self.exception_text
        if self.preempted_event is not None:
            extra["preempted"] = {
                "kind": self.preempted_event.kind,
                "message": self.preempted_event.message,
                **({"data": self.preempted_event.data} if self.preempted_event.data else {}),
            }
            if self.config.auto_attach_head_on_preempt:
                try:
                    tk.robo.show("cam_head")
                    if self.preempted_event.kind == "grasp_slip":
                        arm = (self.preempted_event.data or {}).get("arm")
                        if arm and f"cam_{arm}_wrist" in tk.robo.CAMERAS:
                            tk.robo.show(f"cam_{arm}_wrist")
                except Exception:
                    pass
        extra["stdout"] = _trim(self.stdout.getvalue())
        extra["stderr"] = _trim(self.stderr.getvalue())
        extra["elapsed_s"] = round(time.perf_counter() - self.started, 2)

        # Record ledger & turn stats identically to ArmToolkit.execute_tool
        calls_after = tk.robo._ledger.records[self.calls_before :]
        moved_flag = any(r.stateful for r in calls_after)
        if any((r.summary or {}).get("blocked") for r in calls_after):
            self.had_blocked = True
        steps_after = tk.robo._backend.env_steps()
        steps_delta = (
            steps_after - self.steps_before
            if self.steps_before is not None and steps_after is not None
            else None
        )

        # Build result with fast image encoding
        result = _feedback_fast(tk, extra, self.config)
        flags = list(self.sandbox_flags)
        tk.turns.append(
            {
                "index": len(tk.turns),
                "tool": "python",
                "elapsed_s": round(time.perf_counter() - self.started, 3),
                "ok": "error" not in result.result,
                "moved": bool(moved_flag),
                "env_steps": steps_delta,
                "terminated": tk.robo._reported_success(),
                "sandbox_flags": flags,
                "streamed": True,
                "stmts_executed": len(self.executed_chunks),
                "preempted": self.preempted_event.kind if self.preempted_event else None,
            }
        )
        if flags:
            tk.sandbox_flags.append({"turn": len(tk.turns) - 1, "flags": flags})
        return result


def begin_streaming_cell(
    arm_toolkit: ArmToolkit,
    safety: SafetyStack,
    controller: DuplexController,
    config: DuplexConfig,
) -> tuple[StreamingCellSession | None, ArmResult | None]:
    """Reserve a cell slot under ``arm_toolkit``'s call budget, or return a refusal result."""
    if not arm_toolkit._budget_left(arm_toolkit._cell_index):
        res = ArmResult(
            {
                "error": "call budget exhausted: the episode is over, call finish",
                "cell": arm_toolkit._cell_index,
            }
        )
        arm_toolkit.turns.append(
            {
                "index": len(arm_toolkit.turns),
                "tool": "python",
                "elapsed_s": 0.0,
                "ok": False,
                "moved": False,
                "env_steps": 0,
                "terminated": arm_toolkit.robo._reported_success(),
                "sandbox_flags": [],
            }
        )
        return None, res
    arm_toolkit._cell_index += 1
    calls_before = len(arm_toolkit.robo._ledger)
    steps_before = arm_toolkit.robo._backend.env_steps()
    return (
        StreamingCellSession(
            arm_toolkit=arm_toolkit,
            cell_index=arm_toolkit._cell_index,
            safety=safety,
            controller=controller,
            config=config,
            calls_before=calls_before,
            steps_before=steps_before,
        ),
        None,
    )


def _feedback_fast(tk: ArmToolkit, extra: dict[str, Any], config: DuplexConfig) -> ArmResult:
    """Attach requested camera/display images using fast encoding (zlib-1 PNG or JPEG)."""
    result: dict[str, Any] = dict(extra)
    if tk._episode_over():
        from ..episode_end import EPISODE_OVER_KEY, EPISODE_OVER_NOTICE

        result[EPISODE_OVER_KEY] = EPISODE_OVER_NOTICE

    images: list[bytes] = []
    requested = tk.robo._take_show_requests()
    wanted = tk.robo._show_artifacts(requested)
    attached: list[str] = []
    for name in wanted:
        try:
            images.append(tk.robo.artifact(name))
            attached.append(name)
        except Exception:  # noqa: BLE001
            continue
    displayed, tk._displayed = tk._displayed, []
    for idx, item in enumerate(displayed):
        try:
            data, _ = encode_image_fast(
                item,
                fmt=config.image_transport_format,
                png_compress_level=config.png_compress_level,
                jpeg_quality=config.jpeg_quality,
            )
            images.append(data)
            attached.append(f"display_{idx}")
        except Exception as exc:  # noqa: BLE001
            result.setdefault("display_errors", []).append(f"{type(exc).__name__}: {exc}")
    if attached:
        result["images"] = attached
    return ArmResult(result, images)


# -- Live camera frame helper for speculative prefetch & frame-diff --------------


def get_live_camera_rgb(
    robo: Any, camera: str = "cam_head", *, render: bool = True
) -> np.ndarray | None:
    """Read current camera RGB array in <0.5 ms without touching disk or recording a ledger entry.

    ``render=False`` (another thread may be stepping the sim) never renders: LIBERO answers only
    from views already rendered at the current step, else None.
    """
    backend = getattr(robo, "_backend", None)
    tk = getattr(backend, "toolkit", None)
    if tk is None:
        return None
    # LiberoToolkit: tk.session.views()[camera]["color"]
    session = getattr(tk, "session", None)
    if session is not None:
        if not render:
            views = getattr(session, "_views", None)
            if not views or getattr(session, "_views_at", None) != session.scene.steps:
                return None
            view = views.get(camera)
            return np.asarray(view["color"]) if view and view.get("color") is not None else None
        try:
            view = session.views().get(camera)
            if view and view.get("color") is not None:
                return np.asarray(view["color"])
        except Exception:
            pass
    # NativeToolkit (RoboDojo): tk._primitives._last_obs
    prims = getattr(tk, "_primitives", None)
    if prims is not None:
        obs = getattr(prims, "_last_obs", None)
        if isinstance(obs, dict):
            cam = (obs.get("vision") or {}).get(camera)
            if isinstance(cam, dict) and cam.get("color") is not None:
                return np.asarray(cam["color"])
    # AsyncStepImageWriter RAM fallback
    steps = getattr(tk, "state", None)
    load_rgb = getattr(steps, "load_rgb", None)
    if callable(load_rgb):
        try:
            return load_rgb(f"{camera}.png", step=-1)
        except Exception:
            pass
    return None


def get_compact_state_projection(robo: Any, elapsed_s: float) -> dict[str, Any] | None:
    """Compact Skydive-style ``(Δt, s_t)`` state projection (read-only, zero ledger noise)."""
    try:
        st = robo._last_state
        if st is None:
            return None
        out: dict[str, Any] = {"step": int(getattr(st, "step", 0)), "dt_s": round(elapsed_s, 2)}
        for arm_name in getattr(robo, "ARMS", ("left", "right")):
            arm_st = getattr(st, arm_name, None)
            if arm_st is not None:
                out[arm_name] = {
                    "tcp": [round(float(v), 3) for v in arm_st.tcp_pos],
                    "grip": round(float(arm_st.gripper), 2),
                }
        return out
    except Exception:
        return None


# -- Backend reflex & performance hooks (LIBERO + RoboDojo) ----------------------


@dataclass
class InstalledHooks:
    """Handles for clean teardown / telemetry collection at episode end."""

    sam3_wrapper: CachedSam3Client | None = None
    async_writer: Any = None
    # undo the monkeypatches, so a retried attempt hooks the original tools with its own controller
    undo: list[Any] = field(default_factory=list)

    def remember(self, obj: Any, *names: str) -> None:
        """Restore ``obj``'s instance attributes ``names`` at :meth:`close`."""
        for name in names:
            had, old = name in vars(obj), vars(obj).get(name)

            def _undo(obj: Any = obj, name: str = name, had: bool = had, old: Any = old) -> None:
                if had:
                    setattr(obj, name, old)
                else:
                    vars(obj).pop(name, None)

            self.undo.append(_undo)

    def close(self) -> None:
        if self.sam3_wrapper is not None:
            self.sam3_wrapper.close()
        if self.async_writer is not None:
            self.async_writer.close()
        while self.undo:
            self.undo.pop()()


def attach_skydive_hooks(
    robo: Any,
    controller: DuplexController,
    config: DuplexConfig,
) -> InstalledHooks:
    """Install Skydive Tier-0 reflexes, SAM3 cache/prefetch, async I/O, and chunking on ``robo``.

    Detects whether ``robo`` is backed by ``LiberoToolkit`` or ``NativeToolkit`` (RoboDojo)
    and attaches the matching hooks non-invasively.
    """
    hooks = InstalledHooks()
    backend = getattr(robo, "_backend", None)
    tk = getattr(backend, "toolkit", None)
    if tk is None:
        return hooks
    hooks.remember(robo, "image")
    hooks.remember(tk, "execute_tool")
    tools_before = dict(getattr(tk, "_tools", None) or {})
    if tools_before:
        hooks.undo.append(lambda: tk._tools.update(tools_before))
    scene = getattr(getattr(tk, "session", None), "scene", None)
    if scene is not None:
        hooks.remember(scene, "act", "_skydive_act_hooked")

    # 1. Zero-stall async step recording (replaces sync zlib-6 PNG writes per motion)
    if config.enable_async_step_io:
        hooks.async_writer = install_async_step_store(
            tk,
            png_compress_level=config.png_compress_level,
            image_transport_format=config.image_transport_format,
            jpeg_quality=config.jpeg_quality,
        )

    # 2. Cached + persistent keep-alive + speculative-prefetch SAM3 client
    if hasattr(tk, "session") and hasattr(tk, "scene"):
        # --- LIBERO / LiberoToolkit ---
        if config.enable_sam3_cache and getattr(tk.session, "sam3_client", None) is not None:
            if isinstance(tk.session.sam3_client, CachedSam3Client) and tk.session.sam3_client.closed:
                # a retried attempt: the previous attempt closed its wrapper
                tk.session.sam3_client = tk.session.sam3_client.inner
            if not isinstance(tk.session.sam3_client, CachedSam3Client):
                hooks.sam3_wrapper = CachedSam3Client(
                    tk.session.sam3_client,
                    max_cache=config.sam3_cache_size,
                    enable_cache=True,
                )
                tk.session.sam3_client = hooks.sam3_wrapper
            else:
                hooks.sam3_wrapper = tk.session.sam3_client
        _hook_libero_toolkit(tk, robo, controller, config)
    elif hasattr(tk, "_primitives") and hasattr(tk, "_tools"):
        # --- RoboDojo / NativeToolkit ---
        if config.enable_sam3_cache and getattr(tk._primitives, "sam3_client", None) is not None:
            if isinstance(tk._primitives.sam3_client, CachedSam3Client) and tk._primitives.sam3_client.closed:
                # a retried attempt: the previous attempt closed its wrapper
                tk._primitives.sam3_client = tk._primitives.sam3_client.inner
            if not isinstance(tk._primitives.sam3_client, CachedSam3Client):
                hooks.sam3_wrapper = CachedSam3Client(
                    tk._primitives.sam3_client,
                    max_cache=config.sam3_cache_size,
                    enable_cache=True,
                )
                tk._primitives.sam3_client = hooks.sam3_wrapper
            else:
                hooks.sam3_wrapper = tk._primitives.sam3_client
        _hook_robodojo_toolkit(tk, robo, controller, config)

    # 3. Make robo.image() read zero-latency RAM numpy array when AsyncStepImageWriter is active
    steps = getattr(tk, "state", None)
    load_rgb = getattr(steps, "load_rgb", None)
    if callable(load_rgb):
        orig_image = robo.image

        def fast_image(camera: str = "cam_head", *, resolution: str = "high", step: int = -1) -> Any:
            name = robo._image_name(camera, resolution)
            arr = load_rgb(name, step=int(step))
            if arr is not None:
                return arr
            return orig_image(camera, resolution=resolution, step=step)

        robo.image = fast_image  # type: ignore[method-assign]

    return hooks


def _hook_libero_toolkit(
    tk: Any, robo: Any, controller: DuplexController, config: DuplexConfig
) -> None:
    """Install step-level preemption, SlipReflex, VisualServoReflex on ``LiberoToolkit``."""
    from ..hosts import libero_dojo_tools as ldt
    from ..hosts import robodojo_kinematics as rk

    session = tk.session
    orig_locate = tk._tools["locate"]
    orig_move_pose = tk._tools["move_pose"]
    orig_grip = tk._tools["grip"]
    orig_home = tk._tools["home"]

    # Intercept `locate` to register non-privileged visual tracking anchors (with exact SAM3 mask!)
    def skydive_locate(
        text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> dict[str, Any]:
        controller.mark_action_started()
        res = orig_locate(text_prompt=text_prompt, camera=camera, min_score=min_score)
        if res.get("found") and camera == "cam_head":
            try:
                view = session.views().get(camera) or {}
                color = view.get("color")
                if color is not None:
                    mask = None
                    sam3 = getattr(session, "sam3_client", None)
                    peek = getattr(sam3, "peek_cached", None)
                    if callable(peek):
                        seg = peek(color, text_prompt=text_prompt, min_score=min_score)
                        if seg is not None and getattr(seg, "found", False):
                            if getattr(seg, "mask", None) is not None:
                                mask = np.asarray(seg.mask, dtype=bool)
                            if getattr(seg, "box", None) is not None and "box_px" not in res:
                                res = dict(res)
                                res["box_px"] = [float(v) for v in seg.box]
                    controller.register_locate(
                        prompt=text_prompt,
                        camera=camera,
                        result=res,
                        color_rgb=color,
                        mask=mask,
                        depth_m=view.get("depth"),
                        intrinsic=view.get("intrinsic_matrix"),
                        extrinsic=view.get("extrinsic_matrix"),
                        step=session.scene.steps,
                    )
            except Exception:
                pass
        return res

    class _VisualServoReplan(Exception):
        def __init__(self, new_x: float, new_y: float, delta: tuple[float, float, float]) -> None:
            self.new_x = new_x
            self.new_y = new_y
            self.delta = delta

    active_motion: dict[str, Any] = {
        "slip": None,
        "anchor": None,
        "target_xyz": None,
        "cur_xyz": None,
        "step_n": 0,
        "can_replan": False,
    }

    # Intercept `scene.act` to run full 20 Hz preemption + SlipReflex + VisualServoReflex
    # WITHOUT breaking `ldt.servo`'s continuous OSC state (`near`, `seen`, `STALL_ACTIONS`)!
    scene = session.scene
    if not getattr(scene, "_skydive_act_hooked", False):
        orig_scene_act = scene.act

        def hooked_act(action: Any, *, posture: Any = None) -> bool:
            controller.check_preempt()
            ok = orig_scene_act(action, posture=posture)
            tcp_pos = tuple(float(v) for v in scene.tcp_pose()[:3, 3])
            opening = float(scene.opening())
            controller.notify_native_step(
                scene.steps,
                {
                    "tcp_pos": list(tcp_pos),
                    "opening": opening,
                    "steps": int(scene.steps),
                },
            )
            if not ok:
                return False

            # Tier-0 20 Hz SlipReflex on every single native physics step!
            slip_mon = active_motion["slip"]
            if slip_mon is not None:
                slip_mon.update(opening, tcp_pos)

            # Tier-0 VisualServoReflex at configured stride during open-gripper approach
            anchor = active_motion["anchor"]
            if anchor is not None and active_motion["can_replan"] and not scene.over():
                active_motion["step_n"] += 1
                stride = max(1, int(config.visual_servo_stride))
                if active_motion["step_n"] % stride == 0:
                    try:
                        view = scene.view("cam_head")
                        rgb = view.get("color")
                        depth = view.get("depth")
                        intr = view.get("intrinsic_matrix")
                        extr = view.get("extrinsic_matrix")
                        if rgb is not None and depth is not None:
                            upd = controller.check_visual_servo(
                                anchor,
                                rgb,
                                depth,
                                intr,
                                extr,
                                robot_mask_fn=lambda: scene.robot_pixels("cam_head"),
                            )
                            if upd.status == "smooth_drift":
                                t_xyz = active_motion["target_xyz"]
                                c_xyz = active_motion["cur_xyz"]
                                new_tx = t_xyz[0] + upd.delta_xyz[0]
                                new_ty = t_xyz[1] + upd.delta_xyz[1]
                                if math.hypot(new_tx - c_xyz[0], new_ty - c_xyz[1]) >= 0.012:
                                    raise _VisualServoReplan(new_tx, new_ty, upd.delta_xyz)
                    except (TurnPreempted, _VisualServoReplan):
                        raise
                    except Exception:
                        pass
            return ok

        scene.act = hooked_act
        scene._skydive_act_hooked = True

    def skydive_move_pose(
        xyz: Any,
        arm: str = "right",
        gripper: float = 0,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        path: str = "auto",
    ) -> dict[str, Any]:
        controller.mark_action_started()
        controller.check_preempt()

        # Check if we are carrying an object (for 20 Hz SlipReflex) or approaching a tracked target
        start_opening = float(scene.opening())
        grip_cmd = ldt._grip_value(session, gripper)
        carrying = bool(
            (grip_cmd > 0.0 or (grip_cmd == 0.0 and session.grip_command > 0.0))
            and start_opening >= controller.config.slip_carry_min_opening
        )
        slip_mon = SlipMonitor(controller, arm, start_opening, carrying)

        try:
            target_xyz = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        except Exception:
            return orig_move_pose(
                xyz=xyz, arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll, path=path
            )

        approaching_anchor = None
        if not carrying and config.enable_visual_servo_reflex and start_opening > 0.5:
            approaching_anchor = controller.tracker.match_target(
                target_xyz, current_step=scene.steps
            )

        cur_xyz = list(target_xyz)
        applied_shift = [0.0, 0.0, 0.0]
        # Inherit live tracked drift offset for follow-up approach moves (e.g. descend after above_obj)
        if approaching_anchor is not None:
            adx = approaching_anchor.last_xyz[0] - approaching_anchor.center_xyz[0]
            ady = approaching_anchor.last_xyz[1] - approaching_anchor.center_xyz[1]
            if math.hypot(adx, ady) >= config.visual_servo_smooth_min_m:
                d_to_orig = math.hypot(
                    target_xyz[0] - approaching_anchor.center_xyz[0],
                    target_xyz[1] - approaching_anchor.center_xyz[1],
                )
                d_to_last = math.hypot(
                    target_xyz[0] - approaching_anchor.last_xyz[0],
                    target_xyz[1] - approaching_anchor.last_xyz[1],
                )
                if d_to_orig < d_to_last:
                    cur_xyz[0] = target_xyz[0] + adx
                    cur_xyz[1] = target_xyz[1] + ady
                    applied_shift = [adx, ady, 0.0]

        max_replan_rounds = 4
        total_steps = 0
        start_xyz = [round(float(v), 4) for v in scene.tcp_pose()[:3, 3]]
        try:
            for round_idx in range(max_replan_rounds):
                active_motion["slip"] = slip_mon if slip_mon.carrying else None
                active_motion["anchor"] = approaching_anchor
                active_motion["target_xyz"] = target_xyz
                active_motion["cur_xyz"] = cur_xyz
                active_motion["step_n"] = 0
                active_motion["can_replan"] = (
                    approaching_anchor is not None and round_idx < max_replan_rounds - 1
                )
                steps_before_round = int(scene.steps)
                try:
                    res = orig_move_pose(
                        xyz=cur_xyz,
                        arm=arm,
                        gripper=gripper,
                        pitch=pitch,
                        yaw=yaw,
                        roll=roll,
                        path=path,
                    )
                except _VisualServoReplan as rep:
                    total_steps += int(scene.steps) - steps_before_round
                    cur_xyz[0] = rep.new_x
                    cur_xyz[1] = rep.new_y
                    applied_shift = list(rep.delta)
                    continue

                total_steps += int(scene.steps) - steps_before_round
                if round_idx > 0 or any(abs(v) > 1e-4 for v in applied_shift):
                    res = dict(res)
                    res["start_xyz"] = start_xyz
                    res["steps_used"] = total_steps
                    if any(abs(v) > 1e-4 for v in applied_shift):
                        servo_note = (
                            f"visual servo adjusted target by "
                            f"[{applied_shift[0]:+.3f}, {applied_shift[1]:+.3f}] m to follow moving target"
                        )
                        res["note"] = f"{res['note']}; {servo_note}" if res.get("note") else servo_note
                return res
        finally:
            active_motion["slip"] = None
            active_motion["anchor"] = None
            active_motion["can_replan"] = False

        return orig_move_pose(
            xyz=cur_xyz, arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll, path=path
        )

    def skydive_grip(*args: Any, **kwargs: Any) -> dict[str, Any]:
        controller.mark_action_started()
        controller.check_preempt()
        return orig_grip(*args, **kwargs)

    def skydive_home(*args: Any, **kwargs: Any) -> dict[str, Any]:
        controller.mark_action_started()
        controller.check_preempt()
        return orig_home(*args, **kwargs)

    tk._tools["locate"] = skydive_locate
    tk._tools["move_pose"] = skydive_move_pose
    tk._tools["grip"] = skydive_grip
    tk._tools["home"] = skydive_home

    # Ensure TurnPreempted records the latest step before propagating out of execute_tool
    orig_exec = tk.execute_tool

    def skydive_exec(name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        try:
            return orig_exec(name, input_dict)
        except TurnPreempted:
            # Record latest physical state so the next turn sees the exact mid-air frame & pose!
            try:
                tk.state.record(ldt.observation(session), ldt._status(session))
            except Exception:
                pass
            raise

    tk.execute_tool = skydive_exec


def _hook_robodojo_toolkit(
    tk: Any, robo: Any, controller: DuplexController, config: DuplexConfig
) -> None:
    """Install 5 Hz transit micro-chunking, StallReflex, SlipReflex, VisualServoReflex, and
    step preemption on RoboDojo's ``NativeToolkit``."""
    from ..hosts import robodojo_kinematics as kin
    from ..hosts import robodojo_tools as tools

    prims = tk._primitives
    orig_locate = tk._tools["locate"]
    orig_move_pose = tk._tools["move_pose"]
    orig_grip = tk._tools["grip"]
    orig_home = tk._tools["home"]

    # Retrieve start_joints bound in partial(tools.move_pose, prims, start)
    start_joints = getattr(orig_move_pose, "args", (None, None))[1]

    def _build_action(
        state: dict[str, Any],
        joints: dict[str, Any],
        grips: dict[str, float | None],
    ) -> dict[str, list[float]]:
        action: dict[str, list[float]] = {}
        for arm in tools.ARMS:
            q = joints.get(arm)
            action[f"{arm}_arm_joint_state"] = [
                float(v) for v in (q if q is not None else tools._joints(state, arm))
            ]
            g = grips.get(arm)
            if g is None:
                g = tools._keep(prims, state, arm)
            tools._remember(prims, arm, g)
            action[f"{arm}_ee_joint_state"] = [float(g)]
        return action

    def _step_actions(
        state: dict[str, Any],
        way_chunk: list[tuple[dict[str, Any], dict[str, float | None]]],
    ) -> tuple[dict[str, Any], dict[str, Any], int]:
        """Execute 1 or more native actions using ``env.step_chunk`` when available!"""
        controller.check_preempt()
        prims._check_cancelled()
        step_chunk_fn = getattr(prims.env, "step_chunk", None)
        if len(way_chunk) > 1 and callable(step_chunk_fn):
            actions = [_build_action(state, j, g) for j, g in way_chunk]
            _obs_step, _r, _d, info = step_chunk_fn(actions)
            obs = tools._obs(prims)
            status = (info.get("status") or {}) if isinstance(info, dict) else {}
            controller.telemetry.record_chunk(len(actions))
            st_num = int(status.get("step") or (controller._step_counter + len(actions)))
            controller.notify_native_step(st_num, obs.get("state"))
            return obs["state"], status, len(actions)
        # Single-step fallback
        j, g = way_chunk[0]
        state, status = tools._act(prims, state, j, g)
        st_num = int(status.get("step") or (controller._step_counter + 1))
        controller.notify_native_step(st_num, state)
        return state, status, 1

    def skydive_locate(
        text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> dict[str, Any]:
        controller.mark_action_started()
        res = orig_locate(text_prompt=text_prompt, camera=camera, min_score=min_score)
        if res.get("found") and camera == "cam_head":
            try:
                obs = prims._last_obs or tools._obs(prims)
                cam = (obs.get("vision") or {}).get(camera) or {}
                if cam.get("color") is not None:
                    mask = None
                    sam3 = getattr(prims, "sam3_client", None)
                    peek = getattr(sam3, "peek_cached", None)
                    if callable(peek):
                        seg = peek(cam["color"], text_prompt=text_prompt, min_score=min_score)
                        if seg is not None and getattr(seg, "found", False):
                            if getattr(seg, "mask", None) is not None:
                                mask = np.asarray(seg.mask, dtype=bool)
                            if getattr(seg, "box", None) is not None and "box_px" not in res:
                                res = dict(res)
                                res["box_px"] = [float(v) for v in seg.box]
                    intr = cam.get("intrinsic_matrix")
                    extr = tools.extrinsic_of(cam)
                    if intr is None or extr is None:
                        from ..hosts import robodojo_sight as sight

                        hv = sight.head_view()
                        intr = [[hv.fx, 0.0, hv.cx], [0.0, hv.fy, hv.cy], [0.0, 0.0, 1.0]]
                        extr = hv.pose
                    controller.register_locate(
                        prompt=text_prompt,
                        camera=camera,
                        result=res,
                        color_rgb=cam["color"],
                        mask=mask,
                        depth_m=tools.depth_image(cam),
                        intrinsic=intr,
                        extrinsic=extr,
                        step=controller._step_counter,
                    )
            except Exception:
                pass
        return res

    def skydive_move_pose(
        xyz: Any,
        arm: str = "right",
        gripper: float = 0,
        pitch: float | None = None,
        yaw: float | None = None,
        roll: float | None = None,
        path: str = "auto",
    ) -> dict[str, Any]:
        controller.mark_action_started()
        controller.check_preempt()
        if start_joints is None:
            return orig_move_pose(
                xyz=xyz, arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll, path=path
            )
        if arm not in tools.ARMS:
            return {"error": "arm must be 'left' or 'right'"}
        if path not in ("auto", "line", "joint"):
            return {"error": "path must be 'auto', 'line' or 'joint'"}
        try:
            xyz_list = [float(v) for v in xyz]
        except (TypeError, ValueError):
            return {"error": "xyz must be three numbers"}
        if len(xyz_list) != 3 or not all(math.isfinite(v) for v in xyz_list):
            return {"error": "xyz must be three finite numbers"}

        grip = tools._command(gripper)
        obs0 = tools._obs(prims)
        state = obs0["state"]
        q = tools._joints(state, arm)
        start = tools._tcp(arm, q)
        start_opening = tools._opening(state, arm)
        empty = (
            start_opening >= tools.OPEN_FOR_HALF_TURN
            and grip != 0.0
            and not (grip is None and tools._closed_last(prims, arm))
        )
        carrying = bool(
            (grip == 0.0 or (grip is None and tools._closed_last(prims, arm)))
            and start_opening >= controller.config.slip_carry_min_opening
        )
        slip_mon = SlipMonitor(controller, arm, start_opening, carrying)
        stall_mon = StallMonitor(controller, arm)

        approaching_anchor = None
        base_xyz = list(xyz_list)
        applied_shift = [0.0, 0.0, 0.0]
        if empty and config.enable_visual_servo_reflex:
            approaching_anchor = controller.tracker.match_target(
                (xyz_list[0], xyz_list[1], xyz_list[2]),
                current_step=controller._step_counter,
            )
            if approaching_anchor is not None:
                adx = approaching_anchor.last_xyz[0] - approaching_anchor.center_xyz[0]
                ady = approaching_anchor.last_xyz[1] - approaching_anchor.center_xyz[1]
                if math.hypot(adx, ady) >= config.visual_servo_smooth_min_m:
                    d_to_orig = math.hypot(
                        base_xyz[0] - approaching_anchor.center_xyz[0],
                        base_xyz[1] - approaching_anchor.center_xyz[1],
                    )
                    d_to_last = math.hypot(
                        base_xyz[0] - approaching_anchor.last_xyz[0],
                        base_xyz[1] - approaching_anchor.last_xyz[1],
                    )
                    if d_to_orig < d_to_last:
                        xyz_list[0] = base_xyz[0] + adx
                        xyz_list[1] = base_xyz[1] + ady
                        applied_shift = [adx, ady, 0.0]

        # Compute target poses AFTER any inherited live visual-servo drift shift!
        target, want = tools._target(arm, q, xyz_list, pitch, yaw, roll)
        flipped, _ = tools._target(arm, q, xyz_list, want[0], want[1], want[2] + 180.0)

        options = []
        first_why: str | None = None
        for t in (target, flipped) if empty else (target,):
            ways, taken, why, note = tools._plan(arm, q, t, path, start_joints)
            if why is None:
                travel = float(np.sum(np.abs(np.asarray(ways[-1]) - np.asarray(q))))
                options.append((note is not None, travel, ways, taken, t, note))
            elif first_why is None or first_why.startswith("out of reach"):
                first_why = why

        result: dict[str, Any] = {
            "arm": arm,
            "target_xyz": [round(v, 4) for v in xyz_list],
            "target_angles": {
                "pitch": round(want[0], 1),
                "yaw": round(want[1], 1),
                "roll": round(want[2], 1),
            },
            "start_xyz": start,
            "steps_used": 0,
            "path": None,
        }
        if not options:
            if first_why and first_why.startswith("out of reach"):
                alts = tools._alternatives(arm, q, xyz_list, want, start_joints)
                first_why += (
                    "; reachable instead: " + ", or ".join(alts)
                    if alts
                    else "; nothing close is reachable either: use the other arm or move the object"
                )
            now = tools._pose_summary(arm, q)
            result.update(
                final_xyz=now["xyz"],
                final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
                dist_to_target_m=round(
                    float(np.linalg.norm(np.asarray(now["xyz"]) - xyz_list)), 4
                ),
                orientation_error_deg=round(
                    kin.rotation_error(kin.fk(arm, q)[:3, :3], target[:3, :3]), 1
                ),
                reached=False,
                ik_error=first_why,
            )
            return result

        _near, _travel, ways, taken, goal, note = min(options, key=lambda o: (o[0], o[1]))
        result["path"] = taken
        # the angles of the chosen pose, which a visual-servo replan must keep
        goal_angles = (want[0], want[1], want[2] + 180.0) if goal is flipped else tuple(want)
        if goal is flipped:
            half = (
                "took the pose turned half a turn about the pointing direction (the empty "
                "fingers are interchangeable): yaw / roll read 180 off"
            )
            note = f"{note}; {half}" if note else half
        if note:
            result["note"] = note

        steps = 0
        status: dict[str, Any] = {}
        early_stalled = False
        replan_count = 0
        max_replans = 5
        idx = 0

        while idx < len(ways):
            rem = len(ways) - idx
            chunk_n = min(
                rem,
                max(
                    1,
                    controller.effective_chunk_size(
                        rem, approaching_target=approaching_anchor is not None
                    ),
                ),
            )
            batch = [({arm: ways[idx + k]}, {arm: grip}) for k in range(chunk_n)]
            state, status, used = _step_actions(state, batch)
            steps += used
            idx += chunk_n
            if tools._spent(status):
                break

            q_cur = tools._joints(state, arm)
            tcp_cur = tuple(float(v) for v in kin.tcp(kin.fk(arm, q_cur)))
            cmd_tcp = tuple(float(v) for v in kin.tcp(kin.fk(arm, ways[idx - 1])))

            # Tier-0 SlipReflex
            slip_mon.update(tools._opening(state, arm), tcp_cur)

            # Tier-0 Early StallReflex (stops pushing into obstacles/table!)
            if stall_mon.check(tcp_cur, cmd_tcp):
                # Freeze at actual joints so arm stops pushing (and sync 1-frame-lagged camera if chunked)
                if used > 1 and not tools._spent(status):
                    state, status, used_hold = _step_actions(state, [({arm: q_cur}, {arm: grip})])
                    steps += used_hold
                early_stalled = True
                break

            # Tier-0 VisualServoReflex when approaching a located dynamic target!
            if (
                approaching_anchor is not None
                and replan_count < max_replans
                and not tools._spent(status)
                and idx < len(ways)
            ):
                try:
                    from ..hosts import robodojo_sight as sight

                    obs_now = prims._last_obs
                    cam = (obs_now.get("vision") or {}).get("cam_head") or {}
                    rgb = cam.get("color")
                    depth = tools.depth_image(cam)
                    intr = cam.get("intrinsic_matrix")
                    extr = tools.extrinsic_of(cam)
                    if intr is None or extr is None:
                        hv = sight.head_view()
                        intr = [[hv.fx, 0.0, hv.cx], [0.0, hv.fy, hv.cy], [0.0, 0.0, 1.0]]
                        extr = hv.pose
                    if rgb is not None and intr is not None and extr is not None:
                        # Lazy non-privileged kinematic robot-silhouette mask (zero cost when static!)
                        _view_now = sight.View(intr, extr, shape=rgb.shape[:2])
                        _shown_now = tools._shown(obs_now)
                        upd = controller.check_visual_servo(
                            approaching_anchor,
                            rgb,
                            depth,
                            intr,
                            extr,
                            robot_mask_fn=lambda: sight.robot_pixels(_view_now, _shown_now),
                        )
                        if upd.status == "smooth_drift":
                            new_xyz = [
                                base_xyz[0] + upd.delta_xyz[0],
                                base_xyz[1] + upd.delta_xyz[1],
                                base_xyz[2],
                            ]
                            if math.hypot(new_xyz[0] - xyz_list[0], new_xyz[1] - xyz_list[1]) >= 0.012:
                                new_t, _ = tools._target(arm, q_cur, new_xyz, *goal_angles)
                                new_ways, _, new_why, _ = tools._plan(
                                    arm, q_cur, new_t, path, start_joints
                                )
                                if new_why is None and new_ways:
                                    ways = new_ways
                                    idx = 0
                                    goal = new_t
                                    xyz_list = new_xyz
                                    applied_shift = list(upd.delta_xyz)
                                    replan_count += 1
                except TurnPreempted:
                    raise
                except Exception:
                    pass

        final_q = ways[-1]
        if not early_stalled:
            for _ in range(tools.SETTLE_ACTIONS):
                if tools._spent(status):
                    break
                q_cur = tools._joints(state, arm)
                err_q = max(abs(a - b) for a, b in zip(q_cur, final_q, strict=True))
                if err_q < 0.01:
                    break
                # Also break early if TCP already arrived within tighter 5 mm & 2 deg
                cur_fk = kin.fk(arm, q_cur)
                if (
                    float(np.linalg.norm(kin.tcp(cur_fk) - np.asarray(xyz_list))) < 0.005
                    and kin.rotation_error(cur_fk[:3, :3], goal[:3, :3]) < 2.0
                ):
                    break
                state, status, used = _step_actions(state, [({arm: final_q}, {arm: grip})])
                steps += used
                tcp_cur = tuple(float(v) for v in kin.tcp(kin.fk(arm, tools._joints(state, arm))))
                slip_mon.update(tools._opening(state, arm), tcp_cur)
                if stall_mon.check(tcp_cur, tuple(float(v) for v in kin.tcp(kin.fk(arm, final_q)))):
                    early_stalled = True
                    break

        q_now = tools._joints(state, arm)
        now = tools._pose_summary(arm, q_now)
        dist = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - np.asarray(xyz_list)))
        turn = kin.rotation_error(kin.fk(arm, q_now)[:3, :3], goal[:3, :3])
        result.update(
            target_xyz=[round(v, 4) for v in xyz_list],
            final_xyz=now["xyz"],
            final_angles={k: now[k] for k in ("pitch", "yaw", "roll")},
            dist_to_target_m=round(dist, 4),
            orientation_error_deg=round(turn, 1),
            reached=bool(dist <= tools.ARRIVE_M and turn <= tools.ARRIVE_DEG),
            steps_used=steps,
            ik_error=None,
        )
        if any(abs(v) > 1e-4 for v in applied_shift):
            sn = f"visual servo adjusted target by [{applied_shift[0]:+.3f}, {applied_shift[1]:+.3f}] m"
            result["note"] = f"{result['note']}; {sn}" if result.get("note") else sn
        planned = kin.tcp(kin.fk(arm, final_q))
        lag_m = float(np.linalg.norm(np.asarray(kin.tcp(kin.fk(arm, q_now))) - planned))
        if (early_stalled or lag_m > 0.005) and not tools._spent(status):
            result["blocked"] = "the arm stopped short of the planned pose: something is in the way"
        return result

    def skydive_home(
        arm: str = "both",
        tol: float = tools.HOME_TOL_RAD,
        max_steps: int = tools.HOME_MAX_ACTIONS,
        lift: bool = True,
    ) -> dict[str, Any]:
        controller.mark_action_started()
        controller.check_preempt()
        if start_joints is None or config.transit_chunk_size <= 1:
            return orig_home(arm=arm, tol=tol, max_steps=max_steps, lift=lift)
        # Fast chunked home: same exact lift + joint targets, sending micro-chunks of 3!
        if arm not in (*tools.ARMS, "both"):
            return {"error": "arm must be 'left', 'right' or 'both'"}
        arms = tools.ARMS if arm == "both" else (arm,)

        def error_of(st: dict[str, Any]) -> float:
            gaps = [0.0]
            for name in arms:
                gaps += [
                    abs(a - b)
                    for a, b in zip(tools._joints(st, name), start_joints[name], strict=True)
                ]
            return max(gaps)

        state = tools._obs(prims)["state"]
        error = error_of(state)
        steps_used = 0
        status: dict[str, Any] = {}
        lifted: dict[str, float] = {}
        for name in arms if lift and error > tol else ():
            q = tools._joints(state, name)
            if max(abs(a - b) for a, b in zip(q, start_joints[name], strict=True)) <= tol:
                continue
            pose = tools._pose_of(name, q)
            if pose[2, 3] >= tools.HOME_LIFT_BELOW:
                continue
            for dz in (tools.HOME_LIFT_M, tools.HOME_LIFT_M * 2 / 3, tools.HOME_LIFT_M / 3):
                up = pose.copy()
                up[2, 3] += dz
                ways, why = kin.line_path(name, q, up)
                if why is None:
                    fways = tools._followable(q, ways)
                    idx = 0
                    while idx < len(fways) and not tools._spent(status):
                        cn = min(config.transit_chunk_size, len(fways) - idx)
                        state, status, used = _step_actions(
                            state, [({name: fways[idx + k]}, {}) for k in range(cn)]
                        )
                        steps_used += used
                        idx += cn
                    lifted[name] = round(dz, 3)
                    break
            if tools._spent(status):
                break

        error = error_of(state)
        swing = 0
        while error > tol and swing < max_steps and not tools._spent(status):
            # Estimate steps needed from max joint gap (~0.2 rad/step); chunk conservatively
            est = max(1, int(error / 0.22))
            cn = min(config.transit_chunk_size, max_steps - swing, est)
            target_j = {name: start_joints[name] for name in arms}
            state, status, used = _step_actions(state, [(target_j, {}) for _ in range(cn)])
            steps_used += used
            swing += used
            error = error_of(state)
        out: dict[str, Any] = {
            "arm": arm,
            "reached": error <= tol,
            "max_joint_error_rad": round(error, 4),
            "steps_used": steps_used,
        }
        if lifted:
            out["lifted_m"] = lifted
        return out

    def skydive_grip(*args: Any, **kwargs: Any) -> dict[str, Any]:
        controller.mark_action_started()
        controller.check_preempt()
        return orig_grip(*args, **kwargs)

    tk._tools["locate"] = skydive_locate
    tk._tools["move_pose"] = skydive_move_pose
    tk._tools["grip"] = skydive_grip
    tk._tools["home"] = skydive_home

    orig_exec = tk.execute_tool

    def skydive_exec(name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        try:
            return orig_exec(name, input_dict)
        except TurnPreempted:
            try:
                obs = tools._obs(prims)
                tk.state.record(obs, tk._status())
            except Exception:
                pass
            raise

    tk.execute_tool = skydive_exec
