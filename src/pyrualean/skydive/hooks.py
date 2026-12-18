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
from .frame_diff import VisualTargetTracker, restore_degraded_rgb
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
                    cams = getattr(tk.robo, "CAMERAS", ()) or ()
                    if "cam_head" in cams:
                        tk.robo.show("cam_head")
                    want_wrist = (
                        self.preempted_event.kind == "grasp_slip"
                        or bool(getattr(self.config, "auto_attach_wrist_on_preempt", False))
                    )
                    if want_wrist:
                        arm = (self.preempted_event.data or {}).get("arm") or "right"
                        if f"cam_{arm}_wrist" in cams:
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
    want_jpeg = str(config.image_transport_format or "png").strip().lower() in ("jpg", "jpeg")
    for name in wanted:
        try:
            raw = tk.robo.artifact(name)
            if want_jpeg and not raw.startswith(b"\xff\xd8\xff"):
                import io as _io

                from PIL import Image

                with Image.open(_io.BytesIO(raw)) as pil_img:
                    raw, _ = encode_image_fast(
                        pil_img,
                        fmt="jpeg",
                        jpeg_quality=config.jpeg_quality,
                        jpeg_subsampling=config.jpeg_subsampling,
                    )
            images.append(raw)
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
                jpeg_subsampling=config.jpeg_subsampling,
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
    live_fn = getattr(backend, "latest_camera_rgb", None)
    if callable(live_fn):
        try:
            arr = live_fn(camera, render=render)
            if arr is not None:
                return np.asarray(arr)
        except Exception:
            pass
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
            # Use dict.get directly so _LazyCameraViews never triggers a Mesa render off-thread!
            view = dict.get(views, camera) if isinstance(views, dict) else views.get(camera)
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
    custom_attach = getattr(backend, "attach_duplex_hooks", None)
    if callable(custom_attach):
        return custom_attach(robo, controller, config)
    tk = getattr(backend, "toolkit", None)
    if tk is None:
        return hooks
    hooks.remember(robo, "image")
    hooks.remember(tk, "execute_tool")
    tools_before = dict(getattr(tk, "_tools", None) or {})
    if tools_before:
        hooks.undo.append(lambda: tk._tools.update(tools_before))
    session_obj = getattr(tk, "session", None)
    if session_obj is not None:
        hooks.remember(session_obj, "views", "_skydive_views_hooked")
    scene = getattr(session_obj, "scene", None)
    if scene is not None:
        hooks.remember(scene, "act", "_skydive_act_hooked")

    # 1. Cached + persistent keep-alive + speculative-prefetch SAM3 client (installed before async store for prewarm)
    is_libero = hasattr(tk, "session") and hasattr(tk, "scene")
    is_robodojo = hasattr(tk, "_primitives") and hasattr(tk, "_tools")
    if is_libero:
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
    elif is_robodojo:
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

    # 2. Zero-stall async step recording + on-demand lazy single-camera rendering (RoboDojo + LIBERO)
    ensure_vision_fn = None
    ensure_camera_fn = None
    if is_robodojo and config.enable_lazy_vision:
        _env = getattr(tk._primitives, "env", None)
        if callable(getattr(_env, "ensure_vision", None)):
            def _ensure_vis() -> dict[str, Any]:
                obs = _env.ensure_vision()
                tk._primitives._last_obs = obs
                return obs

            ensure_vision_fn = _ensure_vis
    elif is_libero and config.enable_lazy_vision:
        def _ensure_libero_cam(cam_name: str) -> dict[str, Any]:
            views = tk.session.views()
            return views[cam_name] if cam_name in views else views.get(cam_name)

        ensure_camera_fn = _ensure_libero_cam
    prewarm_fn = hooks.sam3_wrapper.prewarm_image if hooks.sam3_wrapper is not None else None
    if config.enable_async_step_io:
        hooks.async_writer = install_async_step_store(
            tk,
            png_compress_level=config.png_compress_level,
            image_transport_format=config.image_transport_format,
            jpeg_quality=config.jpeg_quality,
            ensure_vision_fn=ensure_vision_fn,
            ensure_camera_fn=ensure_camera_fn,
            prewarm_fn=prewarm_fn,
        )

    # 3. Attach backend-specific Tier-0 reflexes and motion chunking
    if is_libero:
        _hook_libero_toolkit(tk, robo, controller, config)
    elif is_robodojo:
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

    # Lazy per-camera rendering + non-privileged quality-gated RGB restoration on session.views().
    # Renders ONLY the specific camera accessed (e.g. cam_head, skipping unused cam_wrist!),
    # cached per scene.steps, with fast (~1.5 ms) bilateral restoration only on heavy noise/exposure!
    if not getattr(session, "_skydive_views_hooked", False):
        use_restore = bool(getattr(config, "enable_quality_gated_restore", True))
        use_lazy = bool(getattr(config, "enable_lazy_vision", True))

        class _LazyCameraViews(dict):
            """Dict of LIBERO camera views that renders each camera strictly on demand."""

            def __init__(self, _scene: Any, _valid_cams: tuple[str, ...]) -> None:
                super().__init__()
                self._scene = _scene
                self._valid_cams = _valid_cams

            def _render_one(self, cam_name: str) -> dict[str, Any]:
                if dict.__contains__(self, cam_name):
                    return dict.__getitem__(self, cam_name)
                cam_view = self._scene.view(cam_name)
                if (
                    use_restore
                    and isinstance(cam_view, dict)
                    and cam_view.get("color") is not None
                    and not cam_view.get("_pyrua_restored")
                ):
                    clean, info = restore_degraded_rgb(cam_view["color"])
                    if info.get("restored"):
                        cam_view["color"] = clean
                        cam_view["_pyrua_restored"] = True
                        controller.telemetry.record_reflex(
                            "quality_gated_restore",
                            camera=cam_name,
                            actions=info.get("actions"),
                            sigma=info.get("sigma"),
                            mean_luma=info.get("mean_luma"),
                        )
                dict.__setitem__(self, cam_name, cam_view)
                return cam_view

            def __contains__(self, key: object) -> bool:
                return key in self._valid_cams or dict.__contains__(self, key)

            def __getitem__(self, key: str) -> dict[str, Any]:
                if dict.__contains__(self, key):
                    return dict.__getitem__(self, key)
                if key in self._valid_cams:
                    return self._render_one(key)
                raise KeyError(key)

            def get(self, key: str, default: Any = None) -> Any:
                if key in self._valid_cams or dict.__contains__(self, key):
                    return self[key]
                return default

            def items(self):  # type: ignore[override]
                for c in self._valid_cams:
                    self._render_one(c)
                return dict.items(self)

        valid_cams = tuple(ldt.CAMERAS)

        def hooked_views(*args: Any, **kwargs: Any) -> dict[str, Any]:
            if session._views_at != session.scene.steps or not isinstance(
                session._views, _LazyCameraViews
            ):
                lazy_v = _LazyCameraViews(session.scene, valid_cams)
                if not use_lazy:
                    for c in valid_cams:
                        lazy_v._render_one(c)
                session._views = lazy_v
                session._views_at = session.scene.steps
            return session._views

        session.views = hooked_views
        session._skydive_views_hooked = True

    def _invalidate_sam3_cache() -> None:
        sam3 = getattr(session, "sam3_client", None)
        cache = getattr(sam3, "_cache", None)
        if isinstance(cache, dict):
            cache.clear()

    # Intercept `locate` to register non-privileged visual tracking anchors (with exact SAM3 mask
    # on cam_head, or 3D-projected cam_head anchor when located from cam_right_wrist!)
    def skydive_locate(
        text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
    ) -> dict[str, Any]:
        controller.mark_action_started()
        res = orig_locate(text_prompt=text_prompt, camera=camera, min_score=min_score)
        if res.get("found") and res.get("center_xyz") is not None:
            try:
                if camera == "cam_head":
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
                else:
                    # Non-head locate (e.g. cam_right_wrist): project 3D center_xyz into cam_head
                    # ONLY when no recent exact cam_head anchor already tracks this object!
                    cxyz = tuple(float(v) for v in res["center_xyz"][:3])
                    if not controller.tracker.has_recent_near(
                        cxyz, current_step=int(session.scene.steps), radius_m=0.06, max_age_steps=80
                    ):
                        hview = session.views().get("cam_head") or {}
                        hcolor = hview.get("color")
                        hintr = hview.get("intrinsic_matrix")
                        hextr = hview.get("extrinsic_matrix")
                        if hcolor is not None and hintr is not None and hextr is not None:
                            proj = VisualTargetTracker.project_world_to_pixel(cxyz, hintr, hextr)
                            if proj is not None:
                                pr, pc, pd = proj
                                hh, hw = hcolor.shape[:2]
                                if 16 <= pr < hh - 16 and 16 <= pc < hw - 16:
                                    rob_m = scene.robot_pixels("cam_head")
                                    if rob_m is None or not bool(rob_m[int(round(pr)), int(round(pc))]):
                                        obj_span = max(
                                            float(res.get("length_m") or 0.08),
                                            float(res.get("width_m") or 0.08),
                                            0.07,
                                        )
                                        fx = float(np.asarray(hintr)[0, 0])
                                        half_px = max(14, min(68, int(round(0.55 * obj_span * fx / max(pd, 0.2)))))
                                        proj_res = dict(res)
                                        proj_res["centroid_rc"] = (int(round(pr)), int(round(pc)))
                                        proj_res["box_px"] = [
                                            max(0.0, pc - half_px),
                                            max(0.0, pr - half_px),
                                            min(float(hw), pc + half_px),
                                            min(float(hh), pr + half_px),
                                        ]
                                        controller.register_locate(
                                            prompt=text_prompt,
                                            camera="cam_head",
                                            result=proj_res,
                                            color_rgb=hcolor,
                                            mask=None,
                                            depth_m=hview.get("depth"),
                                            intrinsic=hintr,
                                            extrinsic=hextr,
                                            step=session.scene.steps,
                                            projected_box=True,
                                        )
            except Exception:
                pass
        return res

    class _VisualServoReplan(Exception):
        def __init__(
            self,
            new_xyz: tuple[float, float, float],
            delta: tuple[float, float, float],
            delta_yaw_deg: float = 0.0,
        ) -> None:
            self.new_xyz = new_xyz
            self.delta = delta
            self.delta_yaw_deg = float(delta_yaw_deg)

    active_motion: dict[str, Any] = {
        "in_move": False,
        "slip": None,
        "anchor": None,
        "target_xyz": None,
        "cur_xyz": None,
        "step_n": 0,
        "can_replan": False,
        "inline_servo": False,
        "live_update": None,
        "sam3_reacquires_left": 0,
    }

    held_by_grip: dict[str, bool] = {"holding": False}

    def _reacquire_libero(prompt: str, *, consume_move_budget: bool = True) -> dict[str, Any] | None:
        if consume_move_budget:
            if active_motion["sam3_reacquires_left"] <= 0:
                return None
            active_motion["sam3_reacquires_left"] -= 1
        _invalidate_sam3_cache()
        try:
            res = orig_locate(text_prompt=prompt, camera="cam_head", min_score=0.2)
        except Exception:
            return None
        if res.get("found"):
            try:
                view = session.views().get("cam_head") or {}
                color = view.get("color")
                if color is not None:
                    mask = None
                    sam3 = getattr(session, "sam3_client", None)
                    peek = getattr(sam3, "peek_cached", None)
                    if callable(peek):
                        seg = peek(color, text_prompt=prompt, min_score=0.2)
                        if seg is not None and getattr(seg, "found", False):
                            if getattr(seg, "mask", None) is not None:
                                mask = np.asarray(seg.mask, dtype=bool)
                    # Refresh anchor appearance template while preserving original center_xyz
                    # AND shifting origin_mask_xy/z so follow-up delta_xyz stays consistent!
                    old_anchor = next(
                        (a for a in reversed(controller.tracker._anchors) if a.prompt == prompt),
                        None,
                    )
                    if old_anchor is None:
                        old_anchor = active_motion.get("anchor")
                    orig_center = old_anchor.center_xyz if old_anchor is not None else None
                    controller.register_locate(
                        prompt=prompt,
                        camera="cam_head",
                        result=res,
                        color_rgb=color,
                        mask=mask,
                        depth_m=view.get("depth"),
                        intrinsic=view.get("intrinsic_matrix"),
                        extrinsic=view.get("extrinsic_matrix"),
                        step=session.scene.steps,
                    )
                    new_anchor = controller.tracker._anchors[-1] if controller.tracker._anchors else None
                    if new_anchor is not None and orig_center is not None and new_anchor.prompt == prompt:
                        nxyz = new_anchor.last_xyz
                        dx_r = nxyz[0] - orig_center[0]
                        dy_r = nxyz[1] - orig_center[1]
                        dz_r = nxyz[2] - orig_center[2]
                        new_anchor.center_xyz = orig_center
                        if new_anchor.origin_mask_xy is not None:
                            new_anchor.origin_mask_xy = (
                                new_anchor.origin_mask_xy[0] - dx_r,
                                new_anchor.origin_mask_xy[1] - dy_r,
                            )
                        if new_anchor.origin_mask_z is not None:
                            new_anchor.origin_mask_z = new_anchor.origin_mask_z - dz_r
                        cur_active = active_motion.get("anchor")
                        if cur_active is not None and cur_active.prompt == prompt:
                            active_motion["anchor"] = new_anchor
            except Exception:
                pass
        return res

    def _audit_reacquire_libero(prompt: str) -> dict[str, Any] | None:
        return _reacquire_libero(prompt, consume_move_budget=False)

    # Intercept `scene.act` to run full 20 Hz preemption + SlipReflex + VisualServoReflex v2 +
    # Tier-0 SceneChangeMonitor WITHOUT breaking `ldt.servo`'s continuous OSC state!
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
                try:
                    slip_mon.update(opening, tcp_pos)
                except TurnPreempted:
                    held_by_grip["holding"] = False
                    raise

            # Tier-0 Decoupled Medium Clock: 5 Hz VisualServoReflex v2 + depth-gated SceneChangeMonitor
            # Only polls cam_head when tracking an anchor or on active horizontal approach/carry
            # (never on vertical lifts/retreats!), using exact 5 Hz cadence (stride=4) so early
            # obstacles/relocations at steps 4..12 are caught cleanly with single-camera lazy render!
            anchor = active_motion["anchor"]
            want_servo = anchor is not None and active_motion["can_replan"]
            want_scene = bool(
                active_motion["in_move"]
                and config.enable_scene_change_preempt
                and active_motion.get("monitor_scene", False)
            )
            want_hand = bool(
                active_motion["in_move"]
                and getattr(config, "enable_visual_hand_safety", False)
                and controller.hand_safety is not None
            )
            if (want_servo or want_scene or want_hand) and not scene.over():
                active_motion["step_n"] += 1
                stride = max(1, int(config.visual_servo_stride))
                hand_stride = min(2, stride)
                do_main = active_motion["step_n"] % stride == 0
                do_hand = want_hand and (active_motion["step_n"] % hand_stride == 0)
                if do_main or do_hand:
                    try:
                        view = session.views()["cam_head"]
                        rgb = view.get("color")
                        depth = view.get("depth")
                        intr = view.get("intrinsic_matrix")
                        extr = view.get("extrinsic_matrix")
                        rob_mask_cache: dict[str, Any] = {}

                        def _lazy_robot_mask() -> Any:
                            if "m" not in rob_mask_cache:
                                rob_mask_cache["m"] = scene.robot_pixels("cam_head")
                            return rob_mask_cache["m"]

                        if do_hand and rgb is not None and controller.hand_safety is not None:
                            hres = controller.hand_safety.observe(
                                rgb, depth, robot_mask=_lazy_robot_mask()
                            )
                            if hres.triggered:
                                if controller.steering.gate is not None:
                                    controller.steering.gate.raise_hazard(hres.reason)
                                ev_h = controller.steering.push_safety_stop(
                                    hres.reason,
                                    source="visual_hand_safety",
                                    skin_ratio=hres.skin_ratio,
                                    centroid_uv=hres.centroid_uv,
                                    min_depth_m=hres.min_depth_m,
                                )
                                controller.telemetry.record_reflex(
                                    "human_hand_estop",
                                    skin_ratio=hres.skin_ratio,
                                    centroid_uv=hres.centroid_uv,
                                    min_depth_m=hres.min_depth_m,
                                )
                                controller._awaiting_replan_event = ev_h
                                controller._awaiting_preempt_t = time.perf_counter()
                                raise TurnPreempted(ev_h)
                            if hres.cleared and getattr(config, "visual_hand_auto_resume", True):
                                if controller.steering.gate is not None:
                                    controller.steering.gate.clear_hazard()
                                controller.telemetry.record_reflex("human_hand_cleared")

                        if do_main and want_scene and rgb is not None:
                            ev_sc = controller.check_scene_change(
                                rgb,
                                int(scene.steps),
                                robot_mask_fn=_lazy_robot_mask,
                                depth_m=depth,
                                intrinsic=intr,
                                extrinsic=extr,
                                reacquire_fn=(
                                    _audit_reacquire_libero
                                    if getattr(config, "enable_warm_sam3_reacquire", True)
                                    else None
                                ),
                                preempt_on_global_shift=bool(
                                    getattr(config, "preempt_on_global_shift", False)
                                ),
                                clear_anchors=False,
                                is_carrying=bool(active_motion.get("is_carrying", False)),
                            )
                            if ev_sc.triggered and ev_sc.kind == "global_visual_shift":
                                _invalidate_sam3_cache()
                                # Global camera/theme/noise shift invalidates 2D pixel templates
                                # across moves without moving 3D objects -> clear stale 2D tracker
                                # anchors and suppress pixel-template visual_servo_preempt!
                                controller.tracker.clear()
                                active_motion["can_replan"] = False
                                want_servo = False

                        if do_main and want_servo and rgb is not None and depth is not None:
                            reacq_cb = (
                                _reacquire_libero
                                if (
                                    getattr(config, "enable_warm_sam3_reacquire", True)
                                    and active_motion["sam3_reacquires_left"] > 0
                                )
                                else None
                            )
                            upd = controller.check_visual_servo(
                                anchor,
                                rgb,
                                depth,
                                intr,
                                extr,
                                robot_mask_fn=_lazy_robot_mask,
                                reacquire_fn=reacq_cb,
                                reacquire_min_score=float(
                                    getattr(config, "warm_sam3_reacquire_min_score", 0.40)
                                ),
                            )
                            if upd.status == "smooth_drift":
                                t_xyz = active_motion["target_xyz"]
                                c_xyz = active_motion["cur_xyz"]
                                # Apply velocity lead (#3) on confirmed continuous motion + 4-DoF z/yaw (#4)
                                lead_dx = (
                                    (upd.lead_xyz[0] - upd.new_xyz[0])
                                    if (upd.lead_xyz is not None and upd.new_xyz is not None)
                                    else 0.0
                                )
                                lead_dy = (
                                    (upd.lead_xyz[1] - upd.new_xyz[1])
                                    if (upd.lead_xyz is not None and upd.new_xyz is not None)
                                    else 0.0
                                )
                                new_tx = t_xyz[0] + upd.delta_xyz[0] + lead_dx
                                new_ty = t_xyz[1] + upd.delta_xyz[1] + lead_dy
                                new_tz = t_xyz[2] + upd.delta_xyz[2]
                                if (
                                    math.hypot(new_tx - c_xyz[0], new_ty - c_xyz[1]) >= 0.014
                                    or abs(new_tz - c_xyz[2]) >= 0.022
                                    or abs(upd.delta_yaw_deg) >= 12.0
                                ):
                                    if active_motion["inline_servo"]:
                                        # #5 Zero-Stutter: queue live target injection directly into active OSC loop!
                                        active_motion["live_update"] = (
                                            (new_tx, new_ty, new_tz),
                                            upd.delta_xyz,
                                            upd.delta_yaw_deg,
                                        )
                                    else:
                                        raise _VisualServoReplan(
                                            (new_tx, new_ty, new_tz),
                                            upd.delta_xyz,
                                            upd.delta_yaw_deg,
                                        )
                    except TurnPreempted:
                        _invalidate_sam3_cache()
                        raise
                    except _VisualServoReplan:
                        raise
                    except Exception:
                        pass
            return ok

        scene.act = hooked_act
        scene._skydive_act_hooked = True

    def _zero_stutter_move_pose(
        cur_xyz: list[float],
        arm: str,
        gripper: float,
        pitch: float | None,
        yaw: float | None,
        roll: float | None,
        path: str,
        slip_mon: SlipMonitor,
        approaching_anchor: Any,
        target_xyz: tuple[float, float, float],
        applied_shift: list[float],
    ) -> dict[str, Any]:
        """#5 Zero-stutter 20 Hz OSC servo with live in-place 4-DoF target injection (no controller reset!)."""
        from ..hosts.libero_scene import rotvec, site_rotation

        err = ldt._arm_error(arm)
        if err or path not in ("auto", "line", "joint"):
            return orig_move_pose(
                xyz=cur_xyz, arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll, path=path
            )
        grip = ldt._grip_value(session, gripper)
        q = scene.joints()
        start = scene.tcp_pose()
        cur_ang = rk.angles(start[:3, :3])
        want = tuple(
            float(v) if v is not None else c for v, c in zip((pitch, yaw, roll), cur_ang, strict=True)
        )
        target = ldt._pose(cur_xyz, want)
        flipped = ldt._pose(cur_xyz, (want[0], want[1], want[2] + 180.0))
        empty = (
            scene.opening() >= ldt.OPEN_FOR_HALF_TURN
            and grip <= 0.0
            and not (grip == 0.0 and session.grip_command > 0)
        )
        options = []
        first_why: str | None = None
        for t in (target, flipped) if empty else (target,):
            ways, joints, taken, why, note, q_goal, goal_p_mat = ldt._plan(session, q, start, t, path)
            if why is None:
                travel = float(np.sum(np.abs(np.asarray(q_goal) - q)))
                options.append((note is not None, travel, ways, joints, taken, t, goal_p_mat, note))
            elif first_why is None or first_why.startswith("out of reach"):
                first_why = why
        if not options:
            return orig_move_pose(
                xyz=cur_xyz, arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll, path=path
            )
        _near, _travel, ways, postures, taken, chosen, goal_mat, note = min(
            options, key=lambda o: (o[0], o[1])
        )
        base_angles = rk.angles(chosen[:3, :3])
        if chosen is flipped:
            half = (
                "took the pose turned half a turn about the pointing direction (the empty "
                "fingers are interchangeable): yaw / roll read 180 off"
            )
            note = f"{note}; {half}" if note else half

        fr = scene.frame
        osc_path = [
            (fr.point_libero(c[:3, 3]), fr.rotation_libero(site_rotation(c[:3, :3]))) for c in ways
        ]
        goal_p, goal_r = osc_path[-1]
        near = 0
        least_p = least_r = math.inf
        idle = 0
        seen: list[tuple[float, float, bool]] = []
        steps = 0
        outcome = "limit"
        inline_replans = 0
        max_inline_replans = 8

        active_motion["in_move"] = True
        active_motion["inline_servo"] = True
        active_motion["live_update"] = None
        active_motion["slip"] = slip_mon if slip_mon.carrying else None
        active_motion["anchor"] = approaching_anchor
        active_motion["target_xyz"] = target_xyz
        active_motion["cur_xyz"] = cur_xyz
        active_motion["step_n"] = 0
        active_motion["can_replan"] = approaching_anchor is not None
        active_motion["sam3_reacquires_left"] = int(getattr(config, "warm_sam3_max_per_move", 2))
        # Exact Release OSC settle tolerances (zero precision degradation on elevated cabinets/rims!)
        settle_m = ldt.SETTLE_M
        rest_mps = ldt.REST_MPS
        rest_radps = ldt.REST_RADPS

        try:
            while True:
                if scene.over():
                    outcome = "over"
                    break
                p, r = scene.site_pose_libero()
                v, w = scene.tcp_velocity()
                e_goal_p = float(np.linalg.norm(goal_p - p))
                e_goal_r = float(np.linalg.norm(rotvec(goal_r @ r.T)))
                at_rest = (
                    float(np.linalg.norm(v)) < rest_mps
                    and float(np.linalg.norm(w)) < rest_radps
                )
                if e_goal_p < settle_m and e_goal_r < ldt.SETTLE_RAD and at_rest:
                    outcome = "reached"
                    break
                idle = (
                    0
                    if (e_goal_p < least_p - ldt.PROGRESS_M or e_goal_r < least_r - ldt.PROGRESS_RAD)
                    else idle + 1
                )
                slow = (
                    float(np.linalg.norm(v)) < ldt.SLOW_MPS
                    and float(np.linalg.norm(w)) < ldt.SLOW_RADPS
                )
                seen.append((e_goal_p, e_goal_r, slow))
                if len(seen) > ldt.STALL_ACTIONS:
                    then_p, then_r, _ = seen[-1 - ldt.STALL_ACTIONS]
                    held = all(was_slow for _, _, was_slow in seen[-ldt.STALL_ACTIONS :])
                    if held and e_goal_p > then_p - ldt.PROGRESS_M and e_goal_r > then_r - ldt.PROGRESS_RAD:
                        outcome = "stopped"
                        break
                if idle >= ldt.HELD_ACTIONS:
                    outcome = "stopped"
                    break
                least_p, least_r = min(least_p, e_goal_p), min(least_r, e_goal_r)
                if steps >= ldt.MAX_MOTION_ACTIONS:
                    outcome = "limit"
                    break
                best, best_d = near, math.inf
                for j in range(near, len(osc_path)):
                    d = float(np.linalg.norm(osc_path[j][0] - p)) + 0.1 * float(
                        np.linalg.norm(rotvec(osc_path[j][1] @ r.T))
                    )
                    if d < best_d:
                        best, best_d = j, d
                near = best
                ahead = min(near + ldt.LOOKAHEAD, len(osc_path) - 1)
                cp, cr = osc_path[ahead]
                e_p = cp - p
                e_r = rotvec(cr @ r.T)
                offsets = np.concatenate(
                    [
                        np.clip((e_p - ldt.LEAD_S * v) / ldt.SPAN_M, -1.0, 1.0),
                        np.clip((e_r - ldt.LEAD_S * w) / ldt.SPAN_RAD, -ldt.ROT_CAP, ldt.ROT_CAP),
                    ]
                )
                posture = None if postures is None else postures[ahead]
                if not ldt._act(session, offsets, grip, posture):
                    outcome = "over"
                    break
                steps += 1

                # Apply any queued 4-DoF visual-servo update IN-PLACE without breaking OSC momentum!
                live = active_motion.get("live_update")
                if live is not None:
                    active_motion["live_update"] = None
                    if inline_replans < max_inline_replans:
                        new_xyz_t, d_xyz, d_yaw = live
                        new_angles = (base_angles[0], base_angles[1] + float(d_yaw), base_angles[2])
                        new_t = ldt._pose(new_xyz_t, new_angles)
                        nw, nj, _, nwhy, _, _, ngoal = ldt._plan(
                            session, scene.joints(), scene.tcp_pose(), new_t, path
                        )
                        if nwhy is None and nw:
                            osc_path = [
                                (fr.point_libero(c[:3, 3]), fr.rotation_libero(site_rotation(c[:3, :3])))
                                for c in nw
                            ]
                            goal_p, goal_r = osc_path[-1]
                            postures = nj
                            goal_mat = ngoal
                            chosen = new_t
                            cur_xyz[0], cur_xyz[1], cur_xyz[2] = new_xyz_t
                            applied_shift[0], applied_shift[1], applied_shift[2] = d_xyz
                            near = 0
                            least_p = least_r = math.inf
                            idle = 0
                            seen.clear()
                            inline_replans += 1
                            if inline_replans >= max_inline_replans:
                                active_motion["can_replan"] = False
                        else:
                            # Relocated target is unreachable from current posture -> escalate to VLM!
                            ev = controller.steering.push_reflex(
                                "target_moved",
                                f"target relocated to {[round(v, 3) for v in new_xyz_t]} which is unreachable ({nwhy})",
                                new_xyz=[round(v, 4) for v in new_xyz_t],
                            )
                            raise TurnPreempted(ev)
        finally:
            active_motion["in_move"] = False
            active_motion["inline_servo"] = False
            active_motion["live_update"] = None
            active_motion["slip"] = None
            active_motion["anchor"] = None
            active_motion["can_replan"] = False

        now_pose = scene.tcp_pose()
        now = ldt._summary(now_pose)
        dist = float(np.linalg.norm(now_pose[:3, 3] - np.asarray(cur_xyz)))
        turn = rk.rotation_error(now_pose[:3, :3], chosen[:3, :3])
        result: dict[str, Any] = {
            "arm": ldt.ARM,
            "target_xyz": [round(v, 4) for v in cur_xyz],
            "target_angles": {
                "pitch": round(want[0], 1),
                "yaw": round(want[1], 1),
                "roll": round(want[2], 1),
            },
            "start_xyz": [round(float(v), 4) for v in start[:3, 3]],
            "steps_used": steps,
            "path": taken,
            "final_xyz": now["xyz"],
            "final_angles": {k: now[k] for k in ("pitch", "yaw", "roll")},
            "dist_to_target_m": round(dist, 4),
            "orientation_error_deg": round(turn, 1),
            "reached": bool(dist <= ldt.ARRIVE_M and turn <= ldt.ARRIVE_DEG),
            "ik_error": None,
        }
        if any(abs(v) > 1e-4 for v in applied_shift):
            loc_str = ""
            if approaching_anchor is not None:
                loc_str = (
                    f" ({approaching_anchor.prompt!r} now at "
                    f"{[round(v, 4) for v in approaching_anchor.last_xyz]})"
                )
            servo_note = (
                f"visual servo adjusted target by "
                f"[{applied_shift[0]:+.3f}, {applied_shift[1]:+.3f}, {applied_shift[2]:+.3f}] m "
                f"to follow moving target{loc_str}"
            )
            note = f"{note}; {servo_note}" if note else servo_note
        if note:
            result["note"] = note
        goal_gap = float(np.linalg.norm(now_pose[:3, 3] - goal_mat[:3, 3]))
        if outcome in ("stopped", "limit") and (
            goal_gap > ldt.ARRIVE_M or rk.rotation_error(now_pose[:3, :3], goal_mat[:3, :3]) > ldt.ARRIVE_DEG
        ):
            result["blocked"] = (
                f"the motion ran out of its native actions ({ldt.MAX_MOTION_ACTIONS} at most for one move) "
                f"{goal_gap:.3f} m short of where it was going"
                if outcome == "limit"
                else "the arm stopped short of the planned pose: something is in the way"
            )
        return result

    # Track explicit held state per arm from set_gripper(CLOSE) so closing an empty wide-open
    # gripper during move_to never false-triggers SlipMonitor!
    rd_held_by_grip: dict[str, bool] = {"left": False, "right": False}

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

        # Decouple carry detection:
        # - carrying_for_slip: strict >=0.06 so thin bowl rims/drawers never false-trigger SlipMonitor
        # - carrying_for_servo: >=0.015 so even thin bowl rims get full receptacle visual servo!
        start_opening = float(scene.opening())
        grip_cmd = ldt._grip_value(session, gripper)
        if grip_cmd < 0.0:
            held_by_grip["holding"] = False
        carrying_for_slip = bool(
            held_by_grip["holding"]
            and grip_cmd >= 0.0
            and 0.06 <= start_opening <= 0.88
        )
        carrying_for_servo = bool(
            held_by_grip["holding"]
            and grip_cmd >= 0.0
            and 0.015 <= start_opening <= 0.92
        )
        slip_mon = SlipMonitor(controller, arm, start_opening, carrying_for_slip)

        try:
            target_xyz = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        except Exception:
            return orig_move_pose(
                xyz=xyz, arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll, path=path
            )

        cur_tcp = scene.tcp_pose()[:3, 3]
        xy_travel = math.hypot(target_xyz[0] - float(cur_tcp[0]), target_xyz[1] - float(cur_tcp[1]))
        is_retreat_or_in_place = xy_travel < 0.035 and target_xyz[2] >= float(cur_tcp[2]) - 0.02
        is_descending_place = bool(carrying_for_servo and target_xyz[2] < float(cur_tcp[2]) - 0.02)
        approaching_anchor = None
        if (
            config.enable_visual_servo_reflex
            and (
                (not carrying_for_servo and not is_retreat_or_in_place and start_opening > 0.5)
                or (
                    carrying_for_servo
                    and (xy_travel >= 0.06 or is_descending_place)
                    and getattr(config, "enable_receptacle_visual_servo", True)
                )
            )
        ):
            # Wider 9.5 cm match radius when carrying toward large baskets/plates/cabinets!
            match_radius = 0.095 if carrying_for_servo else 0.045
            approaching_anchor = controller.tracker.match_target(
                target_xyz, current_step=scene.steps, max_xy_dist_m=match_radius
            )

        cur_xyz = list(target_xyz)
        applied_shift = [0.0, 0.0, 0.0]
        # Inherit live tracked drift offset for follow-up approach/lower moves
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

        # For straight-down placement (lower, xy_travel < 0.06): inherit any ALREADY-tracked
        # shift above cleanly, then disable fresh mid-descent replanning so hovering a held object
        # 2 cm over a static plate never causes a false sideways visual_servo_adjust!
        if is_descending_place and xy_travel < 0.06:
            approaching_anchor = None

        # Step-0 Pre-Move Anchor Verification: before moving 1 mm toward a previously located
        # target/receptacle (e.g. a plate relocated while grasping the bowl!), run a <1 ms check
        # on unoccluded cam_head; ONLY apply a Step-0 shift when warm SAM3 actually confirmed the
        # relocation (reacquired_via_sam3=True -> zero Base template-drift false positives!).
        if (
            approaching_anchor is not None
            and applied_shift == [0.0, 0.0, 0.0]
            and int(scene.steps) > int(approaching_anchor.registered_step) + 4
        ):
            try:
                v0 = session.views()["cam_head"]
                rgb0 = v0.get("color")
                depth0 = v0.get("depth")
                intr0 = v0.get("intrinsic_matrix")
                extr0 = v0.get("extrinsic_matrix")
                if rgb0 is not None and depth0 is not None:
                    active_motion["anchor"] = approaching_anchor
                    active_motion["sam3_reacquires_left"] = int(
                        getattr(config, "warm_sam3_max_per_move", 2)
                    )
                    reacq_cb0 = (
                        _reacquire_libero
                        if getattr(config, "enable_warm_sam3_reacquire", True)
                        else None
                    )
                    upd0 = controller.check_visual_servo(
                        approaching_anchor,
                        rgb0,
                        depth0,
                        intr0,
                        extr0,
                        robot_mask_fn=lambda: scene.robot_pixels("cam_head"),
                        reacquire_fn=reacq_cb0,
                        reacquire_min_score=float(
                            getattr(config, "warm_sam3_reacquire_min_score", 0.40)
                        ),
                        allow_single_frame_vanish=True,
                        preempt_on_unresolved=False,
                        max_reacquire_shift_m=0.45,
                    )
                    approaching_anchor = active_motion.get("anchor") or approaching_anchor
                    if (
                        upd0.status == "smooth_drift"
                        and upd0.reacquired_via_sam3
                        and upd0.shift_m >= config.visual_servo_smooth_min_m
                    ):
                        cur_xyz[0] = target_xyz[0] + upd0.delta_xyz[0]
                        cur_xyz[1] = target_xyz[1] + upd0.delta_xyz[1]
                        cur_xyz[2] = target_xyz[2] + upd0.delta_xyz[2]
                        applied_shift = [upd0.delta_xyz[0], upd0.delta_xyz[1], upd0.delta_xyz[2]]
            except Exception:
                pass

        # Enable mid-motion localized scene monitoring on active approach/horizontal transit;
        # materialize single cam_head baseline ONCE at step 0 so early obstacles (steps 1..8)
        # are ALWAYS caught cleanly against the true pre-motion RGB+depth frame!
        active_motion["is_carrying"] = bool(carrying_for_servo)
        active_motion["monitor_scene"] = bool(
            approaching_anchor is not None or (not is_retreat_or_in_place and xy_travel >= 0.08)
        )
        if config.enable_scene_change_preempt and active_motion["monitor_scene"]:
            try:
                v0_sc = session.views()["cam_head"]
                controller.scene_monitor.reset_motion(v0_sc.get("color"), depth_m=v0_sc.get("depth"))
            except Exception:
                controller.scene_monitor.reset_motion(None)

        # #5 Zero-Stutter OSC Servo ONLY when tracking an anchor (live 4-DoF target injection!);
        # when approaching_anchor is None, delegate directly to orig_move_pose below for 100%
        # bit-identical Release OSC precision (zero Base/obstacle regression!).
        if approaching_anchor is not None and getattr(config, "enable_zero_stutter_servo", True):
            return _zero_stutter_move_pose(
                cur_xyz=cur_xyz,
                arm=arm,
                gripper=gripper,
                pitch=pitch,
                yaw=yaw,
                roll=roll,
                path=path,
                slip_mon=slip_mon,
                approaching_anchor=approaching_anchor,
                target_xyz=target_xyz,
                applied_shift=applied_shift,
            )

        max_replan_rounds = 4
        total_steps = 0
        start_xyz = [round(float(v), 4) for v in scene.tcp_pose()[:3, 3]]
        try:
            for round_idx in range(max_replan_rounds):
                active_motion["in_move"] = True
                active_motion["inline_servo"] = False
                active_motion["slip"] = slip_mon if slip_mon.carrying else None
                active_motion["anchor"] = approaching_anchor
                active_motion["target_xyz"] = target_xyz
                active_motion["cur_xyz"] = cur_xyz
                active_motion["step_n"] = 0
                active_motion["can_replan"] = (
                    approaching_anchor is not None and round_idx < max_replan_rounds - 1
                )
                active_motion["sam3_reacquires_left"] = int(
                    getattr(config, "warm_sam3_max_per_move", 2)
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
                    cur_xyz[0], cur_xyz[1], cur_xyz[2] = rep.new_xyz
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
            active_motion["in_move"] = False
            active_motion["slip"] = None
            active_motion["anchor"] = None
            active_motion["can_replan"] = False

        return orig_move_pose(
            xyz=cur_xyz, arm=arm, gripper=gripper, pitch=pitch, yaw=yaw, roll=roll, path=path
        )

    def skydive_grip(*args: Any, **kwargs: Any) -> dict[str, Any]:
        controller.mark_action_started()
        controller.check_preempt()
        res = orig_grip(*args, **kwargs)
        try:
            cmd = float(kwargs.get("gripper", args[1] if len(args) > 1 else 1.0))
        except Exception:
            cmd = 0.0
        if cmd < 0.0:
            held_by_grip["holding"] = False
        elif cmd > 0.0:
            op = float(res.get("opening", scene.opening()))
            is_hold = bool(res.get("holding", False) and 0.015 <= op <= 0.92)
            held_by_grip["holding"] = is_hold
            if is_hold:
                # Object is now in the robot's hand -> remove its static table anchor so lifting
                # it never fires a false "target vanished" preempt while keeping receptacle anchors!
                try:
                    tcp = scene.tcp_pose()[:3, 3]
                    controller.tracker.remove_near((float(tcp[0]), float(tcp[1])), radius_m=0.12)
                except Exception:
                    pass
        return res

    def skydive_home(*args: Any, **kwargs: Any) -> dict[str, Any]:
        controller.mark_action_started()
        controller.check_preempt()
        return orig_home(*args, **kwargs)

    tk._tools["locate"] = skydive_locate
    tk._tools["move_pose"] = skydive_move_pose
    tk._tools["grip"] = skydive_grip
    tk._tools["home"] = skydive_home

    # Lazy on-demand step recording for STATEFUL LIBERO tools (zero eager 2-camera CPU Mesa renders
    # during move_pose/grip/home; cameras render strictly on demand when show/image/locate runs!)
    orig_exec = tk.execute_tool
    use_lazy_exec = bool(config.enable_lazy_vision and config.enable_async_step_io)

    def _record_state_only() -> int:
        return tk.state.record(
            {
                "vision": {},
                "state": ldt.raw_state(scene),
                "instruction": scene.task_language,
            },
            tk._status(),
        )

    def skydive_exec(name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        if use_lazy_exec and name in ldt.STATEFUL:
            kwargs = dict(input_dict or {})
            handler = tk._tools.get(name)
            if handler is None:
                return {"error": f"this LIBERO host has no tool {name!r}"}
            with tk._lock:
                try:
                    payload = handler(**kwargs)
                except TurnPreempted:
                    try:
                        tk._log_actions()
                        _record_state_only()
                    except Exception:
                        pass
                    raise
                except ldt.Cancelled:
                    payload = {"interrupted": True, "code": "tool_cancelled"}
                except TypeError as exc:
                    return {"error": f"{name}: {exc}"}
                tk._log_actions()
                step = _record_state_only()
                return tk._envelope(step, name, payload)
        try:
            return orig_exec(name, input_dict)
        except TurnPreempted:
            # Record latest physical state so the next turn sees the exact mid-air frame & pose!
            try:
                if use_lazy_exec:
                    _record_state_only()
                else:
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
    orig_segment = tk._tools.get("segment")
    orig_back_project = tk._tools.get("back_project")
    use_lazy_vision = bool(
        getattr(config, "enable_lazy_vision", True)
        and callable(getattr(prims.env, "ensure_vision", None))
    )

    def _ensure_vision() -> dict[str, Any]:
        if use_lazy_vision:
            obs = prims.env.ensure_vision()
            prims._last_obs = obs
            steps = getattr(tk, "state", None)
            pend = getattr(steps, "_pending_vision", None)
            pop_fn = getattr(steps, "_populate_step_vision", None)
            if isinstance(pend, set) and steps.records and (len(steps.records) - 1) in pend and callable(pop_fn):
                pop_fn(len(steps.records) - 1, obs)
            return obs
        return tools._obs(prims)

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
        *,
        state_only: bool = False,
    ) -> tuple[dict[str, Any], dict[str, Any], int]:
        """Execute 1 or more native actions using ``env.step_chunk`` with optional lazy vision!"""
        controller.check_preempt()
        prims._check_cancelled()
        step_chunk_fn = getattr(prims.env, "step_chunk", None)
        want_so = bool(state_only and use_lazy_vision)
        if callable(step_chunk_fn) and (len(way_chunk) > 1 or want_so):
            actions = [_build_action(state, j, g) for j, g in way_chunk]
            try:
                _obs_step, _r, _d, info = step_chunk_fn(actions, state_only=want_so)
            except TypeError:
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
        _ensure_vision()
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

    # Track explicit held state per arm from set_gripper(CLOSE) so closing an empty wide-open
    # gripper during move_to never false-triggers SlipMonitor!
    rd_held_by_grip: dict[str, bool] = {"left": False, "right": False}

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
        if grip is not None and grip > 0.0:
            rd_held_by_grip[arm] = False
        carrying = bool(
            rd_held_by_grip.get(arm, False)
            and (grip == 0.0 or (grip is None and tools._closed_last(prims, arm)))
            and 0.05 <= start_opening <= 0.88
        )
        slip_mon = SlipMonitor(controller, arm, start_opening, carrying)
        stall_mon = StallMonitor(controller, arm)

        approaching_anchor = None
        base_xyz = list(xyz_list)
        applied_shift = [0.0, 0.0, 0.0]
        xy_travel = math.hypot(xyz_list[0] - float(start[0]), xyz_list[1] - float(start[1]))
        is_retreat_or_in_place = xy_travel < 0.035 and xyz_list[2] >= float(start[2]) - 0.02
        if empty and not is_retreat_or_in_place and config.enable_visual_servo_reflex:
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
        sam3_reacquires_left = int(getattr(config, "warm_sam3_max_per_move", 2))
        idx = 0

        def _reacquire_robodojo(prompt: str) -> dict[str, Any] | None:
            nonlocal sam3_reacquires_left, approaching_anchor
            if sam3_reacquires_left <= 0:
                return None
            sam3_reacquires_left -= 1
            try:
                _ensure_vision()
                res = orig_locate(text_prompt=prompt, camera="cam_head", min_score=0.2)
            except Exception:
                return None
            if res.get("found"):
                try:
                    obs_r = prims._last_obs or tools._obs(prims)
                    cam_r = (obs_r.get("vision") or {}).get("cam_head") or {}
                    if cam_r.get("color") is not None:
                        orig_c = approaching_anchor.center_xyz if approaching_anchor is not None else None
                        intr_r = cam_r.get("intrinsic_matrix")
                        extr_r = tools.extrinsic_of(cam_r)
                        if intr_r is None or extr_r is None:
                            from ..hosts import robodojo_sight as _sight

                            _hv = _sight.head_view()
                            intr_r = [[_hv.fx, 0.0, _hv.cx], [0.0, _hv.fy, _hv.cy], [0.0, 0.0, 1.0]]
                            extr_r = _hv.pose
                        controller.register_locate(
                            prompt=prompt,
                            camera="cam_head",
                            result=res,
                            color_rgb=cam_r["color"],
                            depth_m=tools.depth_image(cam_r),
                            intrinsic=intr_r,
                            extrinsic=extr_r,
                            step=controller._step_counter,
                        )
                        if controller.tracker._anchors and orig_c is not None:
                            na = controller.tracker._anchors[-1]
                            if na.prompt == prompt:
                                nxyz_r = na.last_xyz
                                dx_r = nxyz_r[0] - orig_c[0]
                                dy_r = nxyz_r[1] - orig_c[1]
                                dz_r = nxyz_r[2] - orig_c[2]
                                na.center_xyz = orig_c
                                if na.origin_mask_xy is not None:
                                    na.origin_mask_xy = (
                                        na.origin_mask_xy[0] - dx_r,
                                        na.origin_mask_xy[1] - dy_r,
                                    )
                                if na.origin_mask_z is not None:
                                    na.origin_mask_z = na.origin_mask_z - dz_r
                                approaching_anchor = na
                except Exception:
                    pass
            return res

        def _shift_ways_jacobian(rem_ways: list[list[float]], dxyz: np.ndarray) -> list[list[float]] | None:
            """#5 Fast (<0.5 ms) local damped Jacobian shift for small smooth drifts (<3.2 cm)."""
            if not rem_ways:
                return None
            q_end = np.asarray(rem_ways[-1], dtype=float)
            p0 = kin.tcp(kin.fk(arm, q_end))
            jac = np.zeros((3, len(q_end)), dtype=float)
            eps = 1e-3
            for j in range(len(q_end)):
                qp = q_end.copy()
                qp[j] += eps
                jac[:, j] = (kin.tcp(kin.fk(arm, qp)) - p0) / eps
            jjt = jac @ jac.T + (0.025**2) * np.eye(3)
            dq = jac.T @ np.linalg.solve(jjt, dxyz)
            if float(np.max(np.abs(dq))) > 0.25:
                return None
            q_check = q_end + dq
            if float(np.linalg.norm(kin.tcp(kin.fk(arm, q_check)) - (p0 + dxyz))) > 0.005:
                return None
            shifted: list[list[float]] = []
            n_rem = len(rem_ways)
            for k, w in enumerate(rem_ways):
                frac = (k + 1) / n_rem
                qw = np.asarray(w, dtype=float) + dq * frac
                if kin.clearance_violations(arm, qw):
                    return None
                shifted.append(qw.tolist())
            return shifted

        while idx < len(ways):
            rem = len(ways) - idx
            if approaching_anchor is not None and rem > 6:
                chunk_n = min(rem, max(1, min(8, config.transit_chunk_size)))
                # Only capture full RGB-D if we will actually run visual-servo after this chunk!
                chunk_so = chunk_n >= rem
            elif carrying:
                chunk_n = min(rem, max(1, getattr(config, "carry_chunk_size", 8)))
                chunk_so = True
            else:
                chunk_n = min(rem, max(1, config.transit_chunk_size))
                chunk_so = True
            batch = [({arm: ways[idx + k]}, {arm: grip}) for k in range(chunk_n)]
            state, status, used = _step_actions(state, batch, state_only=chunk_so)
            steps += used
            idx += used
            if tools._spent(status):
                break

            q_cur = tools._joints(state, arm)
            tcp_cur = tuple(float(v) for v in kin.tcp(kin.fk(arm, q_cur)))
            cmd_tcp = tuple(float(v) for v in kin.tcp(kin.fk(arm, ways[idx - 1])))

            # Tier-0 SlipReflex
            try:
                slip_mon.update(tools._opening(state, arm), tcp_cur)
            except TurnPreempted:
                rd_held_by_grip[arm] = False
                raise

            # Tier-0 Early StallReflex (stops pushing into obstacles/table!)
            if stall_mon.check(tcp_cur, cmd_tcp):
                if used > 1 and not tools._spent(status):
                    state, status, used_hold = _step_actions(
                        state, [({arm: q_cur}, {arm: grip})], state_only=True
                    )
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
                            reacquire_fn=(
                                _reacquire_robodojo
                                if (
                                    getattr(config, "enable_warm_sam3_reacquire", True)
                                    and sam3_reacquires_left > 0
                                )
                                else None
                            ),
                            reacquire_min_score=float(
                                getattr(config, "warm_sam3_reacquire_min_score", 0.40)
                            ),
                        )
                        if upd.status == "smooth_drift":
                            lead_dx = (
                                (upd.lead_xyz[0] - upd.new_xyz[0])
                                if (upd.lead_xyz is not None and upd.new_xyz is not None)
                                else 0.0
                            )
                            lead_dy = (
                                (upd.lead_xyz[1] - upd.new_xyz[1])
                                if (upd.lead_xyz is not None and upd.new_xyz is not None)
                                else 0.0
                            )
                            new_xyz = [
                                base_xyz[0] + upd.delta_xyz[0] + lead_dx,
                                base_xyz[1] + upd.delta_xyz[1] + lead_dy,
                                base_xyz[2] + upd.delta_xyz[2],
                            ]
                            step_dxyz = np.array(
                                [
                                    new_xyz[0] - xyz_list[0],
                                    new_xyz[1] - xyz_list[1],
                                    new_xyz[2] - xyz_list[2],
                                ],
                                dtype=float,
                            )
                            step_norm = float(np.linalg.norm(step_dxyz))
                            if step_norm >= 0.012 or abs(upd.delta_yaw_deg) >= 8.0:
                                # #5 Try fast local damped Jacobian shift for small smooth drifts first!
                                jac_ways = (
                                    _shift_ways_jacobian(ways[idx:], step_dxyz)
                                    if (
                                        getattr(config, "enable_zero_stutter_servo", True)
                                        and step_norm < 0.032
                                        and abs(upd.delta_yaw_deg) < 8.0
                                    )
                                    else None
                                )
                                if jac_ways is not None:
                                    ways = jac_ways
                                    idx = 0
                                    xyz_list = new_xyz
                                    goal, _ = tools._target(arm, q_cur, new_xyz, *goal_angles)
                                    applied_shift = list(upd.delta_xyz)
                                    replan_count += 1
                                else:
                                    ang_upd = (
                                        goal_angles[0],
                                        goal_angles[1] + float(upd.delta_yaw_deg),
                                        goal_angles[2],
                                    )
                                    new_t, _ = tools._target(arm, q_cur, new_xyz, *ang_upd)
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
        is_air_transit = bool(empty and xyz_list[2] >= kin.TABLE_Z + 0.08)
        settle_pos_tol = 0.008 if is_air_transit else 0.005
        settle_rot_tol = 3.5 if is_air_transit else 2.0
        if not early_stalled:
            settle_rem = tools.SETTLE_ACTIONS
            while settle_rem > 0:
                if tools._spent(status):
                    break
                q_cur = tools._joints(state, arm)
                err_q = max(abs(a - b) for a, b in zip(q_cur, final_q, strict=True))
                if err_q < (0.018 if is_air_transit else 0.01):
                    break
                cur_fk = kin.fk(arm, q_cur)
                if (
                    float(np.linalg.norm(kin.tcp(cur_fk) - np.asarray(xyz_list))) < settle_pos_tol
                    and kin.rotation_error(cur_fk[:3, :3], goal[:3, :3]) < settle_rot_tol
                ):
                    break
                sn = min(settle_rem, 3 if err_q > 0.04 else (2 if err_q > 0.02 else 1))
                state, status, used = _step_actions(
                    state, [({arm: final_q}, {arm: grip}) for _ in range(sn)], state_only=True
                )
                steps += used
                settle_rem -= used
                tcp_cur = tuple(float(v) for v in kin.tcp(kin.fk(arm, tools._joints(state, arm))))
                try:
                    slip_mon.update(tools._opening(state, arm), tcp_cur)
                except TurnPreempted:
                    rd_held_by_grip[arm] = False
                    raise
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
                        cn = min(max(config.transit_chunk_size, 12), len(fways) - idx)
                        state, status, used = _step_actions(
                            state, [({name: fways[idx + k]}, {}) for k in range(cn)], state_only=True
                        )
                        steps_used += used
                        idx += used
                    lifted[name] = round(dz, 3)
                    break
            if tools._spent(status):
                break

        error = error_of(state)
        swing = 0
        while error > tol and swing < max_steps and not tools._spent(status):
            est = max(1, int(error / 0.20))
            cn = min(max(config.transit_chunk_size, 12), max_steps - swing, est)
            target_j = {name: start_joints[name] for name in arms}
            state, status, used = _step_actions(
                state, [(target_j, {}) for _ in range(cn)], state_only=True
            )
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

    def skydive_grip(
        arm: str = "right",
        gripper: Any = 1,
        opening: float | None = None,
    ) -> dict[str, Any]:
        controller.mark_action_started()
        controller.check_preempt()
        if config.transit_chunk_size <= 1 and not use_lazy_vision:
            return orig_grip(arm=arm, gripper=gripper, opening=opening)
        if arm not in tools.ARMS:
            return {"error": "arm must be 'left' or 'right'"}
        command = tools._command(gripper)
        if command is None:
            return {"error": "gripper must be 1 (close) or -1 (open)"}
        if opening is not None:
            try:
                opening = float(opening)
            except (TypeError, ValueError):
                return {"error": "opening must be a number between 0 and 1"}
            if command < 0.5 or not 0.0 < opening <= 1.0:
                return {"error": "opening is for an open command, between 0 (excluded) and 1"}
            command = opening
        state = tools._obs(prims)["state"]
        hold = {a: tools._joints(state, a) for a in tools.ARMS}
        before = tools._opening(state, arm)
        steps = 0
        status: dict[str, Any] = {}
        last = before
        # Fast chunked gripper stroke with state_only (~20x less render overhead, identical opening)
        bursts = (5, 2, 2, 1) if command == 0.0 else (4, 2, 2, 2)
        for burst in bursts:
            if steps >= tools.GRIP_MAX_ACTIONS or tools._spent(status):
                break
            bn = min(burst, tools.GRIP_MAX_ACTIONS - steps)
            state, status, used = _step_actions(
                state, [(hold, {arm: command}) for _ in range(bn)], state_only=True
            )
            steps += used
            now = tools._opening(state, arm)
            if abs(now - last) < tools.GRIP_STILL:
                break
            last = now
        measured = tools._opening(state, arm)
        closing = command == 0.0
        holding = bool(closing and measured > tools.HOLD_MIN_OPENING)
        if not closing:
            rd_held_by_grip[arm] = False
        else:
            is_hold = bool(holding and 0.05 <= measured <= 0.88)
            rd_held_by_grip[arm] = is_hold
            if is_hold:
                try:
                    tcp_g = kin.tcp(kin.fk(arm, tools._joints(state, arm)))
                    controller.tracker.remove_near((float(tcp_g[0]), float(tcp_g[1])), radius_m=0.12)
                except Exception:
                    pass
        width = tools.GRIP_ZERO_M + tools.GRIP_SPAN_M * measured if holding else 0.0
        return {
            "arm": arm,
            "gripper": "closed" if closing else "open",
            "opening": round(measured, 3),
            "opening_before": round(before, 3),
            "holding": holding,
            "width_m": round(width, 4) if closing else None,
            "steps_used": steps,
            "status": {k: status[k] for k in ("step", "step_limit") if k in status},
        }

    tk._tools["locate"] = skydive_locate
    tk._tools["move_pose"] = skydive_move_pose
    tk._tools["grip"] = skydive_grip
    tk._tools["home"] = skydive_home
    if callable(orig_segment):
        def skydive_segment(*args: Any, **kwargs: Any) -> dict[str, Any]:
            controller.mark_action_started()
            _ensure_vision()
            return orig_segment(*args, **kwargs)
        tk._tools["segment"] = skydive_segment
    if callable(orig_back_project):
        def skydive_back_project(*args: Any, **kwargs: Any) -> dict[str, Any]:
            _ensure_vision()
            return orig_back_project(*args, **kwargs)
        tk._tools["back_project"] = skydive_back_project

    orig_exec = tk.execute_tool

    def skydive_exec(name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        try:
            return orig_exec(name, input_dict)
        except TurnPreempted:
            try:
                obs = _ensure_vision()
                tk.state.record(obs, tk._status())
            except Exception:
                pass
            raise

    tk.execute_tool = skydive_exec
