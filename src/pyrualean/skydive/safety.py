# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Two-tier safety stack (T1 fast probe + T2 trajectory/loop monitor) and release gate.

Mirrors Skydive's ``两级安全栈 (T1 激活探针 + T2 推理监控) -> 放行闸门``:
- **T1 Fast Pre-Execution Probe (<0.5 ms)**: Runs synchronously before EVERY streamed
  Python statement executes: enforces AST sandbox restrictions (:func:`blocked_names`),
  checks active safety/hazard interlocks, and validates obvious static kinematic safety
  constraints (e.g. table-piercing Z targets far below table top).
- **T2 Async Trajectory & Loop Monitor**: Tracks 3-axis stagnation (repeated code hash,
  consecutive zero-frame-diff turns, repeated IK/blocked failures) and produces clean
  non-privileged recovery hints + optional gentle temperature bump so Qwen3.8-27B escapes
  local failure loops without burning call/action budgets.
- **ReleaseGate**: Enforces passthrough vs pause-confirm vs emergency-halt on flagged
  actions or live external safety hazard signals.
"""

from __future__ import annotations

import ast
import hashlib
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ..sandbox import blocked_names


@dataclass(frozen=True)
class SafetyVerdict:
    """Decision returned by the Two-Tier Safety Stack / Release Gate."""

    action: str  # "allow" | "block" | "pause" | "preempt"
    tier: str  # "T1" | "T2" | "gate"
    reason: str = ""
    hint: str = ""


class ReleaseGate:
    """Action release gate: passthrough, pause-for-confirmation, or emergency halt."""

    def __init__(
        self,
        *,
        mode: str = "passthrough",
        confirm_callback: Callable[[str, str], bool] | None = None,
    ) -> None:
        self.mode = mode  # "passthrough" | "confirm"
        self._confirm_callback = confirm_callback
        self._hazard_lock = threading.Lock()
        self._hazard_active = False
        self._hazard_reason = ""
        self._hazard_cleared = threading.Event()
        self._hazard_cleared.set()

    @property
    def hazard_active(self) -> bool:
        with self._hazard_lock:
            return self._hazard_active

    @property
    def hazard_reason(self) -> str:
        with self._hazard_lock:
            return self._hazard_reason

    def raise_hazard(self, reason: str) -> None:
        with self._hazard_lock:
            self._hazard_active = True
            self._hazard_reason = str(reason)
            self._hazard_cleared.clear()

    def clear_hazard(self) -> None:
        with self._hazard_lock:
            self._hazard_active = False
            self._hazard_reason = ""
            self._hazard_cleared.set()

    def wait_until_clear(self, timeout_s: float = 30.0) -> bool:
        return self._hazard_cleared.wait(timeout=timeout_s)

    def evaluate(self, verdict: SafetyVerdict, statement: str) -> SafetyVerdict:
        if self.hazard_active:
            return SafetyVerdict(
                action="preempt",
                tier="gate",
                reason=f"safety_hazard: {self.hazard_reason}",
            )
        if verdict.action == "allow":
            return verdict
        if verdict.action == "pause" and self.mode == "confirm" and self._confirm_callback:
            if self._confirm_callback(verdict.reason, statement):
                return SafetyVerdict("allow", "gate", f"confirmed: {verdict.reason}")
            return SafetyVerdict("block", "gate", f"denied: {verdict.reason}")
        return verdict


def _extract_literal_move_z(stmt: str) -> list[float]:
    """Quick AST check (<0.2 ms) for literal z targets in ``robo.move_to([x, y, z], ...)``."""
    try:
        tree = ast.parse(stmt)
    except SyntaxError:
        return []
    zs: list[float] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "move_to"):
            continue
        arg = node.args[0] if node.args else None
        if arg is None:
            for kw in node.keywords:
                if kw.arg == "xyz":
                    arg = kw.value
                    break
        if isinstance(arg, (ast.List, ast.Tuple)) and len(arg.elts) == 3:
            z_node = arg.elts[2]
            if isinstance(z_node, ast.Constant) and isinstance(z_node.value, (int, float)):
                zs.append(float(z_node.value))
            elif (
                isinstance(z_node, ast.UnaryOp)
                and isinstance(z_node.op, ast.USub)
                and isinstance(z_node.operand, ast.Constant)
                and isinstance(z_node.operand.value, (int, float))
            ):
                zs.append(-float(z_node.operand.value))
    return zs


class SafetyStack:
    """Two-tier safety & stagnation monitor for PyRUA-Duplex."""

    def __init__(
        self,
        *,
        gate: ReleaseGate | None = None,
        table_z: float = 0.765,
        enable_t1: bool = True,
        enable_t2: bool = True,
        no_change_limit: int = 3,
        repeat_code_limit: int = 3,
        temp_bump: float = 0.15,
        max_temp: float = 0.85,
    ) -> None:
        self.gate = gate or ReleaseGate()
        self.table_z = float(table_z)
        self.enable_t1 = bool(enable_t1)
        self.enable_t2 = bool(enable_t2)
        self.no_change_limit = int(no_change_limit)
        self.repeat_code_limit = int(repeat_code_limit)
        self.temp_bump = float(temp_bump)
        self.max_temp = float(max_temp)

        # T2 rolling history
        self._code_hashes: deque[str] = deque(maxlen=8)
        self._no_change_streak = 0
        self._error_streak = 0
        self._blocked_streak = 0
        self._pending_temp_override: float | None = None

    def t1_probe(self, statement: str) -> SafetyVerdict:
        """T1 (<0.5 ms) pre-execution probe before dispatching a streamed statement."""
        if self.gate.hazard_active:
            return SafetyVerdict(
                action="preempt",
                tier="T1",
                reason=f"safety_hazard: {self.gate.hazard_reason}",
            )
        if not self.enable_t1:
            return SafetyVerdict("allow", "T1")
        bad = blocked_names(statement)
        if bad:
            return SafetyVerdict(
                action="block",
                tier="T1",
                reason=(
                    f"SandboxError: {', '.join(bad)} may not be used by policy code; "
                    "the cell was not run.  Stay within the documented `robo` API."
                ),
            )
        # Hard guard against extreme absurd Z coordinates (e.g., typo 0.08 instead of 0.80)
        # that would always fail IK / slam into the table. Keep margin generous (-0.15 m below
        # table top) so legitimate low grasps or floor scenes in LIBERO-Object are never blocked!
        for z in _extract_literal_move_z(statement):
            if z < self.table_z - 0.15:
                return SafetyVerdict(
                    action="block",
                    tier="T1",
                    reason=(
                        f"T1 safety probe: literal target z={z:.3f} is >0.15 m below table_top_z="
                        f"{self.table_z:.3f}; check frame/coordinates before moving."
                    ),
                )
        return self.gate.evaluate(SafetyVerdict("allow", "T1"), statement)

    def t2_observe_turn(
        self,
        *,
        code: str,
        frame_changed: bool | None,
        had_exception: bool,
        had_blocked: bool,
        had_motion: bool,
        base_temperature: float | None,
    ) -> str | None:
        """T2 turn-level progress/loop watchdog; returns concise diagnostic hint if stagnant."""
        if not self.enable_t2:
            return None

        # Normalize whitespace & comments for repeat detection
        norm = "\n".join(
            line.strip()
            for line in code.splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
        code_hash = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:12] if norm else ""
        repeated_code = False
        if code_hash:
            self._code_hashes.append(code_hash)
            if len(self._code_hashes) >= self.repeat_code_limit:
                tail = list(self._code_hashes)[-self.repeat_code_limit :]
                if len(set(tail)) == 1:
                    repeated_code = True
            # Also catch A <-> B 2-step cycle
            if len(self._code_hashes) >= 4:
                h = list(self._code_hashes)[-4:]
                if h[0] == h[2] and h[1] == h[3] and h[0] != h[1]:
                    repeated_code = True

        if frame_changed is False and had_motion:
            self._no_change_streak += 1
        elif frame_changed is True:
            self._no_change_streak = 0

        self._error_streak = self._error_streak + 1 if had_exception else 0
        self._blocked_streak = self._blocked_streak + 1 if had_blocked else 0

        hints: list[str] = []
        if repeated_code:
            hints.append("repeated identical/cyclic code detected; vary approach pose, pitch, or arm")
        if self._no_change_streak >= self.no_change_limit:
            hints.append(
                f"scene visually unchanged for {self._no_change_streak} motion turns; "
                "re-locate target and inspect wrist/head view"
            )
            self._no_change_streak = 0
        if self._blocked_streak >= 2:
            hints.append(
                "arm repeatedly blocked; lift higher (+0.08 m) or adjust pitch/yaw before approaching"
            )
            self._blocked_streak = 0

        if hints:
            if base_temperature is not None:
                self._pending_temp_override = min(
                    self.max_temp, float(base_temperature) + self.temp_bump
                )
            return "; ".join(hints)
        self._pending_temp_override = None
        return None

    def pop_temperature_override(self) -> float | None:
        val, self._pending_temp_override = self._pending_temp_override, None
        return val


@dataclass(frozen=True)
class HandIntrusionResult:
    """Result of one live RGB(-D) visual human-hand / arm safety check (<1 ms)."""

    detected: bool
    triggered: bool
    cleared: bool
    skin_ratio: float
    centroid_uv: tuple[float, float] | None = None
    min_depth_m: float | None = None
    reason: str = ""


def _downsample_hw(arr: np.ndarray, target_h: int = 120, target_w: int = 160) -> np.ndarray:
    h, w = arr.shape[:2]
    sy = max(1, h // target_h)
    sx = max(1, w // target_w)
    return arr[::sy, ::sx]


def _skin_mask_ycrcb(rgb_f: np.ndarray) -> np.ndarray:
    """Pure-numpy YCrCb + RGB human skin chromaticity mask (fast, diverse skin tones, ~0.3 ms)."""
    r = rgb_f[..., 0]
    g = rgb_f[..., 1]
    b = rgb_f[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.500000 * b
    cr = 128.0 + 0.500000 * r - 0.418688 * g - 0.081312 * b
    # Standard Chai-Ngan / Kovac skin bounds, rejecting grey/white/metallic robot links
    return (
        (y >= 45.0)
        & (y <= 245.0)
        & (cr >= 133.0)
        & (cr <= 178.0)
        & (cb >= 75.0)
        & (cb <= 128.0)
        & (r > g)
        & ((r - g) >= 10.0)
        & (r > b)
    )


def _erode3x3(mask: np.ndarray) -> np.ndarray:
    """3x3 binary erosion in pure numpy (suppresses isolated sensor/lighting speckles)."""
    if mask.shape[0] < 3 or mask.shape[1] < 3:
        return mask
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    return (
        p[:-2, :-2]
        & p[:-2, 1:-1]
        & p[:-2, 2:]
        & p[1:-1, :-2]
        & p[1:-1, 1:-1]
        & p[1:-1, 2:]
        & p[2:, :-2]
        & p[2:, 1:-1]
        & p[2:, 2:]
    )


class HumanHandSafetyMonitor:
    """Non-privileged RGB(-D) real-time human hand / forearm intrusion monitor (~0.8 ms/frame).

    Works identically on real RGB-D cameras (e.g. RealSense) and MuJoCo/Isaac simulation:
    - Captures a workspace baseline frame so warm-colored tables, wooden props, or static
      background objects NEVER cause false alarms.
    - Detects newly entered skin-chromaticity foreground outside any robot mask (optionally
      depth-gated to reject shadows/background motion far behind the workspace).
    - Uses fast hysteresis confirmation (default 2 frames) to trip ``ReleaseGate.raise_hazard``
      + ``SteeringChannel.push_safety_stop`` immediately (<50-100 ms), and automatically clears
      the hazard once the hand withdraws for ``clear_frames`` consecutive frames.
    """

    def __init__(
        self,
        *,
        min_skin_ratio: float = 0.006,
        clear_skin_ratio: float = 0.0025,
        min_rgb_delta: float = 18.0,
        min_depth_delta_m: float = 0.025,
        max_workspace_depth_m: float = 2.0,
        confirm_frames: int = 2,
        clear_frames: int = 3,
    ) -> None:
        self.min_skin_ratio = float(min_skin_ratio)
        self.clear_skin_ratio = float(clear_skin_ratio)
        self.min_rgb_delta = float(min_rgb_delta)
        self.min_depth_delta_m = float(min_depth_delta_m)
        self.max_workspace_depth_m = float(max_workspace_depth_m)
        self.confirm_frames = max(1, int(confirm_frames))
        self.clear_frames = max(1, int(clear_frames))

        self._lock = threading.Lock()
        self._base_rgb: np.ndarray | None = None
        self._base_depth: np.ndarray | None = None
        self._base_skin: np.ndarray | None = None
        self._detect_streak = 0
        self._clear_streak = 0
        self._active = False
        self.trigger_count = 0

    @property
    def active(self) -> bool:
        with self._lock:
            return self._active

    def reset_baseline(
        self,
        rgb: np.ndarray,
        depth: np.ndarray | None = None,
    ) -> None:
        """Record the clear-workspace reference frame (ignores static warm-colored objects)."""
        ds_rgb = _downsample_hw(np.asarray(rgb)).astype(np.float32)
        ds_depth = (
            _downsample_hw(np.asarray(depth)).astype(np.float32) if depth is not None else None
        )
        base_skin = _skin_mask_ycrcb(ds_rgb)
        with self._lock:
            self._base_rgb = ds_rgb
            self._base_depth = ds_depth
            self._base_skin = base_skin
            self._detect_streak = 0
            self._clear_streak = 0

    def observe(
        self,
        rgb: np.ndarray,
        depth: np.ndarray | None = None,
        *,
        robot_mask: np.ndarray | None = None,
    ) -> HandIntrusionResult:
        """Inspect one live RGB(-D) frame and return intrusion state + edge triggers."""
        ds_rgb = _downsample_hw(np.asarray(rgb)).astype(np.float32)
        if ds_rgb.ndim != 3 or ds_rgb.shape[2] < 3:
            return HandIntrusionResult(False, False, False, 0.0)
        ds_rgb = ds_rgb[..., :3]
        ds_depth = (
            _downsample_hw(np.asarray(depth)).astype(np.float32) if depth is not None else None
        )
        ds_rmask = (
            _downsample_hw(np.asarray(robot_mask)).astype(bool)
            if robot_mask is not None
            else None
        )

        with self._lock:
            if self._base_rgb is None or self._base_rgb.shape != ds_rgb.shape:
                self._base_rgb = ds_rgb.copy()
                self._base_depth = ds_depth.copy() if ds_depth is not None else None
                self._base_skin = _skin_mask_ycrcb(ds_rgb)
                return HandIntrusionResult(False, False, False, 0.0)

            diff = np.mean(np.abs(ds_rgb - self._base_rgb), axis=-1)
            fg = diff >= self.min_rgb_delta
            skin_now = _skin_mask_ycrcb(ds_rgb)
            # Exclude static baseline skin-toned table/props unless they moved substantially closer in depth
            new_skin = fg & skin_now & (~self._base_skin)

            if ds_depth is not None and self._base_depth is not None and ds_depth.shape == ds_rgb.shape[:2]:
                valid_d = np.isfinite(ds_depth) & (ds_depth > 0.05) & (ds_depth < self.max_workspace_depth_m)
                base_valid = np.isfinite(self._base_depth) & (self._base_depth > 0.05)
                closer = valid_d & base_valid & ((self._base_depth - ds_depth) >= max(0.04, self.min_depth_delta_m))
                # Either new RGB-foreground skin at valid depth, OR skin pixels physically closer
                # than the static table/background in 3D depth (catches hands over wooden tables!)
                new_skin = (new_skin & valid_d) | (skin_now & closer)

            if ds_rmask is not None and ds_rmask.shape == new_skin.shape:
                new_skin = new_skin & (~ds_rmask)

            # Suppress isolated single-pixel noise via 3x3 erosion (hand/forearm is always a solid blob)
            clean_skin = _erode3x3(new_skin)
            total_px = float(max(1, clean_skin.size))
            ratio = float(np.count_nonzero(clean_skin)) / total_px

            centroid_uv: tuple[float, float] | None = None
            min_d: float | None = None
            if ratio > 0.0:
                ys, xs = np.nonzero(clean_skin)
                centroid_uv = (
                    round(float(np.mean(xs)) / float(clean_skin.shape[1]), 3),
                    round(float(np.mean(ys)) / float(clean_skin.shape[0]), 3),
                )
                if ds_depth is not None and ds_depth.shape == clean_skin.shape:
                    dvals = ds_depth[ys, xs]
                    dvals = dvals[np.isfinite(dvals) & (dvals > 0.05)]
                    if dvals.size:
                        min_d = round(float(np.percentile(dvals, 10)), 3)

            triggered = False
            cleared = False
            detected = ratio >= self.min_skin_ratio

            if not self._active:
                if detected:
                    self._detect_streak += 1
                    if self._detect_streak >= self.confirm_frames:
                        self._active = True
                        self._clear_streak = 0
                        self.trigger_count += 1
                        triggered = True
                else:
                    self._detect_streak = 0
            else:
                if ratio <= self.clear_skin_ratio:
                    self._clear_streak += 1
                    if self._clear_streak >= self.clear_frames:
                        self._active = False
                        self._detect_streak = 0
                        self._clear_streak = 0
                        cleared = True
                else:
                    self._clear_streak = 0

            reason = (
                f"human hand/arm detected in workspace (skin={ratio*100:.2f}%"
                + (f", depth={min_d:.2f}m" if min_d is not None else "")
                + (f", uv={centroid_uv}" if centroid_uv is not None else "")
                + ")"
                if (triggered or self._active)
                else ""
            )
            return HandIntrusionResult(
                detected=detected or self._active,
                triggered=triggered,
                cleared=cleared,
                skin_ratio=round(ratio, 5),
                centroid_uv=centroid_uv,
                min_depth_m=min_d,
                reason=reason,
            )


class VisualSafetyWatcher:
    """Background 15-20 Hz visual human-hand safety watcher for real robots and live streams.

    Polls a camera frame callback (e.g. live RealSense / cached ``cam_head`` RGB-D) on a daemon
    thread so emergency halt fires even during blocking hardware motions that do not invoke
    simulator step hooks. Automatically clears ``ReleaseGate`` when the hand withdraws.
    """

    def __init__(
        self,
        *,
        frame_provider: Callable[[], tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]],
        monitor: HumanHandSafetyMonitor,
        gate: ReleaseGate,
        steering: Any,
        telemetry: Any | None = None,
        poll_hz: float = 15.0,
        auto_clear: bool = True,
    ) -> None:
        self._frame_provider = frame_provider
        self.monitor = monitor
        self.gate = gate
        self.steering = steering
        self.telemetry = telemetry
        self.poll_interval_s = 1.0 / max(2.0, float(poll_hz))
        self.auto_clear = bool(auto_clear)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="pyrua-visual-safety", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop.is_set():
            t0 = time.perf_counter()
            try:
                rgb, depth, rmask = self._frame_provider()
                if rgb is not None:
                    res = self.monitor.observe(rgb, depth, robot_mask=rmask)
                    if res.triggered:
                        self.gate.raise_hazard(res.reason)
                        if self.steering is not None:
                            self.steering.push_safety_stop(
                                res.reason,
                                source="visual_hand_safety",
                                skin_ratio=res.skin_ratio,
                                centroid_uv=res.centroid_uv,
                                min_depth_m=res.min_depth_m,
                            )
                        if self.telemetry is not None:
                            self.telemetry.record_reflex(
                                "human_hand_estop",
                                skin_ratio=res.skin_ratio,
                                centroid_uv=res.centroid_uv,
                                min_depth_m=res.min_depth_m,
                            )
                    elif res.cleared and self.auto_clear:
                        self.gate.clear_hazard()
                        if self.telemetry is not None:
                            self.telemetry.record_reflex("human_hand_cleared")
            except Exception:
                pass
            dt = time.perf_counter() - t0
            wait_s = max(0.005, self.poll_interval_s - dt)
            self._stop.wait(wait_s)
