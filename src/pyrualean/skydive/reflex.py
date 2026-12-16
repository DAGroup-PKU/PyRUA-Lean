# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Tier-0 fast-action reflexes, live steering channel, and step-boundary preemption.

Directly maps Skydive's ``动作与打断嵌入 (u_{t-1}, ctrl, u_t)`` and ``快动作通路 (~5 Hz)``
onto PyRUA-Coder's robot backends without breaking the trained ``robo`` API:

1. :class:`SteeringChannel`: thread-safe asynchronous event queue for live human steering
   redirects, safety stops/clearances, and external interactive signals.
2. :class:`TurnPreempted`: soft preemption exception (distinct from fatal ``EpisodeFinished``!)
   that cleanly stops the active primitive at the next native step (<50 ms) while keeping the
   episode and Python REPL namespace alive for immediate replanning.
3. :class:`DuplexController`: coordinates:
   - **Preemption hook** checked before every native action / micro-chunk;
   - **SlipReflex**: aborts carry transit immediately if a held object slips out of the gripper;
   - **StallReflex**: freezes joints early when excess TCP lag grows with no progress;
   - **VisualServoReflex**: tracks moving targets via :class:`VisualTargetTracker` (~5-10 Hz,
     0 LLM wait) during open-gripper approach moves, updating remaining waypoints on the fly
     for smooth drift or preempting cleanly on large jumps;
   - **5 Hz Transit Micro-Chunking** on RoboDojo XPolicyLab (sending small chunks of 3 transit
     waypoints per WebSocket round-trip through ``deploy.py``'s native ``for action in actions:``
     loop, cutting 10 MB RGB-D transfer overhead by ~3x while keeping ~5 Hz reflex cadence!).
"""

from __future__ import annotations

import collections
import math
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .frame_diff import FrameDiffGate, TargetAnchor, TrackUpdate, VisualTargetTracker
from .safety import ReleaseGate
from .telemetry import SixClockTelemetry


@dataclass(frozen=True)
class PreemptionEvent:
    """One live interruption or Tier-0 reflex trigger."""

    kind: str  # "user_steer" | "safety_stop" | "grasp_slip" | "target_moved" | "stall"
    message: str
    timestamp: float = field(default_factory=time.perf_counter)
    data: dict[str, Any] = field(default_factory=dict)


class TurnPreempted(BaseException):
    """Soft preemption of the current Python cell / motion primitive.

    Subclasses ``BaseException`` (just like ``EpisodeFinished``) so bare ``except Exception:``
    inside model-written Python cells cannot accidentally swallow a live human redirect or
    emergency safety stop! Unlike ``EpisodeFinished``, the episode continues immediately on
    the next replanned turn.
    """

    def __init__(self, event: PreemptionEvent) -> None:
        super().__init__(f"{event.kind}: {event.message}")
        self.event = event


class SteeringChannel:
    """Thread-safe full-duplex steering & interruption queue (the ``ctrl`` channel)."""

    def __init__(self, gate: ReleaseGate | None = None) -> None:
        self._lock = threading.Lock()
        self._queue: collections.deque[PreemptionEvent] = collections.deque()
        self.preempt_flag = threading.Event()
        self.gate = gate
        self.history: list[PreemptionEvent] = []

    def push_steering(self, text: str, **data: Any) -> PreemptionEvent:
        """Inject a live human steering / redirect instruction at any moment."""
        ev = PreemptionEvent(kind="user_steer", message=str(text), data=dict(data))
        with self._lock:
            self._queue.append(ev)
            self.history.append(ev)
            self.preempt_flag.set()
        return ev

    def push_safety_stop(self, reason: str, **data: Any) -> PreemptionEvent:
        """Raise an immediate safety hazard stop (blocks further motion until cleared)."""
        if self.gate is not None:
            self.gate.raise_hazard(reason)
        ev = PreemptionEvent(kind="safety_stop", message=str(reason), data=dict(data))
        with self._lock:
            self._queue.append(ev)
            self.history.append(ev)
            self.preempt_flag.set()
        return ev

    def clear_safety_stop(self, note: str = "hazard cleared; you may resume") -> None:
        if self.gate is not None:
            self.gate.clear_hazard()
        # Note: clearing a hazard does NOT necessarily preempt an already-stopped turn;
        # it allows the resumed turn to proceed cleanly.
        self.history.append(PreemptionEvent(kind="safety_clear", message=note))

    def push_reflex(self, kind: str, message: str, **data: Any) -> PreemptionEvent:
        ev = PreemptionEvent(kind=kind, message=message, data=dict(data))
        with self._lock:
            self._queue.append(ev)
            self.history.append(ev)
            self.preempt_flag.set()
        return ev

    def has_pending(self) -> bool:
        return self.preempt_flag.is_set()

    def peek(self) -> PreemptionEvent | None:
        with self._lock:
            return self._queue[0] if self._queue else None

    def drain(self) -> list[PreemptionEvent]:
        with self._lock:
            items = list(self._queue)
            self._queue.clear()
            self.preempt_flag.clear()
            return items


@dataclass
class ReflexConfig:
    """Thresholds for Tier-0 in-motion reflexes."""

    enable_steering: bool = True
    enable_slip: bool = True
    enable_stall: bool = True
    enable_visual_servo: bool = True
    # Slip reflex: gripper was carrying (> slip_carry_min_opening) then drops <= slip_drop_opening
    slip_carry_min_opening: float = 0.020
    slip_drop_opening: float = 0.006
    slip_confirm_steps: int = 2
    # Stall reflex: excess TCP lag > stall_lag_m with < stall_move_m motion for stall_steps
    stall_lag_m: float = 0.022
    stall_move_m: float = 0.003
    stall_confirm_steps: int = 3
    # Visual servo cadence during open-gripper approach
    visual_servo_stride: int = 2
    # RoboDojo micro-chunking
    transit_chunk_size: int = 3
    precision_tail_steps: int = 2


class DuplexController:
    """Central Tier-0 reflex & full-duplex preemption controller bound to one episode."""

    def __init__(
        self,
        *,
        steering: SteeringChannel | None = None,
        tracker: VisualTargetTracker | None = None,
        frame_diff: FrameDiffGate | None = None,
        telemetry: SixClockTelemetry | None = None,
        config: ReflexConfig | None = None,
        table_z: float = 0.765,
    ) -> None:
        self.steering = steering or SteeringChannel()
        self.tracker = tracker or VisualTargetTracker()
        self.frame_diff = frame_diff or FrameDiffGate()
        self.telemetry = telemetry or SixClockTelemetry()
        self.config = config or ReflexConfig()
        self.table_z = float(table_z)
        self._step_counter = 0
        self._last_preempt_t: float | None = None
        # Pending external event whose reaction latency we finish measuring on next replanned action
        self._awaiting_replan_event: PreemptionEvent | None = None
        self._awaiting_preempt_t: float | None = None
        # Optional live observation callback hooks for benchmark perturbation injectors
        self._on_step_hooks: list[Any] = []

    def add_step_hook(self, fn: Any) -> None:
        self._on_step_hooks.append(fn)

    def notify_native_step(self, step_num: int, state: dict[str, Any] | None = None) -> None:
        self._step_counter = int(step_num)
        for fn in list(self._on_step_hooks):
            fn(self._step_counter, state)

    def mark_action_started(self) -> None:
        now = time.perf_counter()
        self.telemetry.mark_first_action()
        if self._awaiting_replan_event is not None:
            ev = self._awaiting_replan_event
            pt = self._awaiting_preempt_t
            self._awaiting_replan_event = None
            self._awaiting_preempt_t = None
            self.telemetry.record_reaction(
                ev.kind,
                ev.timestamp,
                preempt_t=pt,
                replan_action_t=now,
                message=ev.message[:120],
            )

    def check_preempt(self) -> None:
        """Raise :class:`TurnPreempted` immediately if steering or hazard fired."""
        if not self.config.enable_steering:
            return
        if self.steering.has_pending():
            ev = self.steering.peek()
            if ev is not None:
                now = time.perf_counter()
                self._last_preempt_t = now
                self._awaiting_replan_event = ev
                self._awaiting_preempt_t = now
                if ev.kind == "user_steer":
                    # Goal changed: discard visual anchors from the cancelled objective!
                    self.tracker.clear()
                self.telemetry.record_reflex(f"preempt:{ev.kind}", message=ev.message[:120])
                raise TurnPreempted(ev)

    def effective_chunk_size(self, remaining_waypoints: int, *, approaching_target: bool) -> int:
        """Choose RoboDojo micro-chunk size: 1 during steering/precision tail, else bounded <= rem."""
        rem = max(1, int(remaining_waypoints))
        if self.steering.has_pending():
            return 1
        if rem <= self.config.precision_tail_steps:
            return 1
        if approaching_target and self.config.enable_visual_servo:
            return min(2, rem, max(1, self.config.transit_chunk_size))
        return max(1, min(self.config.transit_chunk_size, rem - self.config.precision_tail_steps))

    def register_locate(
        self,
        *,
        prompt: str,
        camera: str,
        result: dict[str, Any],
        color_rgb: Any,
        mask: Any = None,
        depth_m: Any = None,
        intrinsic: Any = None,
        extrinsic: Any = None,
        step: int | None = None,
    ) -> None:
        """Record a non-privileged visual anchor after ``robo.locate`` succeeds."""
        if not self.config.enable_visual_servo:
            return
        if not result.get("found") or result.get("center_xyz") is None or color_rgb is None:
            return
        self.tracker.register(
            prompt=prompt,
            camera=camera,
            center_xyz=tuple(result["center_xyz"]),
            top_z=result.get("top_z"),
            centroid_rc=tuple(result["centroid_rc"]) if result.get("centroid_rc") else None,
            box_px=result.get("box_px"),
            color_rgb=color_rgb,
            mask=mask,
            depth_m=depth_m,
            intrinsic=intrinsic,
            extrinsic=extrinsic,
            step=self._step_counter if step is None else int(step),
        )

    def check_visual_servo(
        self,
        anchor: TargetAnchor,
        rgb: Any,
        depth_m: Any,
        intrinsic: Any,
        extrinsic: Any,
        *,
        robot_mask: Any = None,
        robot_mask_fn: Any = None,
    ) -> TrackUpdate:
        """Run one ~1-2 ms visual-servo tracking update and log reflex telemetry."""
        upd = self.tracker.track(
            anchor,
            rgb,
            depth_m,
            intrinsic,
            extrinsic,
            robot_mask=robot_mask,
            robot_mask_fn=robot_mask_fn,
            table_z=self.table_z,
        )
        if upd.status == "smooth_drift":
            self.telemetry.record_reflex(
                "visual_servo_adjust",
                prompt=upd.prompt,
                shift_m=round(upd.shift_m, 4),
                delta_xyz=[round(v, 4) for v in upd.delta_xyz],
                confidence=round(upd.confidence, 3),
            )
        elif upd.status == "large_jump":
            ev = self.steering.push_reflex(
                "target_moved",
                (
                    f"target {upd.prompt!r} moved {upd.shift_m:.3f} m "
                    f"(from {[round(v, 3) for v in (upd.anchor_xyz or (0, 0, 0))]} "
                    f"to {[round(v, 3) for v in (upd.new_xyz or (0, 0, 0))]})"
                ),
                prompt=upd.prompt,
                old_xyz=list(upd.anchor_xyz or ()),
                new_xyz=list(upd.new_xyz or ()),
                shift_m=round(upd.shift_m, 4),
            )
            now = time.perf_counter()
            self._awaiting_replan_event = ev
            self._awaiting_preempt_t = now
            self.telemetry.record_reflex(
                "visual_servo_preempt",
                prompt=upd.prompt,
                shift_m=round(upd.shift_m, 4),
                confidence=round(upd.confidence, 3),
            )
            raise TurnPreempted(ev)
        return upd


class SlipMonitor:
    """Stateful per-move monitor detecting sudden grasp drop during carry transit."""

    def __init__(self, controller: DuplexController, arm: str, start_opening: float, carrying: bool) -> None:
        self.controller = controller
        self.arm = arm
        self.carrying = bool(
            carrying
            and controller.config.enable_slip
            and start_opening >= controller.config.slip_carry_min_opening
        )
        self.start_opening = float(start_opening)
        self._low_streak = 0

    def update(self, opening: float, tcp_xyz: tuple[float, float, float]) -> None:
        if not self.carrying:
            return
        # Strictly below HOLD_MIN_OPENING (0.01) so thin-rim objects (~0.015-0.065) never
        # false-trigger, while true empty-finger collapse triggers in ~4 steps at 20 Hz!
        drop_thresh = max(self.controller.config.slip_drop_opening, 0.0085)
        if opening <= drop_thresh:
            self._low_streak += 1
        else:
            self._low_streak = 0
        if self._low_streak >= self.controller.config.slip_confirm_steps:
            ev = self.controller.steering.push_reflex(
                "grasp_slip",
                (
                    f"{self.arm} gripper dropped held object mid-motion "
                    f"(opening fell from {self.start_opening:.3f} to {opening:.3f} at "
                    f"tcp={[round(v, 3) for v in tcp_xyz]})"
                ),
                arm=self.arm,
                start_opening=round(self.start_opening, 3),
                opening=round(opening, 3),
                tcp_xyz=[round(v, 4) for v in tcp_xyz],
            )
            now = time.perf_counter()
            self.controller._awaiting_replan_event = ev
            self.controller._awaiting_preempt_t = now
            self.controller.telemetry.record_reflex(
                "grasp_slip",
                arm=self.arm,
                start_opening=round(self.start_opening, 3),
                opening=round(opening, 3),
            )
            raise TurnPreempted(ev)


class StallMonitor:
    """Per-move early stall detector for RoboDojo joint-position motions."""

    def __init__(self, controller: DuplexController, arm: str) -> None:
        self.controller = controller
        self.arm = arm
        self.enabled = bool(controller.config.enable_stall)
        self._prev_tcp: tuple[float, float, float] | None = None
        self._stall_streak = 0

    def check(
        self,
        actual_tcp: tuple[float, float, float],
        cmd_tcp: tuple[float, float, float],
    ) -> bool:
        """Returns True when the arm is clearly jammed and should freeze immediately."""
        if not self.enabled:
            return False
        lag = math.dist(actual_tcp, cmd_tcp)
        moved = math.dist(actual_tcp, self._prev_tcp) if self._prev_tcp is not None else 1.0
        self._prev_tcp = actual_tcp
        if lag > self.controller.config.stall_lag_m and moved < self.controller.config.stall_move_m:
            self._stall_streak += 1
        else:
            self._stall_streak = 0
        if self._stall_streak >= self.controller.config.stall_confirm_steps:
            self.controller.telemetry.record_reflex(
                "early_stall_freeze",
                arm=self.arm,
                lag_m=round(lag, 4),
            )
            return True
        return False
