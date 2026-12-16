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

from .frame_diff import (
    FrameDiffGate,
    SceneChangeEvent,
    SceneChangeMonitor,
    TargetAnchor,
    TrackUpdate,
    VisualTargetTracker,
)
from .safety import HumanHandSafetyMonitor, ReleaseGate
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
        self._pending_transcripts = 0
        self._transcript_ready = threading.Event()
        self._transcript_ready.set()

    def begin_pending_transcript(self) -> None:
        """Mark that an asynchronous Phase-2 ASR transcript is in-flight for a Phase-1 preempt."""
        with self._lock:
            self._pending_transcripts += 1
            self._transcript_ready.clear()

    def resolve_pending_transcript(
        self,
        text: str | None = None,
        *,
        replace_event: PreemptionEvent | None = None,
        is_fallback: bool = False,
    ) -> None:
        """Attach a finished Phase-2 ASR transcript to the queued event and release the barrier."""
        with self._lock:
            if text:
                updated = False
                if replace_event is not None:
                    new_q: collections.deque[PreemptionEvent] = collections.deque()
                    for ev in self._queue:
                        if not updated and ev is replace_event:
                            new_data = dict(ev.data)
                            new_data["transcript_resolved"] = True
                            new_ev = PreemptionEvent(
                                kind=ev.kind,
                                message=str(text),
                                timestamp=ev.timestamp,
                                data=new_data,
                            )
                            new_q.append(new_ev)
                            updated = True
                        else:
                            new_q.append(ev)
                    self._queue = new_q
                    for i in range(len(self.history) - 1, -1, -1):
                        if self.history[i] is replace_event:
                            new_data = dict(replace_event.data)
                            new_data["transcript_resolved"] = True
                            self.history[i] = PreemptionEvent(
                                kind=replace_event.kind,
                                message=str(text),
                                timestamp=replace_event.timestamp,
                                data=new_data,
                            )
                            break
                # Only enqueue a late follow-up redirect if ASR produced a real (non-fallback)
                # transcript after the barrier already timed out — never double-preempt on error!
                if not updated and not is_fallback:
                    ev = PreemptionEvent(
                        kind="user_steer",
                        message=str(text),
                        data={"transcript_resolved": True},
                    )
                    self._queue.append(ev)
                    self.history.append(ev)
                    self.preempt_flag.set()
            if self._pending_transcripts > 0:
                self._pending_transcripts -= 1
            if self._pending_transcripts == 0:
                self._transcript_ready.set()

    def wait_pending_transcript(self, timeout_s: float = 2.0) -> bool:
        """Wait for any in-flight Phase-2 ASR transcript to attach before Turn k+1 drains steering."""
        if self._transcript_ready.is_set():
            return True
        return self._transcript_ready.wait(timeout=max(0.0, float(timeout_s)))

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
    enable_scene_change: bool = True
    # Slip reflex: gripper was carrying (> slip_carry_min_opening) then drops <= slip_drop_opening
    slip_carry_min_opening: float = 0.022
    slip_drop_opening: float = 0.0055
    slip_min_drop_delta: float = 0.014
    slip_confirm_steps: int = 3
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
        self.scene_monitor = SceneChangeMonitor()
        self.hand_safety: HumanHandSafetyMonitor | None = None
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
        projected_box: bool = False,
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
            projected_box=projected_box,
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
        reacquire_fn: Any = None,
        reacquire_min_score: float = 0.40,
        allow_single_frame_vanish: bool = False,
        preempt_on_unresolved: bool = True,
        max_reacquire_shift_m: float = 0.45,
    ) -> TrackUpdate:
        """Run one ~1-3 ms visual-servo update, with optional ~100 ms warm SAM3 zero-LLM re-acquisition."""
        upd = self.tracker.track(
            anchor,
            rgb,
            depth_m,
            intrinsic,
            extrinsic,
            robot_mask=robot_mask,
            robot_mask_fn=robot_mask_fn,
            table_z=self.table_z,
            allow_single_frame_vanish=allow_single_frame_vanish,
        )
        # #1 Tier-0 Warm SAM3 ~100 ms Zero-LLM Re-Acquisition before preempting back to 27B VLM!
        if upd.status in ("large_jump", "vanished") and callable(reacquire_fn):
            try:
                reacq = reacquire_fn(anchor.prompt)
            except Exception:
                reacq = None
            if (
                isinstance(reacq, dict)
                and reacq.get("found")
                and reacq.get("center_xyz") is not None
                and float(reacq.get("score") or 1.0) >= float(reacquire_min_score)
            ):
                nxyz = tuple(float(v) for v in reacq["center_xyz"][:3])
                dx = nxyz[0] - anchor.center_xyz[0]
                dy = nxyz[1] - anchor.center_xyz[1]
                dz = nxyz[2] - anchor.center_xyz[2]
                shift_m = math.hypot(dx, dy)
                if shift_m < self.tracker.smooth_min_m and abs(dz) < 0.018:
                    # SAM3 confirmed the object is still right where it started -> zero false preempt!
                    anchor.jump_confirm_count = 0
                    self.telemetry.record_reflex(
                        "visual_servo_sam3_verified_static",
                        prompt=anchor.prompt,
                        shift_m=round(shift_m, 4),
                    )
                    return TrackUpdate(
                        status="static",
                        prompt=anchor.prompt,
                        anchor_xyz=anchor.center_xyz,
                        new_xyz=nxyz,
                        delta_xyz=(0.0, 0.0, 0.0),
                        shift_m=shift_m,
                        confidence=float(reacq.get("score") or 0.9),
                        reacquired_via_sam3=True,
                    )
                if shift_m <= float(max_reacquire_shift_m):
                    # SAM3 cleanly re-acquired relocated target in ~100 ms -> steer in-flight, 0 LLM wait!
                    anchor.last_xyz = nxyz
                    anchor.jump_confirm_count = 0
                    dz_eff = dz if 0.018 <= abs(dz) <= 0.12 else 0.0
                    self.telemetry.record_reflex(
                        "visual_servo_sam3_reacquire",
                        prompt=anchor.prompt,
                        shift_m=round(shift_m, 4),
                        new_xyz=[round(v, 4) for v in nxyz],
                    )
                    return TrackUpdate(
                        status="smooth_drift",
                        prompt=anchor.prompt,
                        anchor_xyz=anchor.center_xyz,
                        new_xyz=(nxyz[0], nxyz[1], anchor.center_xyz[2] + dz_eff),
                        delta_xyz=(dx, dy, dz_eff),
                        shift_m=shift_m,
                        confidence=float(reacq.get("score") or 0.9),
                        reacquired_via_sam3=True,
                    )

        if upd.status == "smooth_drift":
            self.telemetry.record_reflex(
                "visual_servo_adjust",
                prompt=upd.prompt,
                shift_m=round(upd.shift_m, 4),
                delta_xyz=[round(v, 4) for v in upd.delta_xyz],
                delta_yaw_deg=upd.delta_yaw_deg,
                confidence=round(upd.confidence, 3),
            )
        elif upd.status in ("large_jump", "vanished"):
            if not preempt_on_unresolved:
                return TrackUpdate("occluded", prompt=anchor.prompt, confidence=upd.confidence)
            msg = (
                f"target {upd.prompt!r} moved {upd.shift_m:.3f} m "
                f"(from {[round(v, 3) for v in (upd.anchor_xyz or (0, 0, 0))]} "
                f"to {[round(v, 3) for v in (upd.new_xyz or (0, 0, 0))]})"
                if upd.status == "large_jump"
                else f"target {upd.prompt!r} disappeared/shifted from its unoccluded location; re-locate on fresh image"
            )
            ev = self.steering.push_reflex(
                "target_moved",
                msg,
                prompt=upd.prompt,
                old_xyz=list(upd.anchor_xyz or ()),
                new_xyz=list(upd.new_xyz or ()),
                shift_m=round(upd.shift_m, 4),
                reason=upd.status,
            )
            now = time.perf_counter()
            self._awaiting_replan_event = ev
            self._awaiting_preempt_t = now
            self.tracker.clear()
            self.telemetry.record_reflex(
                "visual_servo_preempt",
                prompt=upd.prompt,
                shift_m=round(upd.shift_m, 4),
                confidence=round(upd.confidence, 3),
                reason=upd.status,
            )
            raise TurnPreempted(ev)
        return upd

    def check_scene_change(
        self,
        rgb: Any,
        step: int,
        *,
        robot_mask: Any = None,
        robot_mask_fn: Any = None,
        depth_m: Any = None,
        intrinsic: Any = None,
        extrinsic: Any = None,
        reacquire_fn: Any = None,
        preempt_on_global_shift: bool = False,
        clear_anchors: bool = False,
        is_carrying: bool = False,
    ) -> SceneChangeEvent:
        """Check for sudden non-robot physical world perturbation mid-motion and preempt cleanly.

        Global appearance shifts (lighting, theme, noise, camera tilt) do NOT move 3D objects in
        world coordinates; by default they invalidate stale perception caches without wasting
        extra replan turns, whereas localized ``world_object_change`` (obstacles/relocations)
        audits existing visual anchors (preserving them with updated ``last_xyz`` so downstream
        moves using stale variables auto-inherit shifts!) and preempts with exact 3D context.
        """
        if not self.config.enable_scene_change or rgb is None:
            return SceneChangeEvent(False)
        ev_sc = self.scene_monitor.check(
            rgb,
            step,
            robot_mask=robot_mask,
            robot_mask_fn=robot_mask_fn,
            depth_m=depth_m,
            intrinsic=intrinsic,
            extrinsic=extrinsic,
            is_carrying=is_carrying,
        )
        if not ev_sc.triggered:
            return ev_sc
        if ev_sc.kind == "global_visual_shift" and not preempt_on_global_shift:
            self.telemetry.record_reflex(
                "scene_change:global_visual_shift_passive",
                non_robot_diff_pct=ev_sc.non_robot_diff_pct,
                non_robot_mean_diff=ev_sc.non_robot_mean_diff,
            )
            return ev_sc

        moved_notes: list[str] = []
        moved_data: list[dict[str, Any]] = []
        if clear_anchors:
            self.tracker.clear()
        elif ev_sc.kind == "world_object_change" and self.tracker._anchors:
            # Non-privileged visual audit across up to 4 most-recent anchors: identify WHICH
            # located object moved (e.g. a relocated receptacle!) and update its last_xyz while
            # preserving center_xyz so stale Python variables auto-inherit the relocation delta!
            rm_cached = robot_mask
            if rm_cached is None and callable(robot_mask_fn):
                try:
                    rm_cached = robot_mask_fn()
                except Exception:
                    rm_cached = None
            sam3_calls_left = 2
            for anchor in list(reversed(self.tracker._anchors[-4:])):
                try:
                    upd = self.tracker.track(
                        anchor,
                        rgb,
                        depth_m,
                        intrinsic,
                        extrinsic,
                        robot_mask=rm_cached,
                        table_z=self.table_z,
                        allow_single_frame_vanish=True,
                    )
                except Exception:
                    continue
                if upd.status == "smooth_drift" and upd.shift_m >= 0.03 and upd.new_xyz is not None:
                    moved_notes.append(
                        f"{anchor.prompt!r} moved from {[round(v, 3) for v in anchor.center_xyz]} "
                        f"to {[round(v, 3) for v in upd.new_xyz]} (shift {upd.shift_m:.3f} m)"
                    )
                    moved_data.append(
                        {
                            "prompt": anchor.prompt,
                            "old_xyz": [round(v, 4) for v in anchor.center_xyz],
                            "new_xyz": [round(v, 4) for v in upd.new_xyz],
                            "shift_m": round(upd.shift_m, 4),
                        }
                    )
                elif upd.status in ("large_jump", "vanished") and callable(reacquire_fn) and sam3_calls_left > 0:
                    sam3_calls_left -= 1
                    try:
                        reacq = reacquire_fn(anchor.prompt)
                    except Exception:
                        reacq = None
                    if (
                        isinstance(reacq, dict)
                        and reacq.get("found")
                        and reacq.get("center_xyz") is not None
                        and float(reacq.get("score") or 1.0) >= 0.35
                    ):
                        nxyz = tuple(float(v) for v in reacq["center_xyz"][:3])
                        sh = math.hypot(nxyz[0] - anchor.center_xyz[0], nxyz[1] - anchor.center_xyz[1])
                        if 0.03 <= sh <= 0.48:
                            anchor.last_xyz = nxyz
                            anchor.jump_confirm_count = 0
                            moved_notes.append(
                                f"{anchor.prompt!r} relocated from {[round(v, 3) for v in anchor.center_xyz]} "
                                f"to {[round(v, 3) for v in nxyz]} (shift {sh:.3f} m)"
                            )
                            moved_data.append(
                                {
                                    "prompt": anchor.prompt,
                                    "old_xyz": [round(v, 4) for v in anchor.center_xyz],
                                    "new_xyz": [round(v, 4) for v in nxyz],
                                    "shift_m": round(sh, 4),
                                }
                            )

        if moved_notes:
            detail = "; ".join(moved_notes[:2])
            msg = (
                f"sudden {ev_sc.kind.replace('_', ' ')} detected mid-motion at step {step}: "
                f"visual check shows {detail}; stopped early — inspect the fresh head image "
                "and re-locate affected objects before continuing"
            )
        elif ev_sc.obstacle_xyz is not None:
            ox, oy, oz = ev_sc.obstacle_xyz
            top_str = f", top_z~{ev_sc.obstacle_top_z:.3f} m" if ev_sc.obstacle_top_z is not None else ""
            msg = (
                f"sudden {ev_sc.kind.replace('_', ' ')} detected mid-motion at step {step}: "
                f"new object/obstacle appeared near world xyz=[{ox:.3f}, {oy:.3f}, {oz:.3f}]{top_str} "
                f"(non-robot frame diff {ev_sc.non_robot_diff_pct * 100:.1f}%); stopped early — "
                "inspect the fresh head image and plan a high-clearance path or re-locate affected objects"
            )
        else:
            msg = (
                f"sudden {ev_sc.kind.replace('_', ' ')} detected mid-motion at step {step} "
                f"(non-robot frame diff {ev_sc.non_robot_diff_pct * 100:.1f}%, mean {ev_sc.non_robot_mean_diff:.1f}); "
                "stopped early — inspect the fresh head image and re-locate affected objects before continuing"
            )

        ev = self.steering.push_reflex(
            "scene_changed",
            msg,
            change_kind=ev_sc.kind,
            non_robot_diff_pct=ev_sc.non_robot_diff_pct,
            non_robot_mean_diff=ev_sc.non_robot_mean_diff,
            dirty_bbox=list(ev_sc.dirty_bbox) if ev_sc.dirty_bbox else None,
            moved_anchors=moved_data or None,
            obstacle_xyz=list(ev_sc.obstacle_xyz) if ev_sc.obstacle_xyz else None,
            obstacle_top_z=ev_sc.obstacle_top_z,
        )
        now = time.perf_counter()
        self._awaiting_replan_event = ev
        self._awaiting_preempt_t = now
        self.telemetry.record_reflex(
            f"scene_change:{ev_sc.kind}",
            non_robot_diff_pct=ev_sc.non_robot_diff_pct,
            non_robot_mean_diff=ev_sc.non_robot_mean_diff,
            moved_anchors=[m["prompt"] for m in moved_data] if moved_data else None,
            obstacle_xyz=list(ev_sc.obstacle_xyz) if ev_sc.obstacle_xyz else None,
        )
        raise TurnPreempted(ev)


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
        # Strictly below empty-finger close threshold (<= 0.0045) AND a genuine drop >= 0.014
        # so thin rims/handles never false-trigger while real mid-carry drops fire in ~3 steps!
        drop_thresh = float(self.controller.config.slip_drop_opening)
        min_delta = float(getattr(self.controller.config, "slip_min_drop_delta", 0.014))
        if opening <= drop_thresh and (self.start_opening - opening) >= min_delta:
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
