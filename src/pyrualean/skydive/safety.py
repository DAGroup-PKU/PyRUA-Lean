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
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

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
    """Two-tier safety & stagnation monitor for Skydive-Duplex."""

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
