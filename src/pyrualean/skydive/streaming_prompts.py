# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Streaming prompt overrides, assistant prefill helpers, and motion classifiers.

Provides opt-in training-free acceleration directives for full-duplex PyRUA-Coder:

1. :data:`ONE_CELL_STREAMING_HEADER`: zero-comment, Move-First 1-Cell streaming rules
   plus a flat top-level reactive proprioceptive grasp guard so nominal runs execute at
   full speed while failed grasps fall back cleanly to visual recovery.
2. :data:`BILINGUAL_INTERACTIVE_HEADER`: concise rules for live bilingual (English &
   Chinese) mid-flight goal redirection, continuous multi-task chaining, and direct
   human-hand handover while keeping ``robo.locate(...)`` queries in concise English.
3. :func:`build_turn_prefill`: constructs an assistant prefix for ``continue_final_message``
   on Turn 1 (or immediately after mid-flight preemption) to skip leading comments/prose.
4. Motion / gripper boundary classifiers used by statement coalescing and cross-turn
   in-flight pipelined lookahead.
"""

from __future__ import annotations

import ast
import re

ONE_CELL_STREAMING_HEADER = (
    "\n\n[RUNTIME DIRECTIVE — ZERO-PAUSE 1-CELL STREAMING MODE]\n"
    "Your Python statements execute LIVE as each line finishes streaming while the robot moves.\n"
    "Follow these latency-critical rules while preserving full grasp and placement precision:\n"
    "1. ZERO `#` comments and ZERO boilerplate `print(robo.task)` / `print(robo.state())` lines. "
    "Use short variable names (`a`, `b`, `x`, `y`).\n"
    "2. NO TURN-0 LOCATE BARRIER: On Turn 1, immediately locate the target and goal using clear "
    "visual descriptors from `cam_head` and chain the full first sub-goal "
    "(locate -> approach -> grasp -> lift -> grasp-check -> carry -> place -> retreat -> `robo.show('cam_head')`) "
    "in the SAME cell — do not stop after `robo.locate`.\n"
    "3. MOVE-FIRST ORDERING: Immediately after locating the target (`a = robo.locate(...)`), emit "
    "the first approach `robo.move_to(...)` above the target BEFORE computing downstream "
    "destination coordinates so the arm starts moving while the rest of the cell streams.\n"
    "4. PROPRIOCEPTIVE GRASP GUARD & COMPACT CLEARANCE: Use your standard accurate grasp pose "
    "for each object's geometry (hollow rim vs solid center/handle) and keep lift/retreat "
    "clearance compact (~8-10 cm above objects) so multi-stage tasks never waste action budget. "
    "Right after lifting, emit ONE flat check: "
    "`if robo.state().right.gripper <= 0.008: robo.show('cam_head'); robo.show('cam_right_wrist'); "
    "raise RuntimeError('RETRY_GRASP')` — if triggered, re-locate from the fresh view and re-grasp cleanly.\n"
    "5. MULTI-STAGE TASKS & VISUAL VERIFICATION BEFORE FINISH: For drawers, cabinets, microwaves, "
    "or 2+ objects, chain each phase cleanly in one cell ending with `robo.show('cam_head')`. "
    "Never call `finish(status='success')` blindly in the same cell as a motion: inspect the fresh "
    "`cam_head` image on the next turn to confirm every sub-goal is visibly achieved (object fully "
    "inside compartment/receptacle, doors/drawers completely closed, gripper released), or issue a "
    "compact corrective cell.\n"
)

DUAL_ARM_STREAMING_HEADER = (
    "\n\n[RUNTIME DIRECTIVE — ZERO-PAUSE DUAL-ARM 1-CELL STREAMING MODE]\n"
    "Your Python statements execute LIVE as each line finishes streaming while the robot moves.\n"
    "Follow these latency-critical rules while preserving full dual-arm precision:\n"
    "1. ZERO `#` comments and ZERO boilerplate `print(robo.task)` / `print(robo.state())` lines. "
    "Use concise variable names (`a`, `b`, `arm`).\n"
    "2. NO TURN-0 LOCATE BARRIER: On Turn 1, LINE 1 MUST be `a = robo.locate(...)` using clear "
    "visual descriptors from `cam_head`, and IMMEDIATELY chain the full first sub-goal "
    "(locate -> approach -> grasp -> lift -> grasp-check -> carry -> place -> retreat -> `robo.show('cam_head')`) "
    "in the SAME cell — do not stop after `robo.locate`.\n"
    "3. MOVE-FIRST ORDERING: Emit the first `robo.move_to(...)` above the grasp target immediately "
    "after locating it so the arm starts moving while downstream coordinates stream.\n"
    "4. DUAL-ARM SELECTION & PROPRIOCEPTIVE GRASP GUARD: Choose `'left'` or `'right'` arm per the "
    "workspace layout (`y > 0` left, `y <= 0` right). Right after lifting a grasped object, check "
    "the active arm's gripper opening (`getattr(robo.state(), arm).gripper <= 0.008`): if empty, "
    "call `robo.show('cam_head')` and `raise RuntimeError('RETRY_GRASP')` so you immediately re-grasp "
    "instead of carrying empty air.\n"
    "5. VISUAL VERIFICATION BEFORE FINISH: End every action cell with `robo.show('cam_head')`. "
    "On the next turn, verify the goal is completely satisfied in the fresh image before calling "
    "`finish(status='success')`; if any object is misaligned or incomplete, emit a compact corrective cell.\n"
)

BILINGUAL_INTERACTIVE_HEADER = (
    "\n[BILINGUAL FULL-DUPLEX STEERING & CONTINUOUS INTERACTION RULES]\n"
    "1. Live mid-flight interrupts, redirects, or follow-up tasks may arrive in English or Chinese "
    "(via voice or text). Understand the instruction directly and abandon the superseded goal "
    "immediately; keep `robo.locate('...')` / `robo.segment('...')` queries in concise English "
    "for the vision detector (e.g. `'tomato sauce'`, `'white plate'`, `'human hand'`).\n"
    "2. In continuous multi-task sessions, after `finish(...)` completes one task, a follow-up "
    "instruction may arrive on the same warm workspace — execute it immediately without resetting.\n"
    "3. When asked to hand or place a currently held object onto the user's outstretched hand: "
    "do NOT drop or re-grasp the held object; immediately locate the hand "
    "(`h = robo.locate('human hand')`), move smoothly over the palm, lower gently above "
    "`h.top_z + 0.02`, open the gripper, retreat straight up, and call `finish(status='success')`.\n"
)

TURN0_LOCATE_PREFILL = "<tool_call>\n<function=python>\n<parameter=code>\na = robo.locate("
PYTHON_CELL_PREFILL = "<tool_call>\n<function=python>\n<parameter=code>\n"

_DISPATCH_TRIGGER_RE = re.compile(
    r"\b(?:move_to|move_pose|set_gripper|grip|home|locate|segment|"
    r"back_project|display|show|wait|sleep)\s*\("
)
_MOTION_CALL_RE = re.compile(r"\b(?:move_to|move_pose|set_gripper|grip|home)\s*\(")
_GRIPPER_ARM_RE = re.compile(
    r"(?:set_gripper|grip)\s*\(\s*(?:arm\s*=\s*)?['\"](left|right)['\"]"
)


def _eval_gripper_arg(node: ast.AST) -> str | None:
    """Classify a gripper command AST expression into ``'close'``, ``'open'``, ``'keep'``, or None."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
            val = -float(node.operand.value) if isinstance(node.op, ast.USub) else float(node.operand.value)
            if val > 0:
                return "close"
            if val < 0:
                return "open"
            return "keep"
        return None
    if isinstance(node, ast.Constant):
        v = node.value
        if isinstance(v, bool):
            return "close" if v else "open"
        if isinstance(v, (int, float)):
            if float(v) > 0:
                return "close"
            if float(v) < 0:
                return "open"
            return "keep"
        if isinstance(v, str):
            low = v.strip().lower()
            if low in ("close", "closed"):
                return "close"
            if low in ("open", "opened"):
                return "open"
            if low in ("keep", "hold", "none"):
                return "keep"
        return None
    if isinstance(node, ast.Attribute):
        attr = node.attr.upper()
        if attr in ("CLOSE", "CLOSED"):
            return "close"
        if attr in ("OPEN", "OPENED"):
            return "open"
        if attr == "KEEP":
            return "keep"
    if isinstance(node, ast.Name):
        nm = node.id.upper()
        if nm in ("CLOSE", "CLOSED"):
            return "close"
        if nm in ("OPEN", "OPENED"):
            return "open"
        if nm == "KEEP":
            return "keep"
    return None


_XML_CODE_PARAM_RE = re.compile(
    r"<parameter=code>\s*(.*?)\s*</parameter>",
    re.DOTALL,
)


def _iter_live_gripper_calls(code: str) -> list[tuple[str | None, str | None]]:
    """Parse ``code`` (raw Python or Qwen XML tool call) via AST and return ``[(intent, arm), ...]``.

    Skips statically dead ``if False:`` branches and accurately distinguishes ``-1`` (OPEN),
    ``0`` (KEEP), and ``+1`` (CLOSE), as well as ``opening=1.0`` vs ``gripper=robo.OPEN``.
    """
    blocks = _XML_CODE_PARAM_RE.findall(code) if "<parameter=code>" in code else [code]
    out: list[tuple[str | None, str | None]] = []

    def _walk(node: ast.AST) -> None:
        if isinstance(node, ast.If):
            if isinstance(node.test, ast.Constant) and node.test.value is False:
                for stmt in node.orelse:
                    _walk(stmt)
                return
            if isinstance(node.test, ast.Constant) and node.test.value is True:
                for stmt in node.body:
                    _walk(stmt)
                return
        if isinstance(node, ast.Call):
            fn_name = ""
            if isinstance(node.func, ast.Attribute):
                fn_name = node.func.attr
            elif isinstance(node.func, ast.Name):
                fn_name = node.func.id
            if fn_name in ("set_gripper", "grip"):
                arm_val: str | None = None
                cmd_node: ast.AST | None = None
                if len(node.args) >= 1 and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    if node.args[0].value in ("left", "right"):
                        arm_val = node.args[0].value
                if len(node.args) >= 2:
                    cmd_node = node.args[1]
                elif len(node.args) == 1 and arm_val is None:
                    cmd_node = node.args[0]
                for kw in node.keywords:
                    if kw.arg == "arm" and isinstance(kw.value, ast.Constant) and kw.value.value in ("left", "right"):
                        arm_val = str(kw.value.value)
                    elif kw.arg in ("gripper", "command", "state", "action"):
                        cmd_node = kw.value
                intent = _eval_gripper_arg(cmd_node) if cmd_node is not None else None
                out.append((intent, arm_val))
        for child in ast.iter_child_nodes(node):
            _walk(child)

    for block in blocks:
        try:
            tree = ast.parse(block)
        except SyntaxError:
            continue
        _walk(tree)
    return out


def build_turn_prefill(
    turn_idx: int,
    *,
    just_preempted: bool = False,
    enable_assistant_prefill: bool = False,
    prefill_turn0_locate: bool = True,
) -> str:
    """Return the assistant prefix string for ``continue_final_message`` (or ``""``).

    - On Turn 1 (``turn_idx == 1``), prefills ``a = robo.locate(`` when
      ``prefill_turn0_locate=True`` so Line-1 perception starts in ~6 tokens with zero
      leading comments or prose.
    - Immediately after a mid-flight preemption (``just_preempted=True``), prefills the
      opening ``<tool_call><function=python><parameter=code>`` header to jump straight into
      recovery code.
    - On normal follow-up turns (``turn_idx > 1`` and not preempted), returns ``""`` so the
      model remains free to emit ``finish(status='success')``.
    """
    if not enable_assistant_prefill:
        return ""
    if turn_idx == 1:
        return TURN0_LOCATE_PREFILL if prefill_turn0_locate else PYTHON_CELL_PREFILL
    if just_preempted:
        return PYTHON_CELL_PREFILL
    return ""


def is_dispatch_trigger(stmt_code: str) -> bool:
    """Return True when ``stmt_code`` invokes a robot motion, perception, or observation API."""
    return bool(_DISPATCH_TRIGGER_RE.search(stmt_code))


def has_motion_call(code: str) -> bool:
    """Return True when ``code`` contains a physical arm or gripper motion call."""
    return bool(_MOTION_CALL_RE.search(code))


def has_grasp_open(code: str) -> bool:
    """Return True when ``code`` contains a gripper-open / release call (AST-verified)."""
    calls = _iter_live_gripper_calls(code)
    return any(intent == "open" for intent, _arm in calls)


def has_grasp_close(code: str) -> bool:
    """Return True when ``code`` contains a gripper-close / grasp call (AST-verified)."""
    calls = _iter_live_gripper_calls(code)
    return any(intent == "close" for intent, _arm in calls)


def extract_gripper_arm(code: str) -> str | None:
    """Extract the target arm (``'left'`` / ``'right'``) from the last gripper call in ``code``."""
    calls = _iter_live_gripper_calls(code)
    for _intent, arm in reversed(calls):
        if arm is not None:
            return arm
    matches = _GRIPPER_ARM_RE.findall(code)
    return matches[-1] if matches else None
