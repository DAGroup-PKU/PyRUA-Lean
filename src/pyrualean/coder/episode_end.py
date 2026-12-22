# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""How an episode of a judged simulator ends, and what counts as solved: two protocols.

``evaluator``: the benchmarks' own protocol, the one their leaderboards count (RoboDojo's,
RoboTwin's and LIBERO's evaluation loops).  The evaluator checks the task after every native
action and ends the episode the moment it holds: the episode is solved.  The model's
``finish`` only ends an episode that is not.

``finish`` (the coder harness's, the protocol PyRUA-Coder is trained and evaluated with): the model
ends its episode the way a computer-use agent ends its task, with ``finish``, and is judged on the
final state.  The evaluator still checks the task after every native action, but ends nothing
and tells nothing; it notes the first step at which the task held.  The episode ends when the
model calls ``finish`` (any status) or a budget runs out (native actions, ``python`` calls, the
wall clock).  It is solved when the model called ``finish(status="success")`` and the evaluator's
verdict holds at that moment.  An episode whose budget runs out before ``finish`` gives the model
one more reply to call it, judged on the scene the budget left; without that ``finish`` it is not
solved, nor after ``finish("failure")`` or ``finish("stuck")``.  A benchmark's partial score
(RoboDojo's) likewise counts only with ``finish("success")``: ``score`` in :func:`outcome`, the
benchmark's own score of the scene as it was left kept beside it (``score_at_end``).

Between ``finish`` and the end of the episode no native action is taken, so the verdict at
``finish`` is the evaluator's verdict at the end of the episode (``solved_at_end``).  Each host
records when its evaluator's check first held (``first_solved_step``), so a ``finish`` episode
also says what the evaluator protocol would have scored on the same trajectory:
``solved_within_budget``, the task held after some native action within the budget (where the
evaluator protocol would have ended the episode, solved).  This is the simulator success the
paper reports.  :func:`outcome` puts it together; ``result.json`` keeps it under ``ending`` and
the protocol under ``host.episode_end``.
"""

from __future__ import annotations

from typing import Any

#: The protocols, the benchmarks' own first.
EPISODE_ENDS: tuple[str, ...] = ("evaluator", "finish")
#: Under ``finish``, the line a ``python`` result carries once no native action is taken any more
#: (the native-action budget is spent, or the evaluator ended the episode, which the state reports
#: the same way: ``truncated``), until ``finish`` is called: the episode is over and the model has
#: the one reply left to call ``finish``.  Worded as the call budget's refusal ("call budget
#: exhausted: the episode is over, call finish").  It says the episode is over, not whether the
#: task is done.  Kept in the result under :data:`EPISODE_OVER_KEY`, after ``elapsed_s`` (before
#: ``images``); the ``evaluator`` protocol's results never carry it.
EPISODE_OVER_KEY = "episode_over"
EPISODE_OVER_NOTICE = "native-action budget exhausted: the episode is over, call finish"
#: What can end an episode (``ended_by``): the model's ``finish``; the evaluator (the task solved
#: under the evaluator protocol, the native-action budget spent, or a failure the evaluator calls
#: final, as RoboDojo's for an object a task forbids to lift); the ``python``-call budget; the
#: wall clock; the model stopping without ``finish`` (no tool call left after the nudges, the reply
#: cap, a provider failure).
ENDED_BY: tuple[str, ...] = ("finish", "evaluator", "call_budget", "timeout", "stopped")


def check_episode_end(value: str) -> str:
    if value not in EPISODE_ENDS:
        raise ValueError(f"episode_end must be one of {EPISODE_ENDS}, got {value!r}")
    return value


def default_episode_end(harness: str = "coder") -> str:
    """The protocol of the coder harness: ``finish``."""

    return "finish"


def resolve_episode_end(value: str | None, harness: str = "coder") -> str:
    """``value`` checked, or the harness's protocol (``finish``) when None."""

    return default_episode_end(harness) if value is None else check_episode_end(value)


def ended_by(
    *, evaluator_ended: bool, call_budget: bool, finish: dict[str, Any] | None, status: str | None
) -> str:
    """What ended the episode, by what happened first: the evaluator, the call budget,
    ``finish``.
    """

    if evaluator_ended:
        return "evaluator"
    if call_budget:
        return "call_budget"
    if finish is not None:
        return "finish"
    if status == "timeout":
        return "timeout"
    return "stopped"


def outcome(
    protocol: str,
    *,
    finish: dict[str, Any] | None,
    solved_at_end: bool,
    first_solved_step: int | None = None,
    ended: str = "stopped",
    score: float | None = None,
    latched: bool = False,
) -> dict[str, Any]:
    """The record of how an episode ended and whether it is solved under ``protocol``.

    ``solved_at_end`` is the evaluator's verdict once the episode is over (after the host's
    ``conclude``); ``first_solved_step`` the native actions taken when its check first held
    (None: never, or not known).  ``success`` is the protocol's verdict, the episode's
    ``environment_success``: under ``finish``, ``finish(status="success")`` with the verdict
    holding at that moment; under ``evaluator``, the verdict.

    ``score`` is the benchmark's own score of the episode as it ended, where it keeps one (RoboDojo:
    0-1, 1.0 when solved, partial credit for the task's checks otherwise; None: none, and the record
    has no score).  It is kept as ``score_at_end``, and ``score`` is the protocol's: under
    ``finish``
    the partial score too counts only with ``finish(status="success")``, 0.0 otherwise; under
    ``evaluator`` it is the benchmark's.

    ``latched`` (under ``finish``; RoboTwin's event tasks,
    :data:`pyrualean.coder.robotwin_judging.LATCHED`): the verdict at ``finish`` is that the check
    held at
    some native action before it (``first_solved_step``), RoboTwin's own verdict on the same
    trajectory; the check as it stands at ``finish`` is kept beside it
    (``official_solved_at_finish``) and the record says ``judged: "latched"``.  Records of the other
    episodes have neither key.
    """

    check_episode_end(protocol)
    status = (finish or {}).get("status") or None
    at_finish = None if finish is None else bool(solved_at_end)
    within = first_solved_step is not None or (protocol == "evaluator" and bool(solved_at_end))
    official = at_finish
    latch = bool(latched) and protocol == "finish"
    if latch and finish is not None:
        at_finish = first_solved_step is not None or bool(official)
    if protocol == "finish":
        success = status == "success" and bool(at_finish)
    else:
        success = bool(solved_at_end)
    record = {
        "protocol": protocol,
        "ended_by": ended,
        "finish_status": status,
        "solved_at_finish": at_finish,
        "solved_at_end": bool(solved_at_end),
        "first_solved_step": first_solved_step,
        "solved_within_budget": bool(within),
        "success": bool(success),
    }
    if latch:
        record["judged"] = "latched"
        record["official_solved_at_finish"] = official
    if score is not None:
        record["score_at_end"] = float(score)
        record["score"] = float(score) if protocol == "evaluator" or status == "success" else 0.0
    return record


def episode_record(backend: Any) -> dict[str, Any]:
    """What a backend's host noted of its evaluator's checks (``first_solved_step``), or ``{}``."""

    record = getattr(backend, "episode_record", None)
    if not callable(record):
        return {}
    try:
        return dict(record() or {})
    except Exception:  # noqa: BLE001 - a record that cannot be read is not a verdict
        return {}


__all__ = [
    "ENDED_BY",
    "EPISODE_ENDS",
    "EPISODE_OVER_KEY",
    "EPISODE_OVER_NOTICE",
    "check_episode_end",
    "default_episode_end",
    "ended_by",
    "episode_record",
    "outcome",
    "resolve_episode_end",
]
