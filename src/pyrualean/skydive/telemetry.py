# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Six-clock telemetry and structured performance counters for PyRUA-Duplex."""

from __future__ import annotations

import math
import statistics
import threading
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TurnClock:
    """Timing breakdown for a single full-duplex LLM + execution turn."""

    turn: int
    started_t: float
    ttft_s: float | None = None
    first_stmt_ready_s: float | None = None
    first_action_s: float | None = None
    stream_done_s: float | None = None
    exec_done_s: float | None = None
    total_turn_s: float | None = None
    overlap_saved_s: float = 0.0
    statements_streamed: int = 0
    statements_executed: int = 0
    stream_aborted: bool = False
    preempted_reason: str | None = None
    prefetch_hits: int = 0
    prefetch_issued: int = 0
    sam3_cache_hits: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0
    completion_tokens: int = 0
    frame_diff_pct: float | None = None
    t2_stagnation_hint: bool = False
    kv_compacted: bool = False
    used_lookahead: bool = False
    used_prefill: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn": self.turn,
            "ttft_s": _r(self.ttft_s),
            "first_stmt_ready_s": _r(self.first_stmt_ready_s),
            "first_action_s": _r(self.first_action_s),
            "stream_done_s": _r(self.stream_done_s),
            "exec_done_s": _r(self.exec_done_s),
            "total_turn_s": _r(self.total_turn_s),
            "overlap_saved_s": _r(self.overlap_saved_s),
            "statements_streamed": self.statements_streamed,
            "statements_executed": self.statements_executed,
            "stream_aborted": self.stream_aborted,
            "preempted_reason": self.preempted_reason,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_issued": self.prefetch_issued,
            "sam3_cache_hits": self.sam3_cache_hits,
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
            "frame_diff_pct": _r(self.frame_diff_pct, 4),
            "t2_stagnation_hint": self.t2_stagnation_hint,
            "kv_compacted": self.kv_compacted,
            "used_lookahead": self.used_lookahead,
            "used_prefill": self.used_prefill,
        }


def _r(val: float | None, ndigits: int = 4) -> float | None:
    if val is None:
        return None
    return round(float(val), ndigits)


def _median(vals: list[float]) -> float | None:
    return round(statistics.median(vals), 4) if vals else None


def _p90(vals: list[float]) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    idx = max(0, math.ceil(0.9 * len(s)) - 1)  # nearest-rank
    return round(s[idx], 4)


@dataclass
class SixClockTelemetry:
    """Episode-level telemetry capturing Skydive's six clocks and reflex stats."""

    episode_started: float = field(default_factory=time.perf_counter)
    episode_ttfa_s: float | None = None
    turns: list[TurnClock] = field(default_factory=list)
    reflex_events: list[dict[str, Any]] = field(default_factory=list)
    reaction_latencies_s: list[dict[str, Any]] = field(default_factory=list)
    safety_events: list[dict[str, Any]] = field(default_factory=list)
    kv_compactions: int = 0
    chunks_dispatched: int = 0
    steps_in_chunks: int = 0
    async_png_writes: int = 0
    lookahead_hits: int = 0
    lookahead_revokes: int = 0
    lookahead_revoke_reasons: list[str] = field(default_factory=list)
    lookahead_overlap_saved_s: float = 0.0
    continuous_tasks_completed: int = 0
    finish_verify_triggers: int = 0
    reuse_delta_sent: int = 0
    reuse_full_sent: int = 0
    reuse_fallback_count: int = 0
    reuse_commit_count: int = 0
    voice_summary: dict[str, Any] | None = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def mark_first_action(self) -> float:
        now = time.perf_counter()
        with self._lock:
            if self.episode_ttfa_s is None:
                self.episode_ttfa_s = now - self.episode_started
            return self.episode_ttfa_s

    def record_turn(self, clock: TurnClock) -> None:
        with self._lock:
            self.turns.append(clock)

    def record_reflex(self, kind: str, **details: Any) -> None:
        with self._lock:
            self.reflex_events.append(
                {
                    "t": round(time.perf_counter() - self.episode_started, 4),
                    "kind": kind,
                    **details,
                }
            )

    def record_reaction(
        self,
        event_kind: str,
        event_t: float,
        preempt_t: float | None = None,
        replan_action_t: float | None = None,
        **details: Any,
    ) -> None:
        with self._lock:
            entry: dict[str, Any] = {
                "kind": event_kind,
                "t": round(event_t - self.episode_started, 4),
                "preempt_latency_s": _r(preempt_t - event_t) if preempt_t is not None else None,
                "replan_action_latency_s": (
                    _r(replan_action_t - event_t) if replan_action_t is not None else None
                ),
                **details,
            }
            self.reaction_latencies_s.append(entry)

    def record_safety(self, tier: str, verdict: str, reason: str, **details: Any) -> None:
        with self._lock:
            self.safety_events.append(
                {
                    "t": round(time.perf_counter() - self.episode_started, 4),
                    "tier": tier,
                    "verdict": verdict,
                    "reason": reason,
                    **details,
                }
            )

    def record_chunk(self, chunk_len: int) -> None:
        with self._lock:
            self.chunks_dispatched += 1
            self.steps_in_chunks += int(chunk_len)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            ttfts = [t.ttft_s for t in self.turns if t.ttft_s is not None]
            ttfas = [t.first_action_s for t in self.turns if t.first_action_s is not None]
            stream_durs = [t.stream_done_s for t in self.turns if t.stream_done_s is not None]
            turn_durs = [t.total_turn_s for t in self.turns if t.total_turn_s is not None]
            overlaps = [t.overlap_saved_s for t in self.turns if t.overlap_saved_s > 0]
            prompt_tot = sum(t.prompt_tokens for t in self.turns)
            cached_tot = sum(t.cached_tokens for t in self.turns)
            reflex_counts: dict[str, int] = {}
            for ev in self.reflex_events:
                k = str(ev["kind"])
                reflex_counts[k] = reflex_counts.get(k, 0) + 1
            preempt_lats = [
                r["preempt_latency_s"]
                for r in self.reaction_latencies_s
                if r.get("preempt_latency_s") is not None
            ]
            replan_lats = [
                r["replan_action_latency_s"]
                for r in self.reaction_latencies_s
                if r.get("replan_action_latency_s") is not None
            ]
            return {
                "episode_ttfa_s": _r(self.episode_ttfa_s),
                "turns": len(self.turns),
                "ttft_s_median": _median(ttfts),
                "ttft_s_p90": _p90(ttfts),
                "turn_ttfa_s_median": _median(ttfas),
                "turn_ttfa_s_p90": _p90(ttfas),
                "stream_done_s_sum": round(sum(stream_durs), 3),
                "turn_wall_s_sum": round(sum(turn_durs), 3),
                "overlap_saved_s_sum": round(sum(overlaps), 3),
                "streams_aborted": sum(1 for t in self.turns if t.stream_aborted),
                "prefetch_issued": sum(t.prefetch_issued for t in self.turns),
                "prefetch_hits": sum(t.prefetch_hits for t in self.turns),
                "sam3_cache_hits": sum(t.sam3_cache_hits for t in self.turns),
                "kv_cache_hit_ratio": round(cached_tot / prompt_tot, 4) if prompt_tot > 0 else 0.0,
                "kv_compactions": self.kv_compactions,
                "chunks_dispatched": self.chunks_dispatched,
                "avg_chunk_size": (
                    round(self.steps_in_chunks / self.chunks_dispatched, 2)
                    if self.chunks_dispatched
                    else 0.0
                ),
                "reflex_counts": reflex_counts,
                "preempt_latency_s_median": _median(preempt_lats),
                "replan_action_latency_s_median": _median(replan_lats),
                "safety_events_count": len(self.safety_events),
                "lookahead_hits": self.lookahead_hits,
                "lookahead_revokes": self.lookahead_revokes,
                "lookahead_revoke_reasons": list(self.lookahead_revoke_reasons),
                "lookahead_overlap_saved_s": round(self.lookahead_overlap_saved_s, 3),
                "continuous_tasks_completed": self.continuous_tasks_completed,
                "finish_verify_triggers": self.finish_verify_triggers,
                "reuse_delta_sent": self.reuse_delta_sent,
                "reuse_full_sent": self.reuse_full_sent,
                "reuse_fallback_count": self.reuse_fallback_count,
                "reuse_commit_count": self.reuse_commit_count,
                **({"voice": self.voice_summary} if self.voice_summary is not None else {}),
                "per_turn": [t.to_dict() for t in self.turns],
                "reflex_events": list(self.reflex_events),
                "reaction_latencies": list(self.reaction_latencies_s),
                "safety_events": list(self.safety_events),
            }
