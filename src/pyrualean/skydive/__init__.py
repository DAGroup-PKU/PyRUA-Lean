# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Skydive-style full-duplex harness for PyRUA-Coder (Qwen3.8-27B).

Brings OpenAI Skydive's low-latency full-duplex principles onto the PyRUA-Coder
release harness while preserving the exact trained prompt prefix, Qwen XML layout,
and ``robo`` API:

1. **Streaming Token-to-Action Execution** (:mod:`.stream_parser`, :mod:`.duplex_runtime`):
   Streams SSE tokens from SGLang/vLLM and executes complete top-level Python statements
   in-flight while the 27B backbone keeps decoding subsequent lines, collapsing turn wall
   time from ``T_decode + T_exec`` toward ``max(T_decode, T_exec)`` and cutting TTFA 5-10x.
2. **Speculative Read-Only Perception Prefetch & Cached Fast SAM3** (:mod:`.perception`):
   Detects upcoming ``robo.locate(...)`` / ``robo.segment(...)`` literals directly from
   the live token stream and pre-warms SAM3 on the current frame concurrently with decode
   and prior statements, backed by a persistent keep-alive HTTP client and frame-keyed cache.
3. **Tier-0 Fast-Action & Preemptive Reflex Engine (~5-20 Hz, 0 LLM wait)** (:mod:`.reflex`):
   Step-level preemption hooks for live human steering / safety interrupts (<50 ms),
   in-motion grasp-slip detection, early stall/collision freeze, RGB-D visual-servo
   dynamic target tracking (with robot-arm pixel exclusion), and 5 Hz micro-chunked
   transit execution for RoboDojo XPolicyLab.
4. **Visual Frame-Diff Gate & Prefix-Cache-Safe Sliding Vision Window** (:mod:`.frame_diff`,
   :mod:`.kv_window`):
   64x48 unchanged-baseline luminance diff gating, async zero-stall step recording,
   transactional append-only KV prefix preservation, and hysteresis epoch compaction.
5. **Two-Tier Safety Stack & Release Gate** (:mod:`.safety`):
   T1 (<0.5 ms) pre-execution AST sandbox + kinematic/table/hazard probe before every
   streamed statement; T2 async 3-axis loop/stagnation watchdog + release gate.
"""

from .config import DuplexConfig
from .duplex_runtime import run_skydive_duplex_agent
from .frame_diff import FrameDiffGate, FrameDiffResult, VisualTargetTracker
from .perception import CachedSam3Client
from .reflex import (
    DuplexController,
    PreemptionEvent,
    ReflexConfig,
    SteeringChannel,
    TurnPreempted,
)
from .safety import (
    HandIntrusionResult,
    HumanHandSafetyMonitor,
    ReleaseGate,
    SafetyStack,
    SafetyVerdict,
    VisualSafetyWatcher,
)
from .stream_parser import IncrementalPythonSplitter, StreamingToolCallParser
from .streaming_prompts import (
    BILINGUAL_INTERACTIVE_HEADER,
    ONE_CELL_STREAMING_HEADER,
    build_turn_prefill,
)
from .telemetry import SixClockTelemetry
from .voice import (
    FastSys1Client,
    VoiceDuplexStream,
    VoiceEvent,
    VoiceIntentResult,
    WhisperAsrWorker,
)

__all__ = [
    "BILINGUAL_INTERACTIVE_HEADER",
    "CachedSam3Client",
    "DuplexConfig",
    "DuplexController",
    "FastSys1Client",
    "FrameDiffGate",
    "FrameDiffResult",
    "HandIntrusionResult",
    "HumanHandSafetyMonitor",
    "IncrementalPythonSplitter",
    "ONE_CELL_STREAMING_HEADER",
    "PreemptionEvent",
    "ReflexConfig",
    "ReleaseGate",
    "SafetyStack",
    "SafetyVerdict",
    "SixClockTelemetry",
    "SteeringChannel",
    "StreamingToolCallParser",
    "TurnPreempted",
    "VisualSafetyWatcher",
    "VisualTargetTracker",
    "VoiceDuplexStream",
    "VoiceEvent",
    "VoiceIntentResult",
    "WhisperAsrWorker",
    "build_turn_prefill",
    "run_skydive_duplex_agent",
]
