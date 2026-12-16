# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Two-phase real-time bilingual voice & text full-duplex stream for PyRUA-Duplex.

Integrates low-latency spoken interaction directly with :class:`SteeringChannel`:

1. **Phase 1 — Sub-50 ms FastSys1 Intent Gate** (:class:`FastSys1Client`):
   Classifies live spoken audio (English or Chinese) into five action-oriented intents:
   - ``CONTINUE_OK`` / ``NOISE``: non-interrupt encouragement or background chatter ->
     **zero preemption**, robot keeps moving without pausing.
   - ``STOP``: emergency halt -> immediate :meth:`SteeringChannel.push_safety_stop`.
   - ``INTERRUPT_REDIRECT`` (or ``NEW_TASK`` while moving): immediate mid-flight preemption
     via :meth:`SteeringChannel.push_steering` (halts robot & aborts active SSE stream in
     ``<50 ms``) while placing a transcript barrier on the channel.
2. **Phase 2 — Dedicated Single-Thread Bilingual ASR** (:class:`WhisperAsrWorker`):
   Runs verbatim auto-detect bilingual transcription (English + Chinese, zero forced
   language tag) on a single persistent worker thread (avoiding multi-thread CUDA/cuBLAS
   lazy-initialization stalls) or an OpenAI-compatible ``/v1/audio/transcriptions`` endpoint,
   overlapping with arm deceleration and cell finalization before Turn ``k+1`` replans.
3. **Continuous Multi-Task Queueing** (:class:`VoiceDuplexStream`):
   Accepts spoken or text follow-up tasks between finished subtasks so the runtime can
   chain multi-beat instructions continuously on a single warm KV cache.
"""

from __future__ import annotations

import json
import math
import queue
import threading
import time
import urllib.request
import wave
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .reflex import PreemptionEvent, SteeringChannel

VOICE_INTENTS = frozenset({"STOP", "INTERRUPT_REDIRECT", "CONTINUE_OK", "NOISE", "NEW_TASK"})
NON_INTERRUPT_INTENTS = frozenset({"CONTINUE_OK", "NOISE"})


@dataclass(frozen=True)
class VoiceIntentResult:
    """Output of the Phase-1 sub-50 ms audio intent classifier."""

    intent: str
    confidence: float = 1.0
    latency_ms: float = 0.0
    probs: dict[str, float] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VoiceEvent:
    """Structured telemetry record for one spoken or live-text interaction."""

    timestamp: float
    source: str  # "voice" | "text"
    intent: str
    confidence: float
    fast_sys1_ms: float
    preempted: bool
    transcript: str = ""
    asr_ms: float = 0.0
    action_taken: str = ""
    wav_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": round(self.timestamp, 4),
            "source": self.source,
            "intent": self.intent,
            "confidence": round(self.confidence, 4),
            "fast_sys1_ms": round(self.fast_sys1_ms, 2),
            "preempted": self.preempted,
            "transcript": self.transcript,
            "asr_ms": round(self.asr_ms, 2),
            "action_taken": self.action_taken,
            "wav_path": self.wav_path,
        }


def load_wav_16k_mono(wav_path: str | Path) -> np.ndarray:
    """Load an uncompressed PCM WAV file as float32 mono at 16 kHz (stdlib ``wave``).

    Uses ``scipy.signal.resample_poly`` when available for anti-aliased resampling,
    falling back to pure-NumPy linear interpolation so no extra audio dependency is required.
    """
    with wave.open(str(wav_path), "rb") as wf:
        n_ch = wf.getnchannels()
        sr = wf.getframerate()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {sw} bytes")

    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)

    if sr != 16000 and arr.size > 0:
        try:
            from scipy.signal import resample_poly

            g = math.gcd(16000, sr)
            arr = resample_poly(arr, 16000 // g, sr // g).astype(np.float32)
        except ImportError:
            n_out = max(1, int(round(arr.size * 16000.0 / float(sr))))
            x_old = np.linspace(0.0, 1.0, num=arr.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)

    return np.ascontiguousarray(arr, dtype=np.float32)


def _normalize_intent(raw_label: str) -> str:
    label = str(raw_label or "").strip().upper()
    aliases = {
        "REDIRECT": "INTERRUPT_REDIRECT",
        "INTERRUPT": "INTERRUPT_REDIRECT",
        "EMERGENCY_STOP": "STOP",
        "HALT": "STOP",
        "CONTINUE": "CONTINUE_OK",
        "BACKCHANNEL": "CONTINUE_OK",
        "CHATTER": "CONTINUE_OK",
        "SILENCE": "NOISE",
        "FOLLOWUP": "NEW_TASK",
    }
    return aliases.get(label, label or "INTERRUPT_REDIRECT")


class FastSys1Client:
    """Client for a sub-50 ms FastSys1 spoken-intent classifier service.

    Supports either:
    - An HTTP endpoint exposing ``POST <base_url>/v1/classify_wav`` (using persistent
      ``httpx.Client`` keep-alive with ``urllib`` fallback), or
    - An in-process ``classify_fn(wav_path) -> dict | VoiceIntentResult`` callable.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_s: float = 10.0,
        classify_fn: Callable[[str], dict[str, Any] | VoiceIntentResult] | None = None,
    ) -> None:
        if not base_url and classify_fn is None:
            raise ValueError("FastSys1Client requires either base_url or classify_fn")
        self.base_url = base_url.rstrip("/") if base_url else None
        self.timeout_s = float(timeout_s)
        self._classify_fn = classify_fn
        self._http_client: Any = None
        if self.base_url is not None:
            try:
                import httpx

                self._http_client = httpx.Client(
                    timeout=self.timeout_s,
                    trust_env=False,
                    limits=httpx.Limits(max_connections=4, max_keepalive_connections=4),
                )
            except ImportError:
                self._http_client = None

    def classify(self, wav_path: str | Path, *, parse_directive: bool = False) -> VoiceIntentResult:
        """Classify a WAV clip into one of :data:`VOICE_INTENTS`."""
        wav_str = str(wav_path)
        t0 = time.perf_counter()
        if self._classify_fn is not None:
            out = self._classify_fn(wav_str)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if isinstance(out, VoiceIntentResult):
                return VoiceIntentResult(
                    intent=_normalize_intent(out.intent),
                    confidence=float(out.confidence),
                    latency_ms=out.latency_ms if out.latency_ms > 0 else elapsed_ms,
                    probs=dict(out.probs),
                    raw=dict(out.raw),
                )
            payload = dict(out)
        else:
            assert self.base_url is not None
            url = (
                self.base_url
                if self.base_url.endswith("/v1/classify_wav")
                else f"{self.base_url}/v1/classify_wav"
            )
            req_body: dict[str, Any] = {"wav_path": wav_str, "parse_directive": bool(parse_directive)}
            try:
                _wp = Path(wav_str)
                if _wp.is_file() and _wp.stat().st_size <= 4 * 1024 * 1024:
                    import base64 as _b64

                    req_body["audio_b64"] = _b64.b64encode(_wp.read_bytes()).decode("ascii")
            except OSError:
                pass
            if self._http_client is not None:
                resp = self._http_client.post(url, json=req_body)
                resp.raise_for_status()
                payload = resp.json()
            else:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(req_body).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=self.timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

        intent = _normalize_intent(payload.get("intent", "INTERRUPT_REDIRECT"))
        probs_raw = payload.get("probs") or {}
        probs = {str(k): float(v) for k, v in probs_raw.items()} if isinstance(probs_raw, dict) else {}
        if "confidence" in payload and payload["confidence"] is not None:
            conf = float(payload["confidence"])
        elif intent in probs:
            conf = float(probs[intent])
        else:
            conf = 1.0
        return VoiceIntentResult(
            intent=intent,
            confidence=conf,
            latency_ms=float(payload.get("latency_ms") or elapsed_ms),
            probs=probs,
            raw=payload,
        )

    def close(self) -> None:
        if self._http_client is not None:
            try:
                self._http_client.close()
            except Exception:  # noqa: BLE001
                pass
            self._http_client = None


class WhisperAsrWorker:
    """Dedicated single-thread bilingual ASR worker (auto-detect English + Chinese).

    Keeping all local Whisper calls on one persistent worker thread eliminates multi-thread
    CUDA/cuBLAS lazy initialization latency (~6 s cold spike -> ~70-130 ms steady state).

    Supports three backends (evaluated in priority order):
    1. ``transcribe_fn(wav_path) -> str`` (in-process callable or test double)
    2. ``asr_url`` (OpenAI-compatible ``POST /v1/audio/transcriptions`` multipart upload)
    3. ``model_dir`` (local HuggingFace ``AutoModelForSpeechSeq2Seq``, e.g. Whisper-v3-turbo)
    """

    def __init__(
        self,
        *,
        model_dir: str | Path | None = None,
        asr_url: str | None = None,
        asr_model: str = "whisper-large-v3-turbo",
        device: str = "cuda",
        language: str | None = None,
        max_new_tokens: int = 64,
        timeout_s: float = 30.0,
        transcribe_fn: Callable[[str], str] | None = None,
    ) -> None:
        if model_dir is None and asr_url is None and transcribe_fn is None:
            raise ValueError("WhisperAsrWorker requires model_dir, asr_url, or transcribe_fn")
        self.model_dir = str(model_dir) if model_dir is not None else None
        self.asr_url = asr_url.rstrip("/") if asr_url else None
        self.asr_model = str(asr_model)
        self.device = str(device)
        # None = true bilingual auto-detect (EN + ZH); set explicitly only if desired
        self.language = language
        self.max_new_tokens = int(max_new_tokens)
        self.timeout_s = float(timeout_s)
        self._transcribe_fn = transcribe_fn
        self._closed = False
        self._q: queue.Queue[tuple[str, queue.Queue[tuple[str, float, Exception | None]]] | None] = (
            queue.Queue()
        )
        self._ready = threading.Event()
        self._init_err: Exception | None = None
        self._thread = threading.Thread(
            target=self._worker_loop, name="skydive-whisper-asr", daemon=True
        )
        self._thread.start()
        self._ready.wait(timeout=120.0)
        if self._init_err is not None:
            raise self._init_err

    def _worker_loop(self) -> None:
        proc: Any = None
        mdl: Any = None
        torch_mod: Any = None
        http_client: Any = None

        try:
            if self._transcribe_fn is None and self.asr_url is not None:
                import httpx

                http_client = httpx.Client(
                    timeout=self.timeout_s,
                    trust_env=False,
                    limits=httpx.Limits(max_connections=2, max_keepalive_connections=2),
                )
            elif self._transcribe_fn is None and self.model_dir is not None:
                import torch
                from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

                torch_mod = torch
                dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
                proc = AutoProcessor.from_pretrained(self.model_dir, local_files_only=True)
                mdl = (
                    AutoModelForSpeechSeq2Seq.from_pretrained(
                        self.model_dir, dtype=dtype, local_files_only=True
                    )
                    .to(self.device)
                    .eval()
                )
        except Exception as exc:  # noqa: BLE001
            self._init_err = exc
            self._ready.set()
            return

        self._ready.set()
        try:
            while True:
                item = self._q.get()
                if item is None:
                    break
                wav_path, reply_q = item
                t0 = time.perf_counter()
                try:
                    if self._transcribe_fn is not None:
                        text = str(self._transcribe_fn(wav_path)).strip()
                    elif http_client is not None and self.asr_url is not None:
                        text = self._transcribe_http(http_client, wav_path)
                    else:
                        text = self._transcribe_local(torch_mod, proc, mdl, wav_path)
                    ms = (time.perf_counter() - t0) * 1000.0
                    reply_q.put((text, ms, None))
                except Exception as exc:  # noqa: BLE001
                    ms = (time.perf_counter() - t0) * 1000.0
                    reply_q.put(("", ms, exc))
        finally:
            if http_client is not None:
                try:
                    http_client.close()
                except Exception:  # noqa: BLE001
                    pass

    def _transcribe_http(self, http_client: Any, wav_path: str) -> str:
        assert self.asr_url is not None
        url = (
            self.asr_url
            if self.asr_url.endswith("/transcriptions")
            else f"{self.asr_url}/v1/audio/transcriptions"
        )
        data: dict[str, Any] = {"model": self.asr_model}
        if self.language:
            data["language"] = self.language
        path_obj = Path(wav_path)
        with path_obj.open("rb") as fh:
            resp = http_client.post(
                url,
                data=data,
                files={"file": (path_obj.name, fh, "audio/wav")},
            )
        resp.raise_for_status()
        body = resp.json()
        return str(body.get("text") or "").strip()

    def _transcribe_local(self, torch_mod: Any, proc: Any, mdl: Any, wav_path: str) -> str:
        wav = load_wav_16k_mono(wav_path)
        inp = proc(wav, sampling_rate=16000, return_tensors="pt")
        dtype = torch_mod.bfloat16 if self.device.startswith("cuda") else torch_mod.float32
        feats = inp.input_features.to(device=self.device, dtype=dtype)
        gen_kwargs: dict[str, Any] = {"max_new_tokens": self.max_new_tokens}
        if self.language:
            gen_kwargs["language"] = self.language
            gen_kwargs["task"] = "transcribe"
        with torch_mod.inference_mode():
            ids = mdl.generate(feats, **gen_kwargs)
        return str(proc.batch_decode(ids, skip_special_tokens=True)[0]).strip()

    def transcribe(self, wav_path: str | Path, *, timeout_s: float | None = None) -> tuple[str, float]:
        """Transcribe ``wav_path`` on the dedicated worker thread; returns ``(text, ms)``."""
        if self._closed:
            raise RuntimeError("WhisperAsrWorker is closed")
        rq: queue.Queue[tuple[str, float, Exception | None]] = queue.Queue(maxsize=1)
        self._q.put((str(wav_path), rq))
        text, ms, err = rq.get(timeout=self.timeout_s if timeout_s is None else float(timeout_s))
        if err is not None:
            raise err
        return text, ms

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._q.put(None)
        self._thread.join(timeout=2.0)


class VoiceDuplexStream:
    """Two-phase real-time bilingual voice & live-text controller bound to :class:`SteeringChannel`.

    Typical live loop:
    - While the robot is acting: call :meth:`submit_wav` (from VAD/microphone chunks) or
      :meth:`submit_text`.
      * ``CONTINUE_OK`` / ``NOISE`` -> ignored with **zero interruption**!
      * ``STOP`` -> immediate :meth:`SteeringChannel.push_safety_stop`.
      * ``INTERRUPT_REDIRECT`` -> Phase-1 immediate preemption (``<50 ms``) + Phase-2
        bilingual ASR verbatim transcript resolution synchronized with the runtime's
        next-turn drain barrier.
    - Between tasks in continuous mode: call :meth:`submit_wav(..., is_idle=True)` or
      :meth:`submit_text(..., is_idle=True)`; the runtime drains it via :meth:`pop_next_task`.
    """

    def __init__(
        self,
        steering: SteeringChannel,
        *,
        sys1_client: FastSys1Client | None = None,
        asr_worker: WhisperAsrWorker | None = None,
        redirect_min_confidence: float = 0.0,
        async_asr_on_redirect: bool = True,
    ) -> None:
        self.steering = steering
        self.sys1_client = sys1_client
        self.asr_worker = asr_worker
        self.redirect_min_confidence = float(redirect_min_confidence)
        self.async_asr_on_redirect = bool(async_asr_on_redirect)
        self._lock = threading.Lock()
        self._events: list[VoiceEvent] = []
        self._next_task_q: queue.Queue[str] = queue.Queue()
        self._asr_threads: list[threading.Thread] = []

    @property
    def events(self) -> list[VoiceEvent]:
        with self._lock:
            return list(self._events)

    def _record(self, ev: VoiceEvent) -> VoiceEvent:
        with self._lock:
            self._events.append(ev)
        return ev

    def _record_with_index(self, ev: VoiceEvent) -> tuple[VoiceEvent, int]:
        with self._lock:
            self._events.append(ev)
            return ev, len(self._events) - 1

    def submit_text(
        self,
        text: str,
        *,
        is_idle: bool = False,
        safety_stop: bool = False,
    ) -> VoiceEvent:
        """Inject a live text steering redirect, emergency stop, or follow-up task (<1 ms)."""
        now = time.perf_counter()
        clean = str(text).strip()
        if safety_stop:
            self.steering.push_safety_stop(clean or "text safety stop", source="text")
            return self._record(
                VoiceEvent(
                    timestamp=now,
                    source="text",
                    intent="STOP",
                    confidence=1.0,
                    fast_sys1_ms=0.0,
                    preempted=True,
                    transcript=clean,
                    action_taken="safety_stop",
                )
            )
        if is_idle:
            if clean:
                self._next_task_q.put(clean)
            return self._record(
                VoiceEvent(
                    timestamp=now,
                    source="text",
                    intent="NEW_TASK",
                    confidence=1.0,
                    fast_sys1_ms=0.0,
                    preempted=False,
                    transcript=clean,
                    action_taken="queued_next_task",
                )
            )
        self.steering.push_steering(f"[LIVE TEXT SWITCH] {clean}", source="text", transcript=clean)
        return self._record(
            VoiceEvent(
                timestamp=now,
                source="text",
                intent="INTERRUPT_REDIRECT",
                confidence=1.0,
                fast_sys1_ms=0.0,
                preempted=True,
                transcript=clean,
                action_taken="preempt_text",
            )
        )

    def submit_wav(
        self,
        wav_path: str | Path,
        *,
        is_idle: bool = False,
        fallback_text: str = "",
        wait_for_asr: bool = False,
    ) -> VoiceEvent:
        """Process one spoken WAV clip through the 2-phase FastSys1 + bilingual Whisper pipeline."""
        wav_str = str(wav_path)
        now = time.perf_counter()

        # Idle between tasks -> skip Phase-1 preemption and transcribe follow-up task directly
        if is_idle:
            transcript = fallback_text
            asr_ms = 0.0
            if self.asr_worker is not None:
                try:
                    transcript, asr_ms = self.asr_worker.transcribe(wav_str)
                except Exception:  # noqa: BLE001
                    transcript = fallback_text
            transcript = (transcript or fallback_text).strip()
            if transcript:
                self._next_task_q.put(transcript)
            return self._record(
                VoiceEvent(
                    timestamp=now,
                    source="voice",
                    intent="NEW_TASK",
                    confidence=1.0,
                    fast_sys1_ms=0.0,
                    preempted=False,
                    transcript=transcript,
                    asr_ms=asr_ms,
                    action_taken="queued_next_task",
                    wav_path=wav_str,
                )
            )

        # Phase 1 (<50 ms): FastSys1 spoken-intent classification (fail-safe to redirect on outage
        # so spoken STOP / redirect is NEVER silently dropped!)
        if self.sys1_client is not None:
            try:
                intent_res = self.sys1_client.classify(wav_str, parse_directive=False)
            except Exception as exc:  # noqa: BLE001
                intent_res = VoiceIntentResult(
                    intent="INTERRUPT_REDIRECT",
                    confidence=1.0,
                    latency_ms=(time.perf_counter() - now) * 1000.0,
                    raw={"classify_error": f"{type(exc).__name__}: {exc}"},
                )
        else:
            intent_res = VoiceIntentResult(
                intent="INTERRUPT_REDIRECT", confidence=1.0, latency_ms=0.0
            )

        # Non-interrupt chatter / encouragement -> ZERO stop!
        if intent_res.intent in NON_INTERRUPT_INTENTS:
            return self._record(
                VoiceEvent(
                    timestamp=now,
                    source="voice",
                    intent=intent_res.intent,
                    confidence=intent_res.confidence,
                    fast_sys1_ms=intent_res.latency_ms,
                    preempted=False,
                    action_taken="ignored_chatter",
                    wav_path=wav_str,
                )
            )

        # Safety stop -> immediate ReleaseGate hazard stop
        if intent_res.intent == "STOP":
            self.steering.push_safety_stop(
                "[LIVE VOICE STOP] Spoken emergency stop detected",
                source="voice",
                intent=intent_res.intent,
                confidence=intent_res.confidence,
                fast_sys1_ms=round(intent_res.latency_ms, 2),
            )
            return self._record(
                VoiceEvent(
                    timestamp=now,
                    source="voice",
                    intent="STOP",
                    confidence=intent_res.confidence,
                    fast_sys1_ms=intent_res.latency_ms,
                    preempted=True,
                    action_taken="safety_stop",
                    wav_path=wav_str,
                )
            )

        # Low-confidence redirect filter (optional)
        if intent_res.confidence < self.redirect_min_confidence:
            return self._record(
                VoiceEvent(
                    timestamp=now,
                    source="voice",
                    intent=intent_res.intent,
                    confidence=intent_res.confidence,
                    fast_sys1_ms=intent_res.latency_ms,
                    preempted=False,
                    action_taken="below_confidence_threshold",
                    wav_path=wav_str,
                )
            )

        # INTERRUPT_REDIRECT / mid-flight NEW_TASK:
        # Step A (Phase 1): set transcript barrier BEFORE pushing preemption so Turn k+1 waits
        # for Phase-2 ASR to attach verbatim text while the arm brakes RIGHT NOW!
        self.steering.begin_pending_transcript()
        placeholder = (
            f"[LIVE VOICE REDIRECT] {fallback_text}"
            if fallback_text
            else "[LIVE VOICE REDIRECT] Spoken redirect detected; transcribing..."
        )
        pushed_ev: PreemptionEvent = self.steering.push_steering(
            placeholder,
            source="voice",
            intent=intent_res.intent,
            confidence=intent_res.confidence,
            fast_sys1_ms=round(intent_res.latency_ms, 2),
        )

        # Step B (Phase 2): run bilingual Whisper ASR (concurrently with arm deceleration)
        initial_event, event_idx = self._record_with_index(
            VoiceEvent(
                timestamp=now,
                source="voice",
                intent=intent_res.intent,
                confidence=intent_res.confidence,
                fast_sys1_ms=intent_res.latency_ms,
                preempted=True,
                transcript=fallback_text,
                asr_ms=0.0,
                action_taken="preempt_redirect",
                wav_path=wav_str,
            )
        )

        def _finish_phase2() -> VoiceEvent:
            transcript = fallback_text
            asr_ms = 0.0
            try:
                if self.asr_worker is not None:
                    try:
                        transcript, asr_ms = self.asr_worker.transcribe(wav_str)
                    except Exception:  # noqa: BLE001
                        transcript = fallback_text
                final_txt = (transcript or fallback_text).strip()
                updated = VoiceEvent(
                    timestamp=now,
                    source="voice",
                    intent=intent_res.intent,
                    confidence=intent_res.confidence,
                    fast_sys1_ms=intent_res.latency_ms,
                    preempted=True,
                    transcript=final_txt,
                    asr_ms=asr_ms,
                    action_taken="preempt_redirect",
                    wav_path=wav_str,
                )
                with self._lock:
                    if 0 <= event_idx < len(self._events):
                        self._events[event_idx] = updated
                is_fallback_msg = not bool(final_txt)
                enriched = (
                    f"[LIVE VOICE REDIRECT] {final_txt}"
                    if final_txt
                    else "[LIVE VOICE REDIRECT] Spoken redirect received; inspect scene and replan."
                )
                self.steering.resolve_pending_transcript(
                    enriched,
                    replace_event=pushed_ev,
                    is_fallback=is_fallback_msg,
                )
                return updated
            except BaseException:
                self.steering.resolve_pending_transcript(None, replace_event=pushed_ev, is_fallback=True)
                raise

        if self.async_asr_on_redirect and not wait_for_asr:
            th = threading.Thread(
                target=_finish_phase2, name="skydive-voice-phase2", daemon=True
            )
            th.start()
            with self._lock:
                self._asr_threads = [t for t in self._asr_threads if t.is_alive()]
                self._asr_threads.append(th)
            return initial_event
        return _finish_phase2()

    def pop_next_task(self, timeout_s: float = 0.0) -> str | None:
        """Pop a queued follow-up task instruction for continuous multi-task sessions."""
        try:
            if timeout_s <= 0.0:
                return self._next_task_q.get_nowait()
            return self._next_task_q.get(timeout=float(timeout_s))
        except queue.Empty:
            return None

    def summary(self) -> dict[str, Any]:
        with self._lock:
            evs = list(self._events)
        sys1_lats = [e.fast_sys1_ms for e in evs if e.fast_sys1_ms > 0]
        asr_lats = [e.asr_ms for e in evs if e.asr_ms > 0]
        return {
            "total_events": len(evs),
            "preempts": sum(1 for e in evs if e.preempted),
            "ignored_chatter": sum(1 for e in evs if e.action_taken == "ignored_chatter"),
            "safety_stops": sum(1 for e in evs if e.action_taken == "safety_stop"),
            "next_tasks_queued": sum(1 for e in evs if e.action_taken == "queued_next_task"),
            "fast_sys1_ms_mean": round(sum(sys1_lats) / len(sys1_lats), 2) if sys1_lats else None,
            "asr_ms_mean": round(sum(asr_lats) / len(asr_lats), 2) if asr_lats else None,
            "events": [e.to_dict() for e in evs],
        }

    def close(self) -> None:
        with self._lock:
            threads = list(self._asr_threads)
            self._asr_threads.clear()
        for th in threads:
            th.join(timeout=2.0)
        if self.sys1_client is not None:
            self.sys1_client.close()
        if self.asr_worker is not None:
            self.asr_worker.close()
