# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Configuration for the Skydive-style full-duplex PyRUA-Coder harness."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class DuplexConfig:
    """Knobs for the Skydive-style full-duplex harness (all cleanly ablatable)."""

    # --- Streaming token-to-action execution ---
    enable_streaming_exec: bool = True
    enable_stream_abort: bool = True
    enable_speculative_prefetch: bool = True

    # --- S3 Pipelined Acceleration (opt-in; defaults keep exact Turn-0 behavior) ---
    enable_1cell_streaming: bool = False
    enable_bilingual_steering: bool = False
    enable_assistant_prefill: bool = False
    prefill_turn0_locate: bool = True
    coalesce_pure_python_stmts: bool = False
    enable_cross_turn_lookahead: bool = False
    lookahead_settle_s: float = 0.15
    lookahead_min_grasp_opening: float = 0.01
    lookahead_image_max_side: int = 448
    # Keep already-completed assistant text verbatim when preemption occurs post-decode so
    # hybrid GDN/Mamba RadixCache checkpoints stay aligned; unexecuted lines are reported in tool_response.
    preserve_completed_prefix_on_preempt: bool = False

    # --- Continuous multi-task & two-phase bilingual voice session (opt-in) ---
    enable_continuous_session: bool = False
    continuous_idle_wait_s: float = 0.0
    voice_asr_wait_timeout_s: float = 2.0

    # --- Fast perception & async I/O ---
    enable_sam3_cache: bool = True
    sam3_cache_size: int = 64
    enable_async_step_io: bool = True
    png_compress_level: int = 1  # fast lossless PNG (3-5x faster than default zlib-6, pixel-identical!)
    image_transport_format: str = "png"  # "png" (pixel-exact to training) or "jpeg"
    jpeg_quality: int = 92
    jpeg_subsampling: int | None = None  # 0 = 4:4:4 (sharp small objects/text when using JPEG)

    # --- Tier-0 fast-action reflexes (~5-20 Hz, 0 LLM wait) ---
    enable_steering_preemption: bool = True
    enable_slip_reflex: bool = True
    enable_stall_reflex: bool = True
    enable_visual_servo_reflex: bool = True
    # RoboDojo XPolicyLab transit micro-chunking (1 = disabled / release single-step)
    transit_chunk_size: int = 16
    # Chunk size when carrying a held object (preserves SlipMonitor responsiveness)
    carry_chunk_size: int = 8
    # Lazy on-demand RTX vision capture on RoboDojo (state-only during blind motion, full RGB-D on demand)
    enable_lazy_vision: bool = True
    # Minimum waypoints remaining before switching back to single-step precision
    precision_tail_steps: int = 2
    # Visual servo cadence (check every N native steps during approaching move_to; 4 -> 5 Hz at 20 Hz)
    visual_servo_stride: int = 4
    visual_servo_smooth_min_m: float = 0.018
    visual_servo_jump_m: float = 0.095
    # Track both target (empty grasp) and goal receptacle (while carrying) via 5 Hz visual servo
    enable_receptacle_visual_servo: bool = True
    # VisualServo v2 (#1-#5): Warm SAM3 ~100ms zero-LLM re-acquisition, depth+gradient multiscale,
    # velocity lead interception, 4-DoF (x,y,z,yaw) tracking, and zero-stutter online OSC injection
    enable_warm_sam3_reacquire: bool = True
    warm_sam3_reacquire_min_score: float = 0.40
    warm_sam3_max_per_move: int = 2
    enable_depth_multiscale_track: bool = True
    enable_velocity_lead: bool = True
    velocity_lead_max_s: float = 0.28
    enable_4dof_track: bool = True
    enable_zero_stutter_servo: bool = True
    # Tier-0 non-robot mid-motion sudden scene-change preemption (catches relocations, obstacles, camera/light shifts)
    enable_scene_change_preempt: bool = True
    # Whether global visual shifts (camera tilt/theme/lighting) preempt mid-motion or degrade passively
    preempt_on_global_shift: bool = False
    # Non-privileged quality-gated visual restoration (denoising / exposure normalization only when severely degraded)
    enable_quality_gated_restore: bool = True

    # --- Frame-diff gating & compact state projection ---
    enable_frame_diff_gate: bool = True
    dedup_identical_show: bool = False  # conservative default: never drop model-requested show unless enabled
    inject_state_projection: bool = False  # A/B testable: compact state_proj in <tool_response>
    auto_attach_head_on_preempt: bool = True
    auto_attach_wrist_on_preempt: bool = False

    # --- Zero-leakage post-action visual verification gate on finish(status='success') ---
    enable_finish_visual_verify: bool = False
    finish_verify_max: int = 1

    # --- Prefix-cache-preserving sliding vision window (hysteresis epoch compaction) ---
    enable_kv_vision_window: bool = True
    kv_vision_omit_placeholder: bool = True
    # High-water mark: compact only when total vision images in transcript exceed this
    kv_vision_hi: int = 48
    # Low-water mark: keep card images + this many most-recent observation images after compaction
    kv_vision_lo: int = 16
    # Also trigger compaction if prompt tokens exceed this ceiling
    kv_max_prompt_tokens: int = 128000

    # --- Two-tier safety stack, real visual human-hand E-STOP & T2 stagnation guard ---
    enable_t1_safety: bool = True
    enable_t2_loop_guard: bool = True
    enable_visual_hand_safety: bool = True
    visual_hand_min_skin_ratio: float = 0.012
    visual_hand_confirm_frames: int = 2
    visual_hand_clear_frames: int = 3
    visual_hand_poll_hz: float = 15.0
    visual_hand_auto_resume: bool = True
    t2_no_change_turns: int = 3
    t2_repeat_code_turns: int = 3
    t2_temp_bump: float = 0.15
    t2_max_temp: float = 0.85

    # --- HTTP / serving ---
    http_pool_connections: int = 4
    enable_http2: bool = False  # auto-negotiate HTTP/2 on https:// endpoints when h2 is installed
    # Stateful SSE previous_response_id delta upload (None = auto: ON for hosted PyRUA-Coder API, OFF locally)
    enable_response_reuse: bool | None = None
    # Guard hosted PyRUA-Coder API against server-rejected extensions (KV placeholder rewrite, S3 prefill/1-cell)
    hosted_api_auto_tune: bool = True
    warmup_on_start: bool = False
    # Optional extra tags recorded in result.json
    profile_name: str = "skydive_duplex_v1"
    extra: dict = field(default_factory=dict)

    @classmethod
    def for_static_eval(cls, **overrides: object) -> DuplexConfig:
        """Low-overhead static benchmark profile (S3 pipelining, no false dynamic reflex preempts)."""
        base: dict[str, object] = {
            "profile_name": "static_eval",
            "enable_visual_hand_safety": False,
            "enable_scene_change_preempt": False,
            "preempt_on_global_shift": False,
            "enable_visual_servo_reflex": False,
            "enable_receptacle_visual_servo": False,
            "enable_stall_reflex": False,
            "enable_quality_gated_restore": False,
            "enable_slip_reflex": True,
            "enable_streaming_exec": True,
            "enable_speculative_prefetch": True,
            "enable_sam3_cache": True,
            "enable_lazy_vision": True,
            "enable_async_step_io": True,
            "enable_1cell_streaming": True,
            "enable_assistant_prefill": True,
            "prefill_turn0_locate": False,
            "coalesce_pure_python_stmts": True,
            "preserve_completed_prefix_on_preempt": True,
            "enable_finish_visual_verify": True,
            "enable_cross_turn_lookahead": False,
        }
        base.update(overrides)
        return cls(**base)  # type: ignore[arg-type]

    @classmethod
    def for_astra_eval(cls, *, static: bool = False, **overrides: object) -> DuplexConfig:
        """Optimized Frontier LLM API (``openai_tools`` / ``gpt-6.3-astra``) profile.

        Eliminates multi-turn PNG HTTP 413 payload bloat via crisp JPEG (92, 4:4:4 subsampling=0),
        enables HTTP/2 auto-negotiation on HTTPS endpoints, applies S3 1-cell move-first
        streaming to minimize high-latency reasoning turns, and keeps prefix-cache-friendly
        vision window bounds.
        """
        base: dict[str, object] = {
            "profile_name": "astra_static" if static else "astra_eval",
            "enable_visual_hand_safety": False,
            "enable_streaming_exec": True,
            "enable_stream_abort": True,
            "enable_speculative_prefetch": True,
            "enable_sam3_cache": True,
            "enable_lazy_vision": True,
            "enable_async_step_io": True,
            "enable_http2": True,
            "image_transport_format": "jpeg",
            "jpeg_quality": 92,
            "jpeg_subsampling": 0,
            "enable_1cell_streaming": True,
            "enable_assistant_prefill": False,
            "prefill_turn0_locate": False,
            "coalesce_pure_python_stmts": True,
            "preserve_completed_prefix_on_preempt": True,
            "enable_finish_visual_verify": True,
            "enable_cross_turn_lookahead": False,
            "enable_kv_vision_window": True,
            "kv_vision_hi": 48,
            "kv_vision_lo": 16,
            "kv_max_prompt_tokens": 200000,
            "enable_slip_reflex": True,
            "enable_stall_reflex": False,
            "enable_quality_gated_restore": False,
            "enable_scene_change_preempt": not static,
            "preempt_on_global_shift": False,
            "enable_visual_servo_reflex": not static,
            "enable_receptacle_visual_servo": not static,
            "auto_attach_head_on_preempt": True,
            "auto_attach_wrist_on_preempt": not static,
        }
        base.update(overrides)
        return cls(**base)  # type: ignore[arg-type]

    @classmethod
    def for_hosted_api(cls, *, static: bool = False, **overrides: object) -> DuplexConfig:
        """Optimized profile for the hosted PyRUA-Coder public API (HTTPS behind Cloudflare).

        Combines prefix-digest-anchored SSE ``previous_response_id`` delta upload, compact
        JPEG-85 4:2:0 image transport, HTTP/1.1 Keep-Alive, and format-guard compliance
        (disabling S3 prefill, 1-cell prompt append, and ``<tool_response>`` placeholder rewriting).
        Pass ``static=True`` (``hosted_api_static``) for static benchmarks to disable motion/scene
        reflexes while keeping streaming execution and SAM3 prefetch.
        """
        base: dict[str, object] = {
            "profile_name": "hosted_api_static" if static else "hosted_api",
            "image_transport_format": "jpeg",
            "jpeg_quality": 85,
            "jpeg_subsampling": 2,
            "png_compress_level": 6,
            "enable_response_reuse": True,
            "hosted_api_auto_tune": True,
            "enable_http2": False,
            "enable_kv_vision_window": False,
            "kv_vision_omit_placeholder": False,
            "enable_1cell_streaming": False,
            "enable_assistant_prefill": False,
            "coalesce_pure_python_stmts": False,
            "enable_cross_turn_lookahead": False,
            "preserve_completed_prefix_on_preempt": True,
            "enable_visual_hand_safety": False,
            "enable_bilingual_steering": False,
            "enable_continuous_session": False,
            "enable_finish_visual_verify": False,
            "warmup_on_start": False,
        }
        if static:
            base.update(
                {
                    "enable_slip_reflex": False,
                    "enable_stall_reflex": False,
                    "enable_visual_servo_reflex": False,
                    "enable_scene_change_preempt": False,
                }
            )
        base.update(overrides)
        return cls(**base)  # type: ignore[arg-type]

    @classmethod
    def from_profile(cls, name: str, **overrides: object) -> DuplexConfig:
        """Resolve a named DuplexConfig profile (``default``, ``static_eval``, ``astra_eval``, ``astra_static``, ``hosted_api``, ``hosted_api_static``)."""
        key = (name or "").strip().lower().replace("-", "_")
        if key in ("", "default", "skydive_duplex_v1"):
            return cls(**overrides)  # type: ignore[arg-type]
        if key in ("static", "static_eval", "libero_static"):
            return cls.for_static_eval(**overrides)
        if key in ("astra", "astra_eval", "frontier", "openai_tools"):
            return cls.for_astra_eval(static=False, **overrides)
        if key in ("astra_static", "frontier_static", "openai_tools_static"):
            return cls.for_astra_eval(static=True, **overrides)
        if key in ("hosted_api", "hosted", "public_api", "api"):
            return cls.for_hosted_api(static=False, **overrides)
        if key in ("hosted_api_static", "hosted_static", "api_static"):
            return cls.for_hosted_api(static=True, **overrides)
        raise ValueError(
            f"Unknown DuplexConfig profile {name!r}; expected one of: "
            "default, static_eval, astra_eval, astra_static, hosted_api, hosted_api_static"
        )

    @classmethod
    def from_env(cls, **overrides: object) -> DuplexConfig:
        """Build a ``DuplexConfig`` from ``PYRUALEAN_*`` env vars; explicit ``overrides`` win."""
        import os as _os

        def _env_on(name: str) -> bool:
            return _os.environ.get(name, "").strip().lower() in ("1", "true", "yes")

        def _env_off(name: str) -> bool:
            return _os.environ.get(name, "").strip().lower() in ("0", "false", "no")

        kwargs: dict[str, object] = {}
        if _env_on("PYRUALEAN_DUPLEX_S3"):
            kwargs["enable_1cell_streaming"] = True
            kwargs["enable_assistant_prefill"] = True
            kwargs["coalesce_pure_python_stmts"] = True
            kwargs["preserve_completed_prefix_on_preempt"] = True
            # Cross-turn speculative lookahead branches hybrid GDN/Mamba RadixCache
            # (--mamba-max-states-per-path 2), causing full re-prefill on live redirect revoke.
            # Keep opt-in via PYRUALEAN_DUPLEX_LOOKAHEAD=1 for non-interactive/pure-Transformer runs.
            if _env_on("PYRUALEAN_DUPLEX_LOOKAHEAD"):
                kwargs["enable_cross_turn_lookahead"] = True
        if _env_on("PYRUALEAN_DUPLEX_1CELL"):
            kwargs["enable_1cell_streaming"] = True
        if _env_on("PYRUALEAN_DUPLEX_PREFILL"):
            kwargs["enable_assistant_prefill"] = True
        if _env_on("PYRUALEAN_DUPLEX_COALESCE"):
            kwargs["coalesce_pure_python_stmts"] = True
        if _env_on("PYRUALEAN_DUPLEX_LOOKAHEAD"):
            kwargs["enable_cross_turn_lookahead"] = True
        if _env_off("PYRUALEAN_DUPLEX_LOOKAHEAD"):
            kwargs["enable_cross_turn_lookahead"] = False
        if _env_on("PYRUALEAN_DUPLEX_BILINGUAL"):
            kwargs["enable_bilingual_steering"] = True
        if _env_on("PYRUALEAN_FINISH_VERIFY"):
            kwargs["enable_finish_visual_verify"] = True
        if _env_off("PYRUALEAN_FINISH_VERIFY"):
            kwargs["enable_finish_visual_verify"] = False
        if _env_on("PYRUALEAN_HAND_SAFETY"):
            kwargs["enable_visual_hand_safety"] = True
        if _env_off("PYRUALEAN_HAND_SAFETY"):
            kwargs["enable_visual_hand_safety"] = False
        if _env_on("PYRUALEAN_HTTP2"):
            kwargs["enable_http2"] = True
        if _env_off("PYRUALEAN_HTTP2"):
            kwargs["enable_http2"] = False
        raw_reuse = _os.environ.get("PYRUA_REUSE_RESPONSES", "").strip().lower()
        if raw_reuse in ("1", "true", "yes"):
            kwargs["enable_response_reuse"] = True
        elif raw_reuse in ("0", "false", "no"):
            kwargs["enable_response_reuse"] = False
        elif raw_reuse == "auto":
            kwargs["enable_response_reuse"] = None
        if _env_on("PYRUALEAN_HOSTED_API_AUTO_TUNE"):
            kwargs["hosted_api_auto_tune"] = True
        if _env_off("PYRUALEAN_HOSTED_API_AUTO_TUNE"):
            kwargs["hosted_api_auto_tune"] = False
        if _env_on("PYRUALEAN_KV_VISION_WINDOW"):
            kwargs["enable_kv_vision_window"] = True
        if _env_off("PYRUALEAN_KV_VISION_WINDOW"):
            kwargs["enable_kv_vision_window"] = False
        if _env_on("PYRUALEAN_KV_VISION_OMIT_PLACEHOLDER"):
            kwargs["kv_vision_omit_placeholder"] = True
        if _env_off("PYRUALEAN_KV_VISION_OMIT_PLACEHOLDER"):
            kwargs["kv_vision_omit_placeholder"] = False
        if _env_on("PYRUALEAN_PREEMPT_ON_GLOBAL_SHIFT"):
            kwargs["preempt_on_global_shift"] = True
        if _env_off("PYRUALEAN_PREEMPT_ON_GLOBAL_SHIFT"):
            kwargs["preempt_on_global_shift"] = False
        raw_img_fmt = _os.environ.get("PYRUALEAN_IMAGE_FORMAT", "").strip().lower()
        if raw_img_fmt in ("png", "jpeg", "jpg"):
            kwargs["image_transport_format"] = "jpeg" if raw_img_fmt == "jpg" else raw_img_fmt
        raw_jq = _os.environ.get("PYRUALEAN_JPEG_QUALITY", "").strip()
        if raw_jq:
            try:
                kwargs["jpeg_quality"] = int(raw_jq)
            except ValueError:
                pass
        raw_jsub = _os.environ.get("PYRUALEAN_JPEG_SUBSAMPLING", "").strip()
        if raw_jsub:
            try:
                kwargs["jpeg_subsampling"] = int(raw_jsub)
            except ValueError:
                pass
        if _env_on("PYRUALEAN_DUPLEX_CONTINUOUS"):
            kwargs["enable_continuous_session"] = True
            raw_wait = _os.environ.get("PYRUALEAN_CONTINUOUS_IDLE_WAIT_S", "").strip()
            if raw_wait:
                try:
                    kwargs["continuous_idle_wait_s"] = max(0.0, float(raw_wait))
                except ValueError:
                    kwargs["continuous_idle_wait_s"] = 120.0
            else:
                kwargs["continuous_idle_wait_s"] = 120.0
        for env_key, attr in (
            ("PYRUALEAN_KV_VISION_HI", "kv_vision_hi"),
            ("PYRUALEAN_KV_VISION_LO", "kv_vision_lo"),
            ("PYRUALEAN_KV_MAX_PROMPT_TOKENS", "kv_max_prompt_tokens"),
            ("PYRUALEAN_PNG_COMPRESS_LEVEL", "png_compress_level"),
        ):
            raw_val = _os.environ.get(env_key, "").strip()
            if raw_val:
                try:
                    kwargs[attr] = int(raw_val)
                except ValueError:
                    pass
        kwargs.update(overrides)
        raw_profile = _os.environ.get("PYRUALEAN_PROFILE", "").strip()
        if raw_profile:
            return cls.from_profile(raw_profile, **kwargs)
        return cls(**kwargs)  # type: ignore[arg-type]
