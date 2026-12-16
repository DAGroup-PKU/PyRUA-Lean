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
    # Non-privileged quality-gated visual restoration (denoising / exposure normalization only when severely degraded)
    enable_quality_gated_restore: bool = True

    # --- Frame-diff gating & compact state projection ---
    enable_frame_diff_gate: bool = True
    dedup_identical_show: bool = False  # conservative default: never drop model-requested show unless enabled
    inject_state_projection: bool = False  # A/B testable: compact state_proj in <tool_response>
    auto_attach_head_on_preempt: bool = True

    # --- Zero-leakage post-action visual verification gate on finish(status='success') ---
    enable_finish_visual_verify: bool = False
    finish_verify_max: int = 1

    # --- Prefix-cache-preserving sliding vision window (hysteresis epoch compaction) ---
    enable_kv_vision_window: bool = True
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
    warmup_on_start: bool = False
    # Optional extra tags recorded in result.json
    profile_name: str = "skydive_duplex_v1"
    extra: dict = field(default_factory=dict)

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
        ):
            raw_val = _os.environ.get(env_key, "").strip()
            if raw_val:
                try:
                    kwargs[attr] = int(raw_val)
                except ValueError:
                    pass
        kwargs.update(overrides)
        return cls(**kwargs)  # type: ignore[arg-type]
