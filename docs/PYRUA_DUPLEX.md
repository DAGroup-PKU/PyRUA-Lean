# PyRUA-Duplex — Architecture, Implementation & Simulation Benchmark Report

> Skydive-style full-duplex simulation runtime built on top of `DAGroup-PKU/PyRUA-Lean` (`Coder` branch) for `Qwen3.8-27B` (`PyRUA-Coder-1.0`). Zero model retraining, zero privileged simulator ground truth, simulation-only release.

---

## 1. Design Motivation (Why Full-Duplex Matters for Fast 27B VLMs)

Standard turn-based robot coding agents suffer from five sequential bottlenecks:

1. **Full-cell decode blocking**: the robot sits motionless until the entire Python cell finishes streaming, wasting `0.9–3.0 s` per turn before the first action begins.
2. **Serial perception stalls**: `robo.locate(...)` / `robo.segment(...)` wait until execution starts, even though target strings are already visible in early tokens.
3. **Zero mid-flight preemption**: mid-execution scene shifts, user goal overrides, or human-hand safety hazards are ignored until the current cell completes (`15–30+` wasted/unsafe steps).
4. **Slow System-2 loop for continuous physics**: tracking a silently relocated target/receptacle or catching a mid-air grasp slip takes a full VLM round-trip when handled purely by the LLM.
5. **Multi-turn vision context growth & per-step transport**: long-horizon episodes accumulate dozens of images and serialize full RGB-D frames on every 20 Hz transit step.

**PyRUA-Duplex** resolves all five inside the harness without changing weights or tool schemas.

---

## 2. Module Map (`src/pyrualean/skydive/`)

| File | Responsibility |
| :--- | :--- |
| `config.py` | `DuplexConfig` knobs (XPolicyLab `model.py` reads the `PYRUALEAN_*` variables of §4). |
| `stream_parser.py` | Incremental AST parser splitting live SSE tool-call deltas into executable top-level Python statements + speculative `locate`/`segment` call extraction. |
| `duplex_runtime.py` | Full-duplex SSE streaming runtime (`run_skydive_duplex_agent`): overlaps token decoding with statement execution, supports `<0.5 ms` mid-stream HTTP abort on true preemption while draining ordinary non-preempted Python errors cleanly to protect hybrid Mamba-SSM RadixCache. |
| `perception.py` | `CachedSam3Client` (background speculative SAM3 prefetch + frame-hash deduplication), per-camera lazy vision materialization (`ensure_camera_fn`), fast image encoding, and asynchronous step PNG persistence. |
| `reflex.py` | `SteeringChannel` (sub-ms preemption), `DuplexController`, 20 Hz `SlipMonitor`, `StallMonitor`, and non-privileged 5 Hz RGB-D `VisualTargetTracker` (zero ground truth, pure mask-template + depth re-projection + SAM3 reacquisition). |
| `safety.py` | `ReleaseGate` (instant motion freeze & clean resume on workspace hazards) and two-tier T1/T2 pre-execution safety probes. |
| `hooks.py` | Non-invasive hooks for LIBERO and RoboDojo/XPolicyLab (`StreamingCellSession`, step-level reflexes, carry-aware scene-change verification, descending-place anchor inheritance, and RoboDojo `step_chunk` transit/carry micro-chunking with `rem <= 2` precision tails). |
| `kv_window.py` | `HysteresisVisionWindow` preserving append-only radix KV prefix reuse (`hi=14, lo=4` on LIBERO; `hi=48, lo=20, 110K` on RoboDojo to avoid compaction thrashing). |
| `frame_diff.py` | Patch-level RGB/depth `SceneChangeMonitor` (with `is_carrying` arm+payload dilation and global shift/noise classification) and template-based visual drift estimation (`VisualTargetTracker`). |
| `streaming_prompts.py` | Opt-in S3 zero-comment 1-Cell Move-First prompt, flat proprioceptive grasp guard, bilingual handover rules, assistant prefill builder, and AST-backed motion/gripper classifiers. |
| `voice.py` | Two-phase bilingual voice & live-text full-duplex controller (`FastSys1Client` `<50 ms` intent gate with fail-safe redirect & `CONTINUE_OK` chatter resilience + dedicated single-thread auto-detect EN/ZH `WhisperAsrWorker` + `VoiceDuplexStream`). |
| `telemetry.py` | Per-turn TTFT, TTFA, decode/action overlap, KV hit rate, prefetch hit rate, preemption latency, cross-turn lookahead hit/revoke stats, voice stats, and reflex counters. |

---

## 3. Experimental Results (Strictly Paired Simulation Benchmarks)

All experiments use identical `Qwen3.8-27B` (`PyRUA-Coder-1.0`) BF16+MTP weights, identical seeds/layouts, and zero privileged simulator information. Every summary JSON is archived in [`docs/benchmarks/`](benchmarks/).

### 3.1 `LIBERO-MAX Lite-PRO` (Official 240 Pairs = 960 Episodes per Run, 8 Dynamic Events × 30 Cases)

Evaluated under `--episode-end evaluator` with `0` error episodes across all 4 full 960-episode ablation runs (`3,840` total episodes). Each case runs paired **Base** (no intervention) and **Dynamic** (mid-execution intervention) arms, reporting paired dynamic decay `Δ = Dynamic − Base`.

#### Full 4-Run Progression (`n = 240` Base + `n = 240` Dynamic per run)

| Variant (`docs/benchmarks/`) | Base SR (Rel → **Duplex**) | Dynamic SR (Rel → **Duplex**) | Paired Decay `Δ` (Rel → **Duplex**) | Base Wall / TTFA Speedup | Dynamic Wall / TTFA Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v2.1`** ([JSON](benchmarks/libero_max_lite_pro_240_v21_summary.json)) | `76.67% → 78.33%` (**`+1.66 pp`**) | `63.75% → 70.83%` (**`+7.08 pp`**) | `−12.92 → −7.50 pp` (**`+5.42 pp`**) | `1.03×` / `1.23×` | `0.99×` / `1.21×` |
| **`v3`** Dynamic-Reactive ([JSON](benchmarks/libero_max_lite_pro_240_v3_summary.json)) | `78.75% → 77.92%` (`−0.83 pp`) | `65.83% → 71.67%` (**`+5.84 pp`**) | `−12.92 → −6.25 pp` (**`+6.67 pp`**) | **`1.14×`** / **`1.46×`** | **`1.13×`** (`1.24×` med) / **`1.40×`** |
| **`v3.2`** Carry-Safe ([JSON](benchmarks/libero_max_lite_pro_240_v32_summary.json)) | `80.83% → 78.33%` (`−2.50 pp`) | `63.33% → 69.58%` (**`+6.25 pp`**) | `−17.50 → −8.75 pp` (**`+8.75 pp`**) | **`1.14×`** / **`1.51×`** | **`1.09×`** / **`1.43×`** |
| **`v3.3`** Base-Zero-FP ([JSON](benchmarks/libero_max_lite_pro_240_v33_summary.json)) | `76.67% → 79.58%` (**`+2.91 pp`**) | `67.92% → 68.33%` (**`+0.41 pp`**) | `−8.75 → −11.25 pp` (`−2.50 pp`) | **`1.15×`** (`32.96 → 28.58s`) / **`1.47×`** | **`1.13×`** (`37.88 → 33.55s`) / **`1.39×`** |

#### Per-Event Dynamic Breakdown (`v3` Dynamic-Reactive & `v3.3` Base-Zero-FP, `n = 30` pairs/event)

| `LIBERO-MAX` Event (`n=30` each) | `v3` Dyn SR (Rel → **Duplex**) | `v3` Dyn Wall | `v3.3` Base SR (Rel → **Duplex**) | `v3.3` Dyn SR (Rel → **Duplex**) | `v3.3` Dyn Wall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `receptacle_relocation` | `16.7% → 46.7%` (**`+30.0 pp`**) | `46.9s → 38.9s` (`1.21×`) | `80.0% → 76.7%` | `16.7% → 43.3%` (**`+26.7 pp`**) | `50.1s → 37.4s` (**`1.34×`**) |
| `target_relocation` | `63.3% → 73.3%` (**`+10.0 pp`**) | `46.2s → 34.6s` (**`1.33×`**) | `80.0% → 80.0%` | `76.7% → 66.7%` (`−10.0 pp`) | `46.6s → 40.0s` (`1.17×`) |
| `distractor_burst` | `66.7% → 86.7%` (**`+20.0 pp`**) | `37.0s → 31.6s` (`1.17×`) | `93.3% → 100.0%` (**`+6.7 pp`**) | `80.0% → 73.3%` (`−6.7 pp`) | `35.6s → 32.7s` (`1.09×`) |
| `camera_shift` | `73.3% → 76.7%` (**`+3.3 pp`**) | `36.2s → 33.1s` (`1.09×`) | `80.0% → 80.0%` | `70.0% → 80.0%` (**`+10.0 pp`**) | `33.9s → 30.6s` (`1.11×`) |
| `illumination_switch` | `86.7% → 90.0%` (**`+3.3 pp`**) | `23.9s → 23.0s` (`1.04×`) | `90.0% → 86.7%` | `90.0% → 83.3%` (`−6.7 pp`) | `25.6s → 25.1s` (`1.02×`) |
| `visual_theme_switch` | `83.3% → 80.0%` (`−3.3 pp`) | `29.5s → 25.2s` (`1.17×`) | `66.7% → 83.3%` (**`+16.7 pp`**) | `80.0% → 80.0%` (`+0.0 pp`) | `28.2s → 24.2s` (`1.17×`) |
| `sensor_noise_onset` | `83.3% → 80.0%` (`−3.3 pp`) | `31.0s → 29.1s` (`1.06×`) | `76.7% → 80.0%` (**`+3.3 pp`**) | `80.0% → 76.7%` (`−3.3 pp`) | `31.2s → 31.4s` (`0.99×`) |
| `obstacle_insertion` | `53.3% → 40.0%` (`−13.3 pp`) | `52.7s → 51.9s` (`1.01×`) | `46.7% → 50.0%` (**`+3.3 pp`**) | `50.0% → 43.3%` (`−6.7 pp`) | `51.8s → 47.1s` (`1.10×`) |

- **Key engineering lessons verified by ablations**:
  - Removing open-air waypoint shortcutting (`air_waypoint`) recovered `obstacle_insertion` (`v3` `−13.3 pp` → `v3.2` `+3.3 pp`).
  - Carry-aware arm+payload dilation (`is_carrying`, `carry_dilate_cells=9`) eliminated carried-object `world_object_change` false positives (`7/37` → `1/240` on Base).
  - Requiring SAM3 verification on projected wrist boxes & Step-0 templates plus descending-place anchor inheritance cut Base `visual_servo_adjust` false triggers `15 → 3` and lifted Base SR to **`79.58% (+2.91 pp)`**.

---

### 3.2 Official Isaac Sim 5.1 RoboDojo

All RoboDojo runs use the exact official protocol (`eval_seed=2`, `episode_end=finish`, `observation=rgbd`, `action_type=joint`, `env_cfg=arx_x5`), reporting both strict zero-leak `finish_success` and `solved_within_budget`.

#### A. 10-Task × 10-Seed Core (`100` Pairs / `200` Episodes, `v4`, BF16+MTP — `10/10` All Tasks Faster)

| Official RoboDojo Task (`n=10` layouts each) | Solved-in-Budget (Rel → **Duplex**) | Finish Success (Rel → **Duplex**) | Policy Wall Mean (Rel → **Duplex**) | Policy Speedup | Total Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `general_pickup` | `9/10 → 9/10` | `8/10 → 8/10` | `59.9s → 37.5s` | **`1.60×`** | `1.32×` |
| `swap_T` | `7/10 → 7/10` | `7/10 → 7/10` | `63.9s → 36.4s` | **`1.76×`** | `1.42×` |
| `stack_blocks` | `10/10 → 10/10` | `10/10 → 10/10` | `78.7s → 45.8s` | **`1.72×`** | `1.46×` |
| `align_blocks` | `9/10 → 10/10` | `9/10 → 10/10` | `62.3s → 37.8s` | **`1.65×`** | `1.38×` |
| `solve_equation` | `3/10 → 2/10` | `3/10 → 2/10` | `76.0s → 58.9s` | **`1.29×`** | `1.25×` |
| `stack_bowls` | `9/10 → 9/10` | `9/10 → 8/10` | `170.6s → 128.9s` | **`1.32×`** | `1.27×` |
| `put_bottles_into_dustbin` | `7/10 → 8/10` | `7/10 → 8/10` | `214.1s → 138.4s` | **`1.55×`** | `1.46×` |
| `match_and_pick_from_conveyor` | `8/10 → 9/10` | `8/10 → 9/10` | `157.8s → 93.5s` | **`1.69×`** | `1.55×` |
| `cover_blocks` | `10/10 → 10/10` | `10/10 → 10/10` | `131.0s → 90.4s` | **`1.45×`** | `1.35×` |
| `fold_clothes_random` | `7/10 → 7/10` | `7/10 → 7/10` | `205.0s → 167.9s` | **`1.22×`** | `1.24×` |
| **ALL 10 Tasks (`100` Pairs / `200` Eps)** | **`79.0% → 81.0% (+2.0 pp)`** | **`78.0% → 79.0% (+1.0 pp)`** | **`121.9s → 83.6s`** | **`1.46×` (`10/10` faster)** | **`1.36×`** |

*(Historical 3-layout warm-cache split is archived in [`docs/benchmarks/robodojo_10task_summary.json`](benchmarks/robodojo_10task_summary.json): Finish `76.7% → 83.3% (+6.7 pp)`, warm mean `1.43×` / warm median `1.65×`.)*

#### B. 54-Task × 10-Seed Full Suite (`v4`, `--episode-end finish`, In-Progress Snapshot: `25/54` Complete Paired Tasks = `500` Eps, `0` Errors)

RoboDojo `v4` applies three forensic regression fixes identified over long-horizon multi-turn tasks: disabling `early_stall_reflex` (`enable_stall_reflex=False`), disabling `t2_loop_guard` (`enable_t2_loop_guard=False`), and raising the vision KV window (`kv_vision_hi=48, kv_vision_lo=20, kv_max_prompt_tokens=110000`) with `transit_chunk=16, carry_chunk=12`.

- **Overall (`25` complete 10-seed tasks = `250` pairs, `0` errors)**:
  - `solved_within_budget`: Release `121/250 (48.40%)` vs PyRUA-Duplex `119/250 (47.60%, −0.80 pp)`
  - `finish_success` (strict Agent track): Release `120/250 (48.00%)` vs PyRUA-Duplex `117/250 (46.80%, −1.20 pp)`
  - Policy wall-clock: **`174.67s → 132.09s` (`1.32×` mean / `1.26×` median)**; Total wall: **`213.47s → 168.87s` (`1.26×`)**; **`24/25`** tasks faster!
  - **`_random` tasks (`30` pairs)**: Release `76.67%` → **PyRUA-Duplex `83.33%` (`+6.67 pp`)**, **`1.31×`** policy wall / **`1.32×`** total wall.
  - Standout 10-seed wins: `fold_clothes` `5→7/10 (+20 pp, 1.41×)`, `align_blocks` `9→10/10 (+10 pp, 1.65×)`, `stack_blocks` `10/10 (1.72×)`, `stack_blocks_random` `9→10/10 (+10 pp, 1.65×)`, `match_and_pick_from_conveyor` `8→9/10 (+10 pp, 1.69×)`, `put_bottles_into_dustbin` `7→8/10 (+10 pp, 1.55×)`, `swap_T` `7/10 (1.76×)`, `general_pickup` `9/10 (1.60×)`.
- Raw per-task JSON: [`docs/benchmarks/robodojo_54task_10seed_summary.json`](benchmarks/robodojo_54task_10seed_summary.json) *(auto-updated to `54/54` upon completion of the remaining long-tail tasks)*.

---

### 3.3 `LIBERO-Long` 10-Seed (`libero_10`, 10 Tasks × 10 Seeds = 200 Episodes per Run)

| Run (`docs/benchmarks/libero_long_10seed_summary.json`) | Success Rate (Rel → **Duplex**) | Mean Wall (Rel → **Duplex**) | Median Wall (Rel → **Duplex**) | TTFA (Rel → **Duplex**) | Decode/Action Overlap Saved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v3`** (`100` pairs / `200` eps, `0` errs) | `80.0% → 79.0%` | `47.34s → 43.22s` (**`1.10×`**) | `40.07s → 35.05s` (**`1.14×`**) | `1.73s → 1.08s` (**`1.60×`**) | `13.05s`/ep |
| **`v3.3`** (`100` pairs / `200` eps, `0` errs) | `79.0% → 75.0%` | `48.06s → 42.31s` (**`1.14×`**) | `40.13s → 36.67s` (**`1.09×`**) | `1.73s → 1.05s` (**`1.65×`**) | `12.72s`/ep |

### 3.4 LIBERO Full 4-Suite Evaluation (20 Tasks × 2 Modes = 40 Episodes, BF16+MTP)

| Suite (5 tasks each) | Success (Rel / **Duplex**) | Mean Wall (Rel → **Duplex**) | Speedup |
| :--- | :---: | :---: | :---: |
| `libero_goal` | `5/5` / `5/5` | `10.20s` → **`8.91s`** | **`1.15×`** |
| `libero_spatial` | `4/5` / `4/5` | `13.15s` → **`11.29s`** | **`1.16×`** |
| `libero_object` | `5/5` / `5/5` | `13.18s` → **`10.68s`** | **`1.23×`** |
| `libero_10` (long-horizon) | `5/5` / `5/5` | `25.81s` → **`19.36s`** | **`1.33×`** |
| **ALL 4 Suites (20 Tasks)** | **`19/20 (95%)` / `19/20 (95%)`** | **`15.58s` → `12.56s`** (med `12.92s` → **`10.10s`**) | **`1.24×` mean / `1.28×` med** (`17/20` faster · TTFA **`1.68×`**) |

### Appendix A: Controlled Real-Time Micro-Benchmark (`RT-Bench`, Preemption & Reflex Telemetry)

To measure sub-millisecond preemption latency, safety-gate violation counts, and KV/prefetch hit rates in isolation, we additionally run a controlled 5-scenario stress suite (`90` pairs = `180` episodes, BF16+MTP; [`docs/benchmarks/rt_bench_3seed_summary.json`](benchmarks/rt_bench_3seed_summary.json)):

| Scenario (18 pairs each) | Metric | PyRUA-Coder **Release** | **PyRUA-Duplex** | Gain |
| :--- | :--- | :---: | :---: | :--- |
| **Static LIBERO** | Wall / TTFA | `11.18s` / `0.85s` | **`9.59s` / `0.48s`** | **`1.17×` wall · `1.77×` TTFA** |
| **Mid-Flight Redirect** | Wasted Steps / Wall | `15.6` / `15.92s` | **`0.0` / `12.50s`** | **`0.20 ms` preempt · `1.27×` wall** |
| **Moving Target (5.7 cm, 0 notice)** | Median Wall / Success | `19.39s` / `83.3%` | **`9.04s` / `94.4%`** | **`2.14×` median · `+11.1 pp` acc** |
| **Safety Hazard (1.5s Hand)** | Violation Steps / Safe-SR | `12.27` / `0.0%` | **`0.00` / `94.4%`** | **100% zero violations** |
| **Mid-Carry Grasp Slip (0 notice)** | Wasted Steps / Wall | `12.8` / `18.62s` | **`6.3` / `15.33s`** | **`−51%` waste · `1.21×` wall** |
| **OVERALL (90 Pairs / 180 Eps)** | **Safe-Success / Wall / TTFA** | **`77.8%` / `15.39s` / `0.902s`** | **`94.4%` / `12.32s` / `0.472s`** | **`+16.7 pp` · `1.25×` (`p=1.78e-11`) · TTFA `1.91×`** |

- **Telemetry**: KV Prefix Hit **`93.09%`**, Speculative SAM3 Prefetch Hit **`97.8%`**, Median Preempt Latency **`0.20 ms`**.
- **Stacking with `W4MLP-FP8Attn` (90 eps Seed 40)**: Harness saves `4.4×` more wall time than quantization alone (`3.98s` vs `0.90s`); stacking both achieves **`30/30 (100%)` Safe-Success**, **`1.41×–1.44×`** overall (`10.76–10.94s` vs `15.45s` BF16 Release), and **`2.48×`** (`8.66s`) on Moving Target (peak `309.1 tok/s`).

---

## 4. Environment Variables & CLI Flags

- `--duplex` on `pyrualean play`: enables PyRUA-Duplex full-duplex runtime.
- `PYRUALEAN_DUPLEX=1`: enables PyRUA-Duplex in XPolicyLab (`RoboDojo` / `RoboTwin`).
- `PYRUALEAN_TRANSIT_CHUNK=16` / `PYRUALEAN_CARRY_CHUNK=12`: RoboDojo transit & carry micro-chunk sizes (`1` disables chunking).
- `PYRUALEAN_LAZY_VISION=1`: enables per-camera lazy vision materialization during micro-chunked transit.
- `PYRUALEAN_KV_VISION_HI=48` / `PYRUALEAN_KV_VISION_LO=20`: hysteresis vision window bounds (default `48/20` on RoboDojo `qwen`, `64/20` on `openai_tools`, `14/4` on LIBERO).
- `PYRUALEAN_STALL_REFLEX=0` / `PYRUALEAN_T2_LOOP_GUARD=0`: optional RoboDojo stall/loop reflexes (disabled by default in v4 for zero accuracy regression).
- `PYRUALEAN_IMAGE_FORMAT=png` (or `jpeg`): lossless PNG default or JPEG-92 transport.
- `PYRUALEAN_HTTP_PROXY`: optional explicit HTTP proxy for non-localhost endpoints.

---

## 5. S3 Pipelined Acceleration & Two-Phase Bilingual Voice Stream (Opt-In)

All extensions below are **strictly opt-in** (default `False` in `DuplexConfig`; call `DuplexConfig.from_env()` to load `PYRUALEAN_*` overrides programmatically without clobbering explicit kwargs) so existing `--duplex` simulation evaluations and Turn-0 prompts remain byte-for-byte unchanged unless enabled:

1. **Zero-Comment 1-Cell Move-First Streaming + Flat Proprioceptive Guard (`--duplex-1cell`)**:
   Eliminates the Turn-0 locate barrier by chaining locate -> move-first grasp -> top-level proprioceptive grasp check -> carry -> place -> retreat in one streamed cell, collapsing turn count and output tokens while preserving automatic visual recovery on grasp failure.
2. **Turn-1 & Post-Preempt Assistant Prefill (`--duplex-prefill`)**:
   Sends `continue_final_message=True, add_generation_prompt=False` with `<tool_call><function=python><parameter=code>\na = robo.locate(` on Turn 1 (or the Python cell opening tag right after a mid-flight preemption; automatically disabled when `thinking=True`) and seeds `StreamingToolCallParser.seed_prefix(...)` so Line-1 perception starts immediately without comments or prose.
3. **Motion-Boundary Pure-Python Statement Coalescing (`--duplex-coalesce`)**:
   Batches consecutive pure-Python arithmetic/setup lines and dispatches them together at the next robot motion, perception, or observation call.
4. **Cross-Turn In-Flight Pipelined Lookahead + Arrival Consistency Gate (`--duplex-lookahead`)**:
   Opt-in speculative pre-decode of Turn `k+1` while Turn `k` completes trailing upward retreat after `set_gripper(OPEN)` or upward lift after `set_gripper(CLOSE)`. Uses cache-only live frames (`render=False`, never renders off-thread), skips speculation when KV compaction is imminent, and enforces an Arrival Consistency Gate (verifying zero exceptions, blocks, unreached actions, dropped stdout/images, preemptions, or post-lift slip / unreleased open) before promoting Turn `k+1`.
5. **Two-Phase Real-Time Bilingual Voice & Continuous Multi-Task Sessions (`--duplex-bilingual`, `--duplex-continuous`)**:
   - **Phase 1 (`FastSys1Client`, `<50 ms`)**: classifies spoken EN/ZH audio into `STOP` (immediate `ReleaseGate` safety stop), `INTERRUPT_REDIRECT` (immediate mid-flight halt + SSE stream abort; also fail-safe fallback on service errors), and `CONTINUE_OK` / `NOISE` (**zero preemption** for background chatter).
   - **Phase 2 (`WhisperAsrWorker`)**: dedicated single-thread auto-detect bilingual Whisper worker (local HF model or OpenAI-compatible `/v1/audio/transcriptions`) synchronized with `SteeringChannel.wait_pending_transcript(...)` so verbatim Chinese/English transcripts always land before Turn `k+1` replans.
   - **Continuous Multi-Task Chaining**: keeps the warm KV cache alive across sequential voice/text follow-up tasks via an interruptible idle poll loop (`continuous_idle_wait_s`) that responds immediately to new voice/text tasks, operator `STOP`, or budget expiration.

### Quickstart Flags

- `--duplex --duplex-s3`: enables the S3 pipelined preset (`--duplex-1cell` + `--duplex-prefill` + `--duplex-coalesce` + prefix-preserving post-decode preemption). Cross-turn lookahead remains opt-in via `--duplex-lookahead` / `PYRUALEAN_DUPLEX_LOOKAHEAD=1` to protect hybrid GDN / MambaRadixCache reuse during interactive redirects.
- `--duplex-bilingual` / `--duplex-continuous`: enables bilingual EN/ZH steering + human-handover rules and continuous multi-task chaining (default idle wait `120 s` when `--duplex-continuous` is passed; configurable via `PYRUALEAN_CONTINUOUS_IDLE_WAIT_S`).
- `PYRUALEAN_KV_VISION_HI` / `PYRUALEAN_KV_VISION_LO` / `PYRUALEAN_KV_MAX_PROMPT_TOKENS`: override hysteresis vision compaction thresholds via environment variables for long multi-redirect sessions.
- `--voice-sys1-url <URL>` / `--voice-asr-url <URL>` / `--voice-whisper-dir <DIR>`: attaches `VoiceDuplexStream` to `pyrualean play` (supports both local `wav_path` and cross-machine `audio_b64` LAN payloads; off by default; pass `--no-voice` to force-disable even when `PYRUALEAN_VOICE_*` env vars are set).
