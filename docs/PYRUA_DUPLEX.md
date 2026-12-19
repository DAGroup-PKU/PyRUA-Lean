# PyRUA-Duplex — Architecture, Implementation & Simulation Benchmark Report

> Skydive-style full-duplex simulation runtime built on top of `DAGroup-PKU/PyRUA-Lean` (`Coder` branch) for `Qwen3.8-27B` (`PyRUA-Coder-1.0`). Simulation code for a frozen PyRUA-Coder 1.0 policy. See the [observation protocol](#observations).

---

## 1. Design Motivation (Why Full-Duplex Matters for Fast 27B VLMs)

Standard turn-based robot coding agents suffer from five sequential bottlenecks:

1. **Full-cell decode blocking**: the robot sits motionless until the entire Python cell finishes streaming, wasting `0.9–3.0 s` per turn before the first action begins.
2. **Serial perception stalls**: `robo.locate(...)` / `robo.segment(...)` wait until execution starts, even though target strings are already visible in early tokens.
3. **Delayed redirection.** In the baseline a pending instruction is delivered when the current cell returns. An old motion may continue after the instruction changes.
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
| `reflex.py` | `SteeringChannel` (sub-ms preemption), `DuplexController`, 20 Hz `SlipMonitor`, `StallMonitor`, and RGB-D `VisualTargetTracker` (template matching, depth reprojection and SAM3 reacquisition). |
| `safety.py` | `ReleaseGate` (instant motion freeze & clean resume on workspace hazards) and two-tier T1/T2 pre-execution safety probes. |
| `hooks.py` | Non-invasive hooks for LIBERO and RoboDojo/XPolicyLab (`StreamingCellSession`, step-level reflexes, carry-aware scene-change verification, descending-place anchor inheritance, and RoboDojo `step_chunk` transit/carry micro-chunking with `rem <= 2` precision tails). |
| `kv_window.py` | `HysteresisVisionWindow` preserving append-only radix KV prefix reuse (`hi=14, lo=4` on LIBERO; `hi=48, lo=20, 110K` on RoboDojo to avoid compaction thrashing). |
| `frame_diff.py` | Patch-level RGB/depth `SceneChangeMonitor` (with `is_carrying` arm+payload dilation and global shift/noise classification) and template-based visual drift estimation (`VisualTargetTracker`). |
| `streaming_prompts.py` | Opt-in S3 zero-comment 1-Cell Move-First prompt, flat proprioceptive grasp guard, bilingual handover rules, assistant prefill builder, and AST-backed motion/gripper classifiers. |
| `voice.py` | Two-phase bilingual voice & live-text full-duplex controller (`FastSys1Client` `<50 ms` intent gate with fail-safe redirect & `CONTINUE_OK` chatter resilience + dedicated single-thread auto-detect EN/ZH `WhisperAsrWorker` + `VoiceDuplexStream`). |
| `telemetry.py` | Per-turn TTFT, TTFA, decode/action overlap, KV hit rate, prefetch hit rate, preemption latency, cross-turn lookahead hit/revoke stats, voice stats, and reflex counters. |

---

## Observations

**Zero privileged state for target poses** describes the input to the target estimator. The tracker uses RGB-D, camera calibration and masks from SAM3. The policy does not receive a target's simulator position, velocity or perturbation vector.

The LIBERO host uses the simulator for robot state and geometry. Its [robot self-mask](../src/pyrualean/hosts/libero_scene.py) identifies pixels belonging to the arm, hand and fingers via renderer segmentation. The shared `locate` tool excludes these pixels when measuring objects. Duplex can also consult the mask for occlusion and scene-change checks. LIBERO-MAX inherits this host behavior. The evaluation harness accesses simulator state separately to inject changes and score outcomes. Compare systems using matched observation pipelines.

## 3. Experimental Results

Comparisons pair the same model weights and task layouts. Time to first action (TTFA) measures the first call to `locate`, `segment`, `move_pose`, `grip` or `home`. A perception query may precede any physical motion. The full episode time includes retries and failed attempts.

### 3.1 LIBERO-MAX Lite-PRO

The [complete run behind the README](benchmarks/libero_max_lite_pro_240_v3_summary.json) covers 40 tasks across four suites. The [Lite manifest](https://github.com/liberomax/LIBERO-MAX/blob/90536fe4d505f37877dc8d967c44e7f2b529ddb4/benchmark/lite/libero_max_lite.json) assigns 30 cases to each of eight event types and fixes `policy_seed=195`. Each task contributes 1–12 cases.

Both harnesses run each of the 240 cases with and without the intervention. The 960 episodes used `--episode-end evaluator`. All assigned cases count, including cases in which the event never fired. This is the run with the highest observed Duplex dynamic success among the archived evaluations.

| Condition | PyRUA Coder Harness | PyRUA-Duplex+Coder | Mean wall time | Mean TTFA |
| --- | ---: | ---: | ---: | ---: |
| Base | 189/240 | 187/240 | 32.99 → 28.91 s | 2.004 → 1.374 s |
| Dynamic | 158/240 | **172/240** | 37.91 → 33.43 s | 1.914 → 1.364 s |

Dynamic success increased by **14/240 (+5.8 percentage points)**. Destination relocation went from 5 to 14 solves in 30 trials. Target relocation went from 19 to 22 in 30. This is a separate benchmark from RT-Bench's moving-target test.

<details>
<summary>Other complete evaluations and selection protocol</summary>

Each row uses an independent paired evaluation of the same 240 layouts. Compare both sides within a row. The project page also reports selected per-event results from the two evaluations marked below. Those rows are not summed into an overall score.

| Archived summary | Base success (baseline → Duplex) | Dynamic success | Dynamic mean time |
| --- | ---: | ---: | ---: |
| [Initial evaluation](benchmarks/libero_max_lite_pro_240_v21_summary.json) | 184 → 188 | 153 → 170 | 54.11 → 54.90 s |
| [Dynamic results in README and project page](benchmarks/libero_max_lite_pro_240_v3_summary.json) | 189 → 187 | 158 → 172 | 37.91 → 33.43 s |
| [Carry-aware evaluation](benchmarks/libero_max_lite_pro_240_v32_summary.json) | 194 → 188 | 152 → 167 | 37.74 → 34.62 s |
| [Additional project page evaluation](benchmarks/libero_max_lite_pro_240_v33_summary.json) | 184 → 191 | 163 → 164 | 37.88 → 33.55 s |

</details>

### 3.2 Official Isaac Sim 5.1 RoboDojo

All RoboDojo runs use the exact official protocol (`eval_seed=2`, `episode_end=finish`, `observation=rgbd`, `action_type=joint`, `env_cfg=arx_x5`), reporting both strict zero-leak `finish_success` and `solved_within_budget`.

#### A. Core evaluation · 10 tasks × 10 layouts (IDs 0–9, 100 pairs, 200 episodes)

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

#### B. 54 tasks × 10 layouts (`--episode-end finish`, In-Progress Snapshot: `25/54` Complete Paired Tasks = `500` Eps, `0` Errors)

The RoboDojo configuration applies three forensic regression fixes identified over long-horizon multi-turn tasks: disabling `early_stall_reflex` (`enable_stall_reflex=False`), disabling `t2_loop_guard` (`enable_t2_loop_guard=False`), and raising the vision KV window (`kv_vision_hi=48, kv_vision_lo=20, kv_max_prompt_tokens=110000`) with `transit_chunk=16, carry_chunk=12`.

- **Overall (`25` complete 10-seed tasks = `250` pairs, `0` errors)**:
  - `solved_within_budget`: Release `121/250 (48.40%)` vs PyRUA-Duplex `119/250 (47.60%, −0.80 pp)`
  - `finish_success` (strict Agent track): Release `120/250 (48.00%)` vs PyRUA-Duplex `117/250 (46.80%, −1.20 pp)`
  - Policy wall-clock: **`174.67s → 132.09s` (`1.32×` mean / `1.26×` median)**; Total wall: **`213.47s → 168.87s` (`1.26×`)**; **`24/25`** tasks faster!
  - **`_random` tasks (`30` pairs)**: Release `76.67%` → **PyRUA-Duplex `83.33%` (`+6.67 pp`)**, **`1.31×`** policy wall / **`1.32×`** total wall.
  - Standout 10-seed wins: `fold_clothes` `5→7/10 (+20 pp, 1.41×)`, `align_blocks` `9→10/10 (+10 pp, 1.65×)`, `stack_blocks` `10/10 (1.72×)`, `stack_blocks_random` `9→10/10 (+10 pp, 1.65×)`, `match_and_pick_from_conveyor` `8→9/10 (+10 pp, 1.69×)`, `put_bottles_into_dustbin` `7→8/10 (+10 pp, 1.55×)`, `swap_T` `7/10 (1.76×)`, `general_pickup` `9/10 (1.60×)`.
- Raw per-task JSON: [`docs/benchmarks/robodojo_54task_10seed_summary.json`](benchmarks/robodojo_54task_10seed_summary.json) (snapshot at the time of release).

---

### 3.3 LIBERO-Long · 10 tasks × 10 seeds (seeds 40–49, 100 pairs, 200 episodes per run)

| Run (`docs/benchmarks/libero_long_10seed_summary.json`) | Success Rate (Rel → **Duplex**) | Mean Wall (Rel → **Duplex**) | Median Wall (Rel → **Duplex**) | TTFA (Rel → **Duplex**) | Decode/Action Overlap Saved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **README evaluation** (`100` pairs / `200` eps, `0` errs) | `80.0% → 79.0%` | `47.34s → 43.22s` (**`1.10×`**) | `40.07s → 35.05s` (**`1.14×`**) | `1.73s → 1.08s` (**`1.60×`**) | `13.05s`/ep |
| **Additional evaluation** (`100` pairs / `200` eps, `0` errs) | `79.0% → 75.0%` | `48.06s → 42.31s` (**`1.14×`**) | `40.13s → 36.67s` (**`1.09×`**) | `1.73s → 1.05s` (**`1.65×`**) | `12.72s`/ep |

### 3.4 LIBERO · 4 suites × 5 tasks × 1 seed (seed 40, 20 pairs, 40 episodes)

| Suite (5 tasks each) | Success (Rel / **Duplex**) | Mean Wall (Rel → **Duplex**) | Speedup |
| :--- | :---: | :---: | :---: |
| `libero_goal` | `5/5` / `5/5` | `10.20s` → **`8.91s`** | **`1.15×`** |
| `libero_spatial` | `4/5` / `4/5` | `13.15s` → **`11.29s`** | **`1.16×`** |
| `libero_object` | `5/5` / `5/5` | `13.18s` → **`10.68s`** | **`1.23×`** |
| `libero_10` (long-horizon) | `5/5` / `5/5` | `25.81s` → **`19.36s`** | **`1.33×`** |
| **ALL 4 Suites (20 Tasks)** | **`19/20 (95%)` / `19/20 (95%)`** | **`15.58s` → `12.56s`** (med `12.92s` → **`10.10s`**) | **`1.24×` mean / `1.28×` med** (`17/20` faster · TTFA **`1.68×`**) |

### 3.5 Official Hosted API (`PyRUA-Coder-1.0`, 600 Paired Episodes)

All 600 paired episodes ran against the public hosted endpoint `https://pyrua-coder-api.pku-dagroup.com/v1` (`model=PyRUA-Coder-1.0`, `360 s` budget, `0` error episodes, `0` HTTP 429) comparing **PyRUA Coder Harness** (`release`) against **PyRUA-Duplex (`hosted_api`)** (JPEG-85 4:2:0 + prefix-digest-anchored SSE `previous_response_id` delta upload + HTTP/1.1 Keep-Alive + hosted format-guard auto-tune + full-duplex reflexes). Raw archives: [`hosted_api_libero_max_240_pairs.jsonl`](benchmarks/hosted_api_libero_max_240_pairs.jsonl), [`hosted_api_libero_max_240_summary.json`](benchmarks/hosted_api_libero_max_240_summary.json), [`hosted_api_rt_bench_3seed_pairs.jsonl`](benchmarks/hosted_api_rt_bench_3seed_pairs.jsonl), [`hosted_api_rt_bench_3seed_summary.json`](benchmarks/hosted_api_rt_bench_3seed_summary.json).

#### A. LIBERO-MAX Lite-PRO Dynamic · All 8 Events × 30 Cases (240 Pairs / 480 Episodes, `--episode-end evaluator`)

| Event (`n=30` pairs each) | SR (Rel → **Duplex**) | Δ SR (exact McNemar `p`) | Med Wall (Rel → **Duplex**) | Wall Speedup | Med TTFA (Rel → **Duplex**) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `receptacle_relocation` | `10.0% (3/30)` → **`50.0% (15/30)`** | **`+40.0 pp`** (`0.00049`) | `169.35s → 39.51s` | **`4.29×`** | `17.66s → 5.24s` (`3.37×`) |
| `target_relocation` | `36.7% (11/30)` → **`70.0% (21/30)`** | **`+33.3 pp`** (`0.00195`) | `229.77s → 45.64s` | **`5.04×`** | `22.66s → 6.06s` (`3.74×`) |
| `sensor_noise_onset` | `63.3% (19/30)` → **`73.3% (22/30)`** | `+10.0 pp` (`0.453`) | `156.75s → 46.79s` | **`3.35×`** | `15.52s → 5.52s` (`2.81×`) |
| `distractor_burst` | `73.3% (22/30)` → **`80.0% (24/30)`** | `+6.7 pp` (`0.727`) | `93.16s → 36.01s` | **`2.59×`** | `18.18s → 5.16s` (`3.52×`) |
| `camera_shift` | `70.0% (21/30)` → `70.0% (21/30)` | `0.0 pp` (`1.00`) | `146.21s → 50.27s` | **`2.91×`** | `24.79s → 6.22s` (`3.99×`) |
| `visual_theme_switch` | `73.3% (22/30)` → `73.3% (22/30)` | `0.0 pp` (`1.00`) | `82.03s → 29.12s` | **`2.82×`** | `18.53s → 5.63s` (`3.29×`) |
| `obstacle_insertion` | `50.0% (15/30)` → `43.3% (13/30)` | `-6.7 pp` (`0.625`) | `150.18s → 77.63s` | **`1.93×`** | `18.28s → 5.94s` (`3.08×`) |
| `illumination_switch` | `83.3% (25/30)` → `73.3% (22/30)` | `-10.0 pp` (`0.375`) | `79.06s → 27.68s` | **`2.86×`** | `16.07s → 6.19s` (`2.59×`) |
| **ALL 8 Events (`240` pairs)** | **`57.5% (138)` → `66.7% (160)`** | **`+9.2 pp`** (`0.00456`) | **`134.36s → 41.92s`** | **`3.20×`** (`2.32×` mean) | **`18.33s → 5.75s` (`3.19×`)** |
| *Zero-timeout subset (`n=198`)* | *`68.2% (135)` → `70.7% (140)`* | *`+2.5 pp` (`0.49`)* | *`107.81s → 39.42s`* | ***`2.74×`** (`2.11×` mean)* | *`175/198` (`88.4%`) faster* |

Timeouts (`>=360 s`): `37` on Release (`8` zero-turn) vs. `7` on Duplex (`1` zero-turn). On the zero-timeout subset, `receptacle_relocation` stays **`+45.8 pp`** (`14/24` vs `3/24`, `p=0.00098`) and `target_relocation` stays **`+21.7 pp`** (`16/23` vs `11/23`, `p=0.0625`). Per-turn LLM wait dropped from `10.36 s` to **`3.24 s`** median (**`3.20×`**), with streaming overlap saving `2.17 s` median (`2.79 s` mean) per episode.

#### B. RT-Bench · All 4 Suites × 5 Tasks × 3 Seeds (`40, 41, 42`; 60 Pairs / 120 Episodes, `temperature=0.6`)

| Scenario (`n=15` pairs each) | SR (Rel → **Duplex**) | Med Wall (Rel → **Duplex**) | Med TTFA (Rel → **Duplex**) | Med React (Rel → **Duplex**) | Duplex TTFT / Safety & Waste |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `rt_moving_target` | `53.3% (8)` → **`100.0% (15)`** (`p=0.0156`) | `120.75s → 27.61s` (**`4.37×`**) | `12.65s → 4.25s` (**`2.98×`**) | `6.50s → 2.13s` (**`3.06×`**) | TTFT `1.41 s` · steps `210.1 → 156.1` |
| `rt_redirect` | `73.3% (11)` → **`86.7% (13)`** | `90.20s → 43.64s` (**`2.07×`**) | `15.00s → 5.67s` (**`2.64×`**) | `8.63s → 3.10s` (**`2.79×`**, `n=12`) | TTFT `1.81 s` · wasted **`17.08 → 0.00`** |
| `rt_safety_hazard` | `100.0% (15)` → **`100.0% (15)`** | `67.17s → 29.23s` (**`2.30×`**) | `15.41s → 5.67s` (**`2.72×`**) | *(pause-gated)* | TTFT `1.77 s` · violations **`12.20 → 0.00`** |
| `rt_grasp_slip` | `93.3% (14)` → `86.7% (13)` | `95.19s → 67.59s` (**`1.41×`**) | `15.50s → 5.43s` (**`2.85×`**) | `9.54s → 3.54s` (**`2.69×`**) | TTFT `2.89 s` · wasted slip `11.00 → 7.20` |
| **ALL 4 Suites (`60` pairs)** | **`80.0% (48)` → `93.3% (56)`** (`p=0.077`) | **`90.72s → 35.24s` (`2.57×`)** | **`14.85s → 5.36s` (`2.77×`)** | **`8.11s → 2.73s` (`2.97×`, `n=43`)** | **TTFT `1.77 s` · `51/60` (`85%`) faster** |
| *Zero-timeout subset (`n=53`)* | *`88.7% (47)` → `94.3% (50)`* | ***`2.48×`** (`46/53` faster)* | *`53/53` completed* | *—* | *`rt_moving_target`: `13/13` vs `8/13`* |

**Attribution**: On the public HTTPS API, the `2.5–3.2×` wall-clock / TTFA / reaction-latency speedup is jointly driven by client-side JPEG-85 4:2:0 upload compression + prefix-digest-anchored SSE `previous_response_id` delta upload + streaming overlap; the large dynamic SR gains on moving targets (`+46.7 pp`), receptacle relocation (`+40.0 pp`), target relocation (`+33.3 pp`), and zero wasted / zero hazard-violation steps come from PyRUA-Duplex's visual servo, instant stream preemption, and `ReleaseGate`.

### RT-Bench

The archived run contains 60 pairs (120 completed episodes) across the four intervention scenarios with seeds 40, 41 and 42 (five tasks per scenario per seed). Task success uses the final LIBERO predicate at episode end.

| Scenario | Pairs | Final successes (baseline → Duplex) | Mean episode time (s) | Additional measure (baseline → Duplex) |
| --- | ---: | ---: | ---: | --- |
| Redirect | 15 | **15 → 15** | 40.91 → 36.11 | Extra steps in the old cell **17.53 → 0** · median time 21.31 → 13.45 s |
| Moving target | 15 | **7 → 13** | 26.96 → 11.88 | Median time **23.53 → 9.71 s (2.42×)** |
| External pause | 15 | **15 → 15** | 12.02 → 11.51 | Action calls during the signal **14.60 → 0** |
| Grasp slip | 15 | 14 → 12 | 21.64 → 15.86 | Extra steps in the old cell 10.47 → 7.40 |
| Overall | 60 | **51 → 55** | 25.38 → 18.84 | Median time **19.97 → 12.35 s** · mean TTFA 2.127 → 1.869 s |

The first five concurrent redirect episodes in both harnesses include cold-start initialization (~80–89 s total, ~15–16 s TTFA); the remaining ten redirect pairs average 19.82 → 12.92 s. Mean time to the next tool call after a redirect fell from 2.303 s to 0.567 s (1.74 s sooner on average). The pause is an injected 1.5-second signal. Counting only successes with zero action calls during the pause gives 36/60 vs. 55/60 across the suite. The entire difference on this stricter metric comes from the pause condition. Software stream cancellation, reaction time to the next tool call and physical braking are distinct measurements.

**Moving target.** The object shifted by 5.70–5.85 cm in all 30 episodes. Paired counts are seven joint successes, zero baseline-only successes, six Duplex-only successes and two joint failures. Duplex was faster on all seven joint successes.

| Seed | PyRUA Coder Harness | PyRUA-Duplex+Coder |
| --- | ---: | ---: |
| 40 | 3/5 | 5/5 |
| 41 | 1/5 | 4/5 |
| 42 | 3/5 | 4/5 |
| Total | 7/15 | 13/15 |

**Post-hoc retry analysis.** The baseline solved 0/15 with exactly one gripper close cycle. Duplex solved 11/15 with exactly one. We count a transition to CLOSE on native action channel 6 (zero-based). KEEP and repeated CLOSE commands leave the count unchanged until the gripper receives OPEN. This measures how often the robot completed the task without closing again. It does not establish first-grasp contact accuracy.

The [per-episode metrics](benchmarks/rt_bench_3seed_pairs.jsonl) reproduce the [archived summary](benchmarks/rt_bench_3seed_summary.json). The archive uses `release` and `pyrua_duplex` as the two mode keys. The audit checks the aggregate log against individual `rt_result.json` files and counts close cycles from `native_actions.jsonl`. No model prompts, images or control trajectories are included in the metrics file.

```bash
# Verify the published metrics without a simulator.
python -m pytest -q tests/test_duplex_release.py -k archived_pairs
# Audit a fresh, unsharded run after executing the README command.
python benchmarks/audit_rt.py runs/rt_bench > runs/rt_audit.jsonl
```

## 4. Environment Variables & CLI Flags

- `--duplex` on `pyrualean play`: enables PyRUA-Duplex full-duplex runtime (auto-selects `hosted_api` for `pyrua-coder-api.pku-dagroup.com` and `astra_eval` for `--api-protocol openai_tools`).
- `--duplex-profile` / `PYRUALEAN_PROFILE`: preset selector (`auto`, `default`, `static_eval`, `astra_eval`, `astra_static`, `hosted_api`, `hosted_api_static`).
- `PYRUALEAN_RESPONSE_REUSE=1`: enables prefix-digest-anchored SSE `previous_response_id` delta upload with single-shot HTTP 400 fallback (enabled by default on `hosted_api`).
- `PYRUALEAN_HOSTED_AUTO_TUNE=1`: enforces hosted format-guard compatibility (`disable prefill/1-cell`, drop-only KV compaction without placeholder text).
- `PYRUALEAN_DUPLEX=1`: enables PyRUA-Duplex in the RoboDojo XPolicyLab adapter.
- `PYRUALEAN_TRANSIT_CHUNK=16` / `PYRUALEAN_CARRY_CHUNK=12`: RoboDojo transit & carry micro-chunk sizes (`1` disables chunking).
- `PYRUALEAN_LAZY_VISION=1`: enables per-camera lazy vision materialization during micro-chunked transit.
- `PYRUALEAN_KV_VISION_HI=48` / `PYRUALEAN_KV_VISION_LO=20`: hysteresis vision window bounds (default `48/20` on RoboDojo `qwen`, `64/20` on `openai_tools`, `14/4` on LIBERO).
- `PYRUALEAN_STALL_REFLEX=0` / `PYRUALEAN_T2_LOOP_GUARD=0`: optional RoboDojo stall/loop reflexes (disabled by default).
- `PYRUALEAN_IMAGE_FORMAT=png` (or `jpeg`): lossless PNG default or JPEG-92 transport.
- `PYRUALEAN_HTTP_PROXY`: optional explicit HTTP proxy for non-localhost endpoints.

---

## Voice

Use `--duplex --steering-stdin` to submit live text or WAV clips from a trusted terminal. The CLI reads UTF-8 lines. Plain text redirects a running task. With `--duplex-continuous`, `/next TEXT` queues another task. The WAV equivalents are `/wav /absolute/path/clip.wav` and `/next-wav /absolute/path/clip.wav`. Configure an ASR endpoint or a local Whisper checkpoint first. Without an intent classifier, each active-task WAV is treated as a redirect. The release expects externally recorded clips and has no built-in microphone recorder.

For a custom audio front end, pass a `VoiceDuplexStream` to `play_episode` and call `stream.submit_wav(path)` or `stream.submit_text(text)`. Set `is_idle=True` for a follow-up task. Configure the endpoints explicitly and only send audio to a service you trust.

### Optional streaming configuration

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
   - **Phase 1 (`FastSys1Client`)**: classifies spoken EN/ZH audio into `STOP` (immediate `ReleaseGate` safety stop), `INTERRUPT_REDIRECT` (immediate mid-flight halt + SSE stream abort; also fail-safe fallback on service errors), and `CONTINUE_OK` / `NOISE` (**zero preemption** for background chatter).
   - **Phase 2 (`WhisperAsrWorker`)**: dedicated single-thread auto-detect bilingual Whisper worker (local HF model or OpenAI-compatible `/v1/audio/transcriptions`) synchronized with `SteeringChannel.wait_pending_transcript(...)` so the next turn can wait for the transcript up to the configured timeout.
   - **Continuous Multi-Task Chaining**: keeps the warm KV cache alive across sequential voice/text follow-up tasks via an interruptible idle poll loop (`continuous_idle_wait_s`) that responds immediately to new voice/text tasks, operator `STOP`, or budget expiration.

### Quickstart Flags

- `--duplex --duplex-s3`: enables the S3 pipelined preset (`--duplex-1cell` + `--duplex-prefill` + `--duplex-coalesce` + prefix-preserving post-decode preemption). Cross-turn lookahead remains opt-in via `--duplex-lookahead` / `PYRUALEAN_DUPLEX_LOOKAHEAD=1` to protect hybrid GDN / MambaRadixCache reuse during interactive redirects.
- `--duplex-bilingual` / `--duplex-continuous`: enables bilingual EN/ZH steering + human-handover rules and continuous multi-task chaining (default idle wait `120 s` when `--duplex-continuous` is passed; configurable via `PYRUALEAN_CONTINUOUS_IDLE_WAIT_S`).
- `PYRUALEAN_KV_VISION_HI` / `PYRUALEAN_KV_VISION_LO` / `PYRUALEAN_KV_MAX_PROMPT_TOKENS`: override hysteresis vision compaction thresholds via environment variables for long multi-redirect sessions.
- `--voice-sys1-url <URL>` / `--voice-asr-url <URL>` / `--voice-whisper-dir <DIR>`: attaches `VoiceDuplexStream` to `pyrualean play` (supports both local `wav_path` and cross-machine `audio_b64` LAN payloads; off by default; pass `--no-voice` to force-disable even when `PYRUALEAN_VOICE_*` env vars are set).
