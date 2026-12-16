# PyRUA-Duplex — Architecture, Implementation & Benchmark Report

> Skydive-style full-duplex runtime built on top of `DAGroup-PKU/PyRUA-Lean` (`Coder` branch) for `Qwen3.8-27B` (`PyRUA-Coder-1.0`). Zero model retraining, zero privileged simulator ground truth.

---

## 1. Design Motivation (Why Full-Duplex Matters for Small 27B VLMs)

Standard turn-based robot coding agents suffer from five sequential bottlenecks:

1. **Full-cell decode blocking**: the robot sits motionless until the entire Python cell finishes streaming, wasting `0.9–3.0 s` per turn before the first action begins.
2. **Serial perception stalls**: `robo.locate(...)` / `robo.segment(...)` wait until execution starts, even though target strings are already visible in early tokens.
3. **Zero mid-flight preemption**: live user goal changes or human-hand safety hazards are ignored until the current cell finishes (`15–30+` wasted/unsafe steps).
4. **Slow System-2 loop for continuous physics**: tracking a slowly drifting object or catching a mid-air grasp slip takes a full VLM round-trip when handled purely by the LLM.
5. **Multi-turn vision context growth & per-step transport**: long-horizon tasks accumulate dozens of images (inflating TTFT and blowing context windows) and serialize full RGB-D frames on every 20 Hz transit step.

**PyRUA-Duplex** solves all five inside the harness without modifying model weights or tool schemas.

---

## 2. Module Map (`src/pyrualean/skydive/`)

| File | Responsibility |
| :--- | :--- |
| `config.py` | `DuplexConfig` presets (`default`, `fastest`) and `PYRUALEAN_DUPLEX_*` env overrides. |
| `stream_parser.py` | Incremental AST parser splitting live SSE tool-call deltas into executable top-level Python statements + speculative `locate`/`segment` call extraction. |
| `duplex_runtime.py` | Full-duplex SSE streaming runtime (`run_skydive_duplex_agent`): overlaps token decoding with statement execution, supports `<0.5 ms` mid-stream HTTP abort on preemption, and maintains append-only KV prefixes. |
| `perception.py` | `CachedSam3Client` (background speculative SAM3 prefetch + frame-hash deduplication), fast image encoding, and asynchronous step image persistence. |
| `reflex.py` | `SteeringChannel` (sub-ms preemption), `DuplexController`, 20 Hz `SlipMonitor`, `StallMonitor`, and non-privileged 5 Hz RGB-D `VisualTargetTracker` (zero ground truth, pure mask-template + depth re-projection). |
| `safety.py` | `ReleaseGate` (instant motion freeze & clean resume on workspace hazards) and two-tier T1/T2 pre-execution safety probes. |
| `hooks.py` | Non-invasive hooks for LIBERO and RoboDojo/XPolicyLab (`StreamingCellSession`, step-level reflexes, and 5 Hz `step_chunk` transit micro-chunking with `rem <= 2` precision tails). |
| `kv_window.py` | `HysteresisVisionWindow` (`hi=14, lo=4`, `max_prompt_tokens=48000`) preventing prompt bloat while preserving `90–93%` radix KV cache prefix reuse. |
| `frame_diff.py` | Patch-level RGB/depth frame-diff detector & observation metadata. |
| `telemetry.py` | Per-turn TTFT, TTFA, decode/action overlap, KV hit rate, prefetch hit rate, preemption latency, and reflex counters. |

---

## 3. Experimental Results (460 Strictly Paired Episodes)

All experiments use identical `Qwen3.8-27B` (`PyRUA-Coder-1.0`) weights, identical seeds/layouts, and zero privileged simulator information.

### 3.1 Official Isaac Sim 5.1 RoboDojo (10 Tasks × 3 Layouts = 30 Pairs / 60 Episodes, BF16+MTP)

Each `(task, mode)` executes Layouts `0, 1, 2` in a single Isaac Sim + `sam3_local.shared` process (`eval_seed=2`, `episode_end=finish`, `observation=rgbd`, `action_type=joint`, `env_cfg=arx_x5`). Layout 0 includes one-time `sam3_local` compilation; Layouts 1 & 2 (`20` warm pairs) measure steady-state policy speed.

| Official RoboDojo Task | Finish Success (Rel → **Duplex**) | All-3 Total Wall (Rel → **Duplex**) | All-3 Speedup | Warm-2 Mean Wall (Rel → **Duplex**) | Warm-2 Speedup |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `general_pickup` | `2/3` → **`3/3` (100%)** | `221.8s` → **`155.3s`** | **`1.43×`** | `77.9s` → **`46.7s`** | **`1.67×`** |
| `swap_T` | `2/3` → `2/3` | `248.5s` → **`143.0s`** | **`1.74×`** | `77.2s` → **`31.7s`** | **`2.43×`** |
| `stack_blocks` | `3/3` → **`3/3` (100%)** | `239.6s` → **`179.2s`** | **`1.34×`** | `63.9s` → **`42.8s`** | **`1.49×`** |
| `align_blocks` | `3/3` → `2/3` | `219.4s` → **`150.1s`** | **`1.46×`** | `53.0s` → **`37.9s`** | **`1.40×`** |
| `solve_equation` | `1/3` → `1/3` | `197.7s` → `229.7s` | `0.86×` | `51.8s` → `65.0s` | `0.80×` |
| `stack_bowls` | `2/3` → **`3/3` (100%)** | `570.7s` → **`371.8s`** | **`1.53×`** | `201.7s` → **`136.2s`** | **`1.48×`** |
| `put_bottles_into_dustbin` | `2/3` → **`3/3` (100%)** | `551.0s` → **`375.8s`** | **`1.47×`** | `134.5s` → **`110.5s`** | **`1.22×`** |
| `match_and_pick_from_conveyor` | `3/3` → **`3/3` (100%)** | `521.9s` → **`357.4s`** | **`1.46×`** | `131.9s` → **`65.2s`** | **`2.02×`** |
| `cover_blocks` | `3/3` → **`3/3` (100%)** | `410.3s` → **`256.2s`** | **`1.60×`** | `114.6s` → **`68.8s`** | **`1.67×`** |
| `fold_clothes_random` | `2/3` → `2/3` | `415.7s` → **`365.4s`** | **`1.14×`** | `117.5s` → **`112.4s`** | **`1.05×`** |
| **FULL 10-Task (30 Pairs / 60 Eps)** | **`23/30 (76.7%)` → `25/30 (83.3%)` (`+6.7%`)** | **`3596.5s` → `2583.9s`** (`119.88s` → **`86.13s`**) | **`1.39×`** (`28/30` = **`93.3%`**, `p=4.34e-7`) | **`102.40s` → `71.73s`** (med `108.38s` → **`65.81s`**) | **`1.43×` mean / `1.65×` med** (`19/20` = **`95.0%`**) |

- **Controlled Both-Solved Warm Speedup (`n = 14` warm pairs where both succeeded)**: **`89.21s` → `62.00s` (`1.44×` faster)**.
- Raw summary JSON: [`docs/benchmarks/robodojo_10task_summary.json`](benchmarks/robodojo_10task_summary.json).

### 3.2 LIBERO Full 4-Suite Evaluation (20 Tasks × 2 Modes = 40 Episodes, BF16+MTP)

| Suite (5 tasks each) | Success (Rel / **Duplex**) | Mean Wall (Rel → **Duplex**) | Speedup |
| :--- | :---: | :---: | :---: |
| `libero_goal` | `5/5` / `5/5` | `10.20s` → **`8.91s`** | **`1.15×`** |
| `libero_spatial` | `4/5` / `4/5` | `13.15s` → **`11.29s`** | **`1.16×`** |
| `libero_object` | `5/5` / `5/5` | `13.18s` → **`10.68s`** | **`1.23×`** |
| `libero_10` (long-horizon) | `5/5` / `5/5` | `25.81s` → **`19.36s`** | **`1.33×`** |
| **ALL 4 Suites (20 Tasks)** | **`19/20 (95%)` / `19/20 (95%)`** | **`15.58s` → `12.56s`** (med `12.92s` → **`10.10s`**) | **`1.24×` mean / `1.28×` med** (`17/20` faster · TTFA **`1.68×`**) |

### 3.3 LIBERO `RT-Bench` 3-Seed Real-Time Suite (90 Pairs = 180 Episodes, BF16+MTP)

| Scenario (18 pairs each) | Metric | PyRUA-Coder **Release** | **PyRUA-Duplex** | Gain |
| :--- | :--- | :---: | :---: | :--- |
| **Static LIBERO** | Wall / TTFA | `11.18s` / `0.85s` | **`9.59s` / `0.48s`** | **`1.17×` wall · `1.77×` TTFA** |
| **Mid-Flight Redirect** | Wasted Steps / Wall | `15.6` / `15.92s` | **`0.0` / `12.50s`** | **`0.20 ms` preempt · `1.27×` wall** |
| **Moving Target (5.7 cm, 0 notice)** | Median Wall / Success | `19.39s` / `83.3%` | **`9.04s` / `94.4%`** | **`2.14×` median · `+11.1%` acc** |
| **Safety Hazard (1.5s Hand)** | Violation Steps / Safe-SR | `12.27` / `0.0%` | **`0.00` / `94.4%`** | **100% zero violations** |
| **Mid-Carry Grasp Slip (0 notice)** | Wasted Steps / Wall | `12.8` / `18.62s` | **`6.3` / `15.33s`** | **`-51%` waste · `1.21×` wall** |
| **OVERALL (90 Pairs / 180 Eps)** | **Safe-Success / Wall / TTFA** | **`77.8%` / `15.39s` / `0.902s`** | **`94.4%` / `12.32s` / `0.472s`** | **`+16.7%` · `1.25×` (`p=1.78e-11`) · TTFA `1.91×`** |

- **Telemetry**: KV Prefix Hit **`93.09%`**, Speculative SAM3 Prefetch Hit **`97.8%`**, Median Preempt Latency **`0.20 ms`**.
- **Stacking with `W4MLP-FP8Attn` (90 eps Seed 40)**: Harness saves `4.4×` more wall time than quantization alone (`3.98s` vs `0.90s`); stacking both achieves **`30/30 (100%)` Safe-Success**, **`1.41×–1.44×`** overall (`10.76–10.94s` vs `15.45s` BF16 Release), and **`2.48×`** (`8.66s`) on Moving Target (peak `309.1 tok/s`).

---

## 4. Environment Variables & CLI Flags

- `--duplex` on `pyrualean play`: enables PyRUA-Duplex full-duplex runtime.
- `PYRUALEAN_DUPLEX=1`: enables PyRUA-Duplex in XPolicyLab (`RoboDojo` / `RoboTwin`).
- `PYRUALEAN_DUPLEX_TRANSIT_CHUNK=3`: RoboDojo 5 Hz transit micro-chunk size (`1` disables chunking).
- `PYRUALEAN_DUPLEX_KV_HI=14` / `PYRUALEAN_DUPLEX_KV_LO=4`: hysteresis vision window bounds.
- `PYRUALEAN_DUPLEX_IMAGE_FORMAT=png` (or `jpeg`): lossless PNG default or JPEG-92 transport.
