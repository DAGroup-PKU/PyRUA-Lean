#!/usr/bin/env python3
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Paired official RoboDojo benchmark runner (PyRUA-Coder Release vs PyRUA-Duplex).

Builds a writable RoboDojo workspace outside read-only asset trees using
:func:`pyrualean.hosts.robodojo_client_root.lay_out`, installs both ``PyRUA_Lean_Release`` and
``PyRUA_Lean_Skydive`` adapters cleanly, and runs paired episodes under the exact official paper
protocol (``eval_seed=2``, ``episode_end=finish``, ``observation=rgbd``, ``action_type=joint``,
identical SGLang PyRUA-Coder-1.0 server and layouts).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROBODOJO_LAYOUT_SET = 2

DEFAULT_TASKS = [
    "general_pickup",
    "swap_T",
    "stack_blocks",
    "align_blocks",
    "solve_equation",
    "stack_bowls",
    "put_bottles_into_dustbin",
    "match_and_pick_from_conveyor",
    "cover_blocks",
    "fold_clothes_random",
]


def prepare_bench_root(
    bench_root: Path,
    source_root: Path,
    assets_root: Path,
    release_repo: Path,
    skydive_repo: Path,
) -> Path:
    """Create a clean writable RoboDojo workspace with Release and Skydive policy adapters."""
    from pyrualean.hosts.robodojo_client_root import lay_out

    os.environ["ROBODOJO_ASSETS_ROOT"] = str(assets_root)
    lay_out(
        bench_root,
        source_root,
        depth=False,  # client_root.py enables depth cleanly per episode as in official eval
        env_cfg_type="arx_x5",
        xpolicylab=source_root / "XPolicyLab",
        policy_dir=None,
    )
    # Ensure Assets symlink resolves even if assets_root is directly the Assets folder
    assets_link = bench_root / "Assets"
    if not assets_link.exists():
        target = assets_root / "Assets" if (assets_root / "Assets").is_dir() else assets_root
        assets_link.symlink_to(target.resolve(), target_is_directory=True)

    policies_dir = bench_root / "XPolicyLab" / "policy"
    policies_dir.mkdir(parents=True, exist_ok=True)
    skip = shutil.ignore_patterns("__pycache__", "*.pyc", "checkpoints")

    for policy_name, repo in (
        ("PyRUA_Lean_Release", release_repo),
        ("PyRUA_Lean_Skydive", skydive_repo),
    ):
        src_adapter = repo / "integrations" / "xpolicylab" / "PyRUA_Lean"
        dst_adapter = policies_dir / policy_name
        if dst_adapter.exists():
            shutil.rmtree(dst_adapter)
        shutil.copytree(src_adapter, dst_adapter, ignore=skip)
        # Update policy_name in deploy.yml to match directory name
        yml = dst_adapter / "deploy.yml"
        text = yml.read_text(encoding="utf-8")
        text = re.sub(r"^policy_name:.*$", f"policy_name: {policy_name}", text, flags=re.MULTILINE)
        yml.write_text(text, encoding="utf-8")

    return bench_root


def write_layouts_manifest(
    bench: Path, task: str, layouts: list[int], info: str, run_id: str, policy: str
) -> None:
    layouts_dir = bench / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / str(ROBODOJO_LAYOUT_SET)
    count = sum(1 for p in layouts_dir.glob(f"{task}_*.json") if p.stem[len(task) + 1 :].isdigit())
    wanted = set(layouts)
    for layout in layouts:
        if not 0 <= layout < count:
            raise ValueError(f"layout {layout} out of range for {task} (found {count} in {layouts_dir})")
    result_dir = (
        bench
        / "eval_result"
        / "RoboDojo"
        / task
        / policy
        / "arx_x5"
        / f"{ROBODOJO_LAYOUT_SET}_{info}"
    )
    result_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / f"_resume_{run_id}.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "save_dir": str(result_dir / run_id),
                "task_name": task,
                "policy_name": policy,
                "config_name": "arx_x5",
                "eval_seed": ROBODOJO_LAYOUT_SET,
                "additional_info": info,
                "success_nums": 0,
                "fail_nums": 0,
                "unstable_nums": 0,
                "total_score": 0.0,
                "completed_layout_ids": [],
                "abandoned_layout_ids": [i for i in range(count) if i not in wanted],
                "details": {},
                "restart_count": 0,
            },
            indent=1,
        )
        + "\n",
        encoding="utf-8",
    )


def run_task_batch(
    *,
    bench: Path,
    task: str,
    layouts: list[int],
    mode: str,
    out_dir: Path,
    base_url: str,
    model: str,
    gpu: str,
    release_repo: Path,
    skydive_repo: Path,
    conda_root: Path,
    conda_envs_path: Path,
    sam3_ckpt: Path,
    policy_env: str,
    eval_env: str,
    duplex_env: dict[str, str],
    api_protocol: str = "qwen",
    reasoning_effort: str = "",
    max_tokens: int = 0,
    episode_end: str = "evaluator",
) -> list[dict[str, Any]]:
    """Run all ``layouts`` of ``task`` in one Isaac Sim + ``sam3_local.shared`` process.

    Layout 0 warms ``sam3_local`` once; layouts 1..N-1 run back-to-back with warm SAM3 and
    zero Isaac Sim reboot overhead, identically for Release and PyRUA-Duplex!
    """
    from pyrualean.openai_runtime import estimate_api_cost_usd

    # RoboDojo launches the policy from another working directory. Resolve every shared
    # path in the caller before the subprocess can reinterpret a relative --out.
    bench = bench.resolve()
    out_dir = out_dir.resolve()
    sam3_ckpt = sam3_ckpt.resolve()
    conda_root, conda_envs_path = conda_root.resolve(), conda_envs_path.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    is_duplex = mode != "release"
    policy = "PyRUA_Lean_Skydive" if is_duplex else "PyRUA_Lean_Release"
    repo = (skydive_repo if is_duplex else release_repo).resolve()
    ckpt = model.replace("/", "_")
    info = f"ckpt_name={ckpt},action_type=joint"
    run_id = f"{mode}_{task}_batch_{int(time.time())}"
    write_layouts_manifest(bench, task, layouts, info, run_id, policy)

    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    is_local_url = any(h in base_url for h in ("127.0.0.1", "localhost", "::1"))
    if is_local_url:
        for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
            env.pop(k, None)
    env.update(
        {
            "CONDA_ENVS_PATH": str(conda_envs_path),
            "PATH": f"{conda_root}/condabin:{conda_root}/bin:" + env.get("PATH", ""),
            "PYRUALEAN_SRC": str(repo / "src"),
            "PYTHONPATH": str(repo / "src"),
            "PYRUALEAN_BASE_URL": base_url,
            "PYRUALEAN_MODEL": model,
            "PYRUALEAN_API_PROTOCOL": api_protocol,
            "PYRUALEAN_RESULT_DIR": str(out_dir / "episode"),
            "PYRUALEAN_EPISODE_END": episode_end,
            "PYRUALEAN_DUPLEX": "1" if is_duplex else "0",
            "SAM3_CHECKPOINT_PATH": str(sam3_ckpt),
            "ROBODOJO_RUN_ID": run_id,
            "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY", "local"),
            "TMPDIR": str(out_dir / "tmp"),
            "no_proxy": "127.0.0.1,localhost,::1",
            "NO_PROXY": "127.0.0.1,localhost,::1",
        }
    )
    if reasoning_effort:
        env["PYRUALEAN_REASONING_EFFORT"] = reasoning_effort
    if max_tokens and max_tokens > 0:
        env["PYRUALEAN_MAX_TOKENS"] = str(max_tokens)
    elif api_protocol == "openai_tools" and reasoning_effort in ("high", "xhigh"):
        env["PYRUALEAN_MAX_TOKENS"] = "16384"
    if is_duplex:
        env.update(duplex_env)
        if mode == "pyrua_duplex_verify":
            env["PYRUALEAN_FINISH_VERIFY"] = "1"
        elif mode in ("pyrua_duplex_s3", "pyrua_duplex_s3_la"):
            env["PYRUALEAN_DUPLEX_S3"] = "1"
            env["PYRUALEAN_FINISH_VERIFY"] = "1"
            if mode == "pyrua_duplex_s3_la":
                env["PYRUALEAN_DUPLEX_LOOKAHEAD"] = "1"
    (out_dir / "tmp").mkdir(parents=True, exist_ok=True)

    cmd = [
        "bash",
        "scripts/robodojo.sh",
        "eval",
        "--policy-dir",
        f"XPolicyLab/policy/{policy}",
        "--task",
        task,
        "--ckpt",
        ckpt,
        "--policy-env",
        policy_env,
        "--eval-env",
        eval_env,
        "--env-cfg",
        "arx_x5",
        "--action-type",
        "joint",
        "--seed",
        str(ROBODOJO_LAYOUT_SET),
        "--policy-gpu",
        str(gpu),
        "--env-gpu",
        str(gpu),
        "--eval-num",
        str(len(layouts)),
    ]

    t0 = time.perf_counter()
    log_path = out_dir / "robodojo.log"
    with log_path.open("wb") as logf:
        proc = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, cwd=str(bench))
    batch_wall = time.perf_counter() - t0

    official_path = (
        bench
        / "eval_result"
        / "RoboDojo"
        / task
        / policy
        / "arx_x5"
        / f"{ROBODOJO_LAYOUT_SET}_{info}"
        / run_id
        / "_result.json"
    )
    details = (
        (json.loads(official_path.read_text(encoding="utf-8")).get("details") or {})
        if official_path.is_file()
        else {}
    )

    # Index episode result.json files by layout id
    by_layout: dict[int, Path] = {}
    ep_root = out_dir / "episode"
    if ep_root.is_dir():
        for rp in sorted(ep_root.glob("*/result.json")):
            m = re.match(rf"^{re.escape(task)}_l(\d+)_s\d+-", rp.parent.name)
            if m:
                by_layout[int(m.group(1))] = rp

    # Identify exact execution order (oldest mtime was cold SAM3 layout, rest were warm SAM3)
    order = sorted(by_layout.keys(), key=lambda lid: by_layout[lid].stat().st_mtime)
    first_executed = order[0] if order else (layouts[0] if layouts else -1)

    batch_rows: list[dict[str, Any]] = []
    for layout in layouts:
        verdict = details.get(str(layout)) or {}
        rp = by_layout.get(layout)
        if rp is None:
            batch_rows.append(
                {
                    "task": task,
                    "layout": layout,
                    "tag": f"{task}_l{layout}",
                    "mode": mode,
                    "warm_sam3": layout != first_executed,
                    "status": "no_result",
                    "rc": proc.returncode,
                    "policy_wall_s": 0.0,
                    "wall_s": round(batch_wall / max(1, len(layouts)), 2),
                    "calls": 0,
                    "env_steps": 0,
                    "solved_within_budget": False,
                    "finish_success": False,
                    "robodojo_success": bool(verdict.get("success", False)),
                    "robodojo_score": verdict.get("score", 0.0),
                    "skydive": None,
                }
            )
            continue

        res = json.loads(rp.read_text(encoding="utf-8"))
        ending = res.get("ending") or {}
        gen = res.get("generation") or {}
        sk = gen.get("skydive") or {}
        turns_list = res.get("turns") or []
        turn1_s = float(turns_list[0].get("elapsed_s") or 0.0) if turns_list else 0.0
        post_turn1_tool_s = round(sum(float(t.get("elapsed_s") or 0.0) for t in turns_list[1:]), 2)
        batch_rows.append(
            {
                "task": task,
                "layout": layout,
                "tag": f"{task}_l{layout}",
                "mode": mode,
                "warm_sam3": layout != first_executed,
                "status": res.get("status"),
                "solved_within_budget": bool(ending.get("solved_within_budget")),
                "finish_success": bool(ending.get("success")),
                "robodojo_success": bool(verdict.get("success")) if verdict else bool(ending.get("success")),
                "robodojo_score": verdict.get("score"),
                "first_solved_step": ending.get("first_solved_step"),
                "finish_status": ending.get("finish_status"),
                "calls": res.get("tool_turns"),
                "env_steps": res.get("env_steps"),
                "policy_wall_s": round(float(res.get("policy_wall_s") or 0.0), 2),
                "turn1_tool_s": round(turn1_s, 2),
                "post_turn1_tool_s": post_turn1_tool_s,
                "wall_s": round(batch_wall / max(1, len(layouts)), 2),
                "batch_wall_s": round(batch_wall, 2),
                "input_tokens": gen.get("input_tokens"),
                "cached_input_tokens": gen.get("cached_input_tokens"),
                "output_tokens": gen.get("output_tokens"),
                "reasoning_output_tokens": gen.get("reasoning_output_tokens"),
                "est_cost_usd": estimate_api_cost_usd(
                    model,
                    input_tokens=int(gen.get("input_tokens") or 0),
                    cached_input_tokens=int(gen.get("cached_input_tokens") or 0),
                    output_tokens=int(gen.get("output_tokens") or 0),
                ),
                "errors": list(gen.get("errors") or []),
                "warnings": list(gen.get("warnings") or []),
                "requests": gen.get("requests"),
                "skydive": {
                    k: sk.get(k)
                    for k in (
                        "episode_ttfa_s",
                        "ttft_s_median",
                        "turn_ttfa_s_median",
                        "overlap_saved_s_sum",
                        "prefetch_issued",
                        "prefetch_hits",
                        "sam3_cache_hits",
                        "kv_cache_hit_ratio",
                        "kv_compactions",
                        "chunks_dispatched",
                        "avg_chunk_size",
                        "reflex_counts",
                    )
                }
                if sk
                else None,
            }
        )
    return batch_rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)
    out: dict[str, Any] = {}
    for mode, rs in sorted(by_mode.items()):
        n = len(rs)
        bud = sum(1 for r in rs if r.get("solved_within_budget"))
        fin = sum(1 for r in rs if r.get("finish_success"))
        rsucc = sum(1 for r in rs if r.get("robodojo_success"))
        pws = [r["policy_wall_s"] for r in rs if r.get("policy_wall_s")]
        warm_pws = [r["policy_wall_s"] for r in rs if r.get("warm_sam3") and r.get("policy_wall_s")]
        ws = [r["wall_s"] for r in rs if r.get("wall_s")]
        calls = [r["calls"] for r in rs if r.get("calls") is not None]
        steps = [r["env_steps"] for r in rs if r.get("env_steps") is not None]
        costs = [r["est_cost_usd"] for r in rs if r.get("est_cost_usd") is not None]
        err_eps = sum(1 for r in rs if r.get("errors") or r.get("status") in ("no_result", "planner_error", "error"))
        out[mode] = {
            "n": n,
            "solved_within_budget": bud,
            "solved_within_budget_rate": round(bud / n, 4) if n else 0.0,
            "finish_success": fin,
            "finish_success_rate": round(fin / n, 4) if n else 0.0,
            "robodojo_success": rsucc,
            "robodojo_success_rate": round(rsucc / n, 4) if n else 0.0,
            "policy_wall_s_mean": round(statistics.mean(pws), 2) if pws else None,
            "policy_wall_s_median": round(statistics.median(pws), 2) if pws else None,
            "warm_policy_wall_s_n": len(warm_pws),
            "warm_policy_wall_s_mean": round(statistics.mean(warm_pws), 2) if warm_pws else None,
            "warm_policy_wall_s_median": round(statistics.median(warm_pws), 2) if warm_pws else None,
            "total_wall_s_mean": round(statistics.mean(ws), 2) if ws else None,
            "calls_mean": round(statistics.mean(calls), 2) if calls else None,
            "steps_mean": round(statistics.mean(steps), 1) if steps else None,
            "error_episodes": err_eps,
            "input_tokens_sum": sum(int(r.get("input_tokens") or 0) for r in rs),
            "cached_tokens_sum": sum(int(r.get("cached_input_tokens") or 0) for r in rs),
            "output_tokens_sum": sum(int(r.get("output_tokens") or 0) for r in rs),
            "reasoning_tokens_sum": sum(int(r.get("reasoning_output_tokens") or 0) for r in rs),
            "est_cost_usd_sum": round(sum(costs), 4) if costs else None,
            "est_cost_usd_mean": round(statistics.mean(costs), 4) if costs else None,
        }
    return out


def main() -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Paired official RoboDojo benchmark runner")
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--layouts", default="0,1,2", help="Use 0 through 9 for the ten-layout evaluation.")
    parser.add_argument("--modes", default="release,skydive_duplex")
    parser.add_argument("--base-url", default=os.environ.get("PYRUALEAN_BASE_URL", "http://127.0.0.1:30000/v1"))
    parser.add_argument("--model", default="PyRUA-Coder-1.0")
    parser.add_argument(
        "--api-protocol",
        choices=("qwen", "openai_tools"),
        default=os.environ.get("PYRUALEAN_API_PROTOCOL", "qwen"),
    )
    parser.add_argument(
        "--reasoning-effort",
        default=os.environ.get("PYRUALEAN_REASONING_EFFORT", ""),
    )
    parser.add_argument("--max-tokens", type=int, default=0)
    parser.add_argument(
        "--episode-end",
        choices=("evaluator", "finish"),
        default=os.environ.get("PYRUALEAN_EPISODE_END", "finish"),
    )
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--bench-root", default=os.environ.get("ROBODOJO_BENCH_ROOT", "./runs/robodojo_bench"))
    parser.add_argument(
        "--source-root",
        default=os.environ.get("ROBODOJO_SOURCE_ROOT", ""),
        help="Path to the official RoboDojo repository (or set ROBODOJO_SOURCE_ROOT).",
    )
    parser.add_argument(
        "--assets-root",
        default=os.environ.get("ROBODOJO_ASSETS_ROOT", ""),
        help="Path to RoboDojo assets directory (or set ROBODOJO_ASSETS_ROOT).",
    )
    parser.add_argument(
        "--release-repo",
        default=os.environ.get("PYRUA_RELEASE_REPO", str(repo_root)),
        help="Path to baseline PyRUA-Coder release checkout (defaults to current repo).",
    )
    parser.add_argument(
        "--skydive-repo",
        default=str(repo_root),
        help="Path to PyRUA-Duplex repository (defaults to current repo).",
    )
    parser.add_argument("--conda-root", default=os.environ.get("CONDA_ROOT", os.path.expanduser("~/miniconda3")))
    parser.add_argument("--conda-envs", default=os.environ.get("CONDA_ENVS_DIR", os.path.expanduser("~/miniconda3/envs")))
    parser.add_argument(
        "--sam3-ckpt",
        default=os.environ.get("SAM3_CKPT") or os.environ.get("SAM3_CHECKPOINT_PATH", ""),
        help="Path to SAM3 checkpoint sam3.pt (or set SAM3_CKPT).",
    )
    parser.add_argument("--policy-env", default=os.environ.get("PYRUA_ROBODOJO_POLICY_ENV", "pyrua-policy"))
    parser.add_argument("--eval-env", default=os.environ.get("PYRUA_ROBODOJO_SIM_ENV", "pyrua-sim"))
    parser.add_argument("--transit-chunk", default="16")
    parser.add_argument("--lazy-vision", default="1")
    parser.add_argument("--kv-hi", default="")
    parser.add_argument("--kv-lo", default="")
    parser.add_argument("--image-format", default="png")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    if not args.source_root:
        parser.error("Set --source-root or source pyrua-robodojo.env first.")
    source_root = Path(args.source_root).expanduser().resolve()
    if not (source_root / "scripts" / "robodojo.sh").is_file():
        parser.error("--source-root must point to an installed RoboDojo checkout.")
    assets_root = Path(args.assets_root or source_root).expanduser().resolve()
    if not ((assets_root / "Assets" / "Eval_Layout").is_dir() or (assets_root / "Eval_Layout").is_dir()):
        parser.error("Set --assets-root to the RoboDojo Assets directory or its parent.")
    ckpt = (
        Path(args.sam3_ckpt).expanduser()
        if args.sam3_ckpt
        else source_root / "XPolicyLab/policy/PyRUA_Lean/checkpoints/sam3.pt"
    )
    if not ckpt.is_file():
        parser.error("Set --sam3-ckpt or SAM3_CHECKPOINT_PATH to the SAM3 checkpoint.")
    if Path(args.bench_root).expanduser().resolve() == source_root:
        parser.error("--bench-root must be separate from the RoboDojo source checkout.")
    out_root = Path(args.out).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    bench = prepare_bench_root(
        Path(args.bench_root).expanduser().resolve(),
        source_root,
        assets_root,
        Path(args.release_repo),
        Path(args.skydive_repo),
    )

    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    layouts = [int(x.strip()) for x in args.layouts.split(",") if x.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    duplex_env = {
        "PYRUALEAN_TRANSIT_CHUNK": str(args.transit_chunk),
        "PYRUALEAN_LAZY_VISION": str(args.lazy_vision),
        "PYRUALEAN_IMAGE_FORMAT": str(args.image_format),
    }
    if str(args.kv_hi).strip():
        duplex_env["PYRUALEAN_KV_VISION_HI"] = str(args.kv_hi).strip()
    if str(args.kv_lo).strip():
        duplex_env["PYRUALEAN_KV_VISION_LO"] = str(args.kv_lo).strip()

    rows_path = out_root / "rows.jsonl"
    existing: set[tuple[str, str]] = set()
    rows: list[dict[str, Any]] = []
    if rows_path.is_file():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                # Keep the append-only log, but retry missing outputs and count each pair once.
                key = (r["tag"], r["mode"])
                if r.get("status") == "no_result" or key in existing:
                    continue
                rows.append(r)
                existing.add(key)

    print(
        f"RoboDojo-Bench (batched): {len(tasks)} tasks x {len(layouts)} layouts x {len(modes)} modes "
        f"= {len(tasks) * len(layouts) * len(modes)} episodes (done: {len(existing)})",
        flush=True,
    )

    for idx, task in enumerate(tasks, 1):
        for mode in modes:
            todo_layouts = [l for l in layouts if (f"{task}_l{l}", mode) not in existing]
            if not todo_layouts:
                continue
            print(
                f"[{idx}/{len(tasks)}] {task} layouts={todo_layouts} | mode={mode} ...",
                flush=True,
            )
            batch_rows = run_task_batch(
                bench=bench,
                task=task,
                layouts=todo_layouts,
                mode=mode,
                out_dir=out_root / task / mode,
                base_url=args.base_url,
                model=args.model,
                gpu=args.gpu,
                release_repo=Path(args.release_repo),
                skydive_repo=Path(args.skydive_repo),
                conda_root=Path(args.conda_root),
                conda_envs_path=Path(args.conda_envs),
                sam3_ckpt=ckpt,
                policy_env=args.policy_env,
                eval_env=args.eval_env,
                duplex_env=duplex_env,
                api_protocol=args.api_protocol,
                reasoning_effort=args.reasoning_effort,
                max_tokens=args.max_tokens,
                episode_end=args.episode_end,
            )
            for row in batch_rows:
                rows.append(row)
                existing.add((row["tag"], row["mode"]))
                with rows_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                warm_tag = "WARM" if row.get("warm_sam3") else "cold"
                print(
                    f"  -> {row['tag']} ({warm_tag}): bud={row['solved_within_budget']} "
                    f"fin={row['finish_success']} policy_wall={row['policy_wall_s']}s "
                    f"calls={row['calls']} steps={row['env_steps']} status={row['status']}",
                    flush=True,
                )
            # Save rolling summary after every batch!
            (out_root / "summary.json").write_text(
                json.dumps(summarize(rows), indent=2) + "\n", encoding="utf-8"
            )

    summary = summarize(rows)
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== ROBODOJO SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    if any(r.get("status") == "no_result" for r in rows):
        print("Missing policy results. Check robodojo.log and resume with the same --out.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
