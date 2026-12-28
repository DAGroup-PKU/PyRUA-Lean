#!/usr/bin/env python3
# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Run one benchmark of the paper's evaluation against a served model: every cell of its protocol.

    pyrualean coder eval --bench libero --out runs/libero \\
        --base-url https://pyrua-coder-api.pku-dagroup.com/v1 --api-key-env PYRUA_CODER_API_KEY \\
        --sam3 127.0.0.1:8455 --slots "0:8"

Benchmarks and their protocols (``src/pyrualean/coder/evaluation/protocols/<bench>.tsv``, one cell
a line):

    libero      LIBERO, 4 suites x 10 tasks x seeds 40 41 43 44 46        200 episodes
    libero_pro  LIBERO-PRO, 16 perturbed suites x 10 tasks x seeds 0-4     800 episodes
    robotwin    RoboTwin 2.0, 50 tasks x 5 seeds (245 the expert can solve) 245 episodes
    robolab     RoboLab-120, 120 tasks x seeds 0 1                          240 episodes
    robodojo    RoboDojo, 54 tasks x layouts 0-4 of layout set 2            270 episodes

Every cell is one process (``python -m pyrualean.coder.play`` with the simulator's interpreter;
RoboDojo:
its own ``scripts/robodojo.sh eval`` with this repository's XPolicyLab policy).  Cells are claimed
atomically (``<out>/claims``), so several runners on one or more machines can share an output
directory, and a stopped run resumes where it was.  A cell whose run failed before the model was
asked anything (the simulator did not boot, the client exited) is retried up to ``--attempts``
times; a completed episode is never re-run.  ``<out>/rows.jsonl`` gets one line per cell;
``pyrualean coder summarize`` turns it into the paper's numbers.

Against the PyRUA-Coder API every reply carries the server's own timing (``pyrua_timing``): the line
printed for a cell gives the model's time per reply, the time in the server's line and the rest of
the wait, which is the network (the request carries the episode's images, often several MB).  While
your requests wait in the server's line, the runner says so.  A used-up account quota stops the run.

``--slots "0:8 1:8"`` runs 8 cells at a time on GPU 0 and 8 on GPU 1 (the simulators' GPUs; the
model is served elsewhere).  ``--base-url`` and ``--sam3`` take comma-separated lists, assigned
to the slots round robin.  ``--python`` is the simulator's interpreter (default: this one), with
this library installed in it.  Environment variables a simulator needs (``ROBOTWIN_SOURCE_ROOT``,
``ROBODOJO_SOURCE_ROOT`` ...) are read from the environment this script runs in: source the
simulator's env file of ``install/coder/`` first.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from .. import provider

HERE = Path(__file__).resolve().parent
BENCHES = ("libero", "libero_pro", "robotwin", "robolab", "robodojo")
#: The wall-clock ceiling of an episode (seconds): far above an episode's length, so the speed of
#: the server decides nothing (the prompt does not state it).  The paper's evaluation had the same,
#: except 7200 s on RoboTwin, which none of its episodes reached (the longest took 6647 s).
BUDGET_S = {
    "libero": 43200,
    "libero_pro": 43200,
    "robotwin": 43200,
    "robolab": 43200,
    "robodojo": 43200,
}
#: RoboDojo's layout set of the protocol (layouts 0-4 of each task).
ROBODOJO_LAYOUT_SET = 2
#: Free GPU memory (MiB) a slot waits for before it starts an Isaac Sim cell.
MIN_FREE_MB = {"robolab": 20000, "robodojo": 25000}
#: Statuses of a run that never reached the model: the cell is tried again.
INFRA = ("boot_error", "runner_error", "no_result")


def cells(bench: str) -> list[dict[str, Any]]:
    out = []
    for line in (HERE / "protocols" / f"{bench}.tsv").read_text().splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if bench in ("libero", "libero_pro"):
            suite, task, seed = parts[0], int(parts[1]), int(parts[2])
            out.append(
                {"suite": suite, "task": task, "seed": seed, "tag": f"{suite}_t{task}_s{seed}"}
            )
        elif bench == "robotwin":
            out.append(
                {"task": parts[0], "seed": int(parts[1]), "tag": f"{parts[0]}_s{int(parts[1])}"}
            )
        elif bench == "robolab":
            out.append(
                {"task": parts[0], "seed": int(parts[1]), "tag": f"{parts[0]}.s{int(parts[1])}"}
            )
        else:
            out.append(
                {"task": parts[0], "layout": int(parts[1]), "tag": f"{parts[0]}_l{int(parts[1])}"}
            )
    return out


def free_mb(gpu: str) -> int:
    try:
        text = subprocess.run(
            [
                "nvidia-smi",
                f"--id={gpu}",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        return int(text.strip().splitlines()[0])
    except Exception:  # noqa: BLE001 - no reading: do not wait
        return 10**9


def play_cmd(
    args: argparse.Namespace, cell: dict[str, Any], out: Path, url: str, sam3: str, gpu: str
) -> list[str]:
    cmd = [
        args.python,
        "-m",
        "pyrualean.coder.play",
        "--out",
        str(out),
        "--model",
        args.model,
        "--base-url",
        url,
        "--wire-format",
        args.wire_format,
        "--budget-s",
        str(BUDGET_S[args.bench]),
    ]
    if args.api_key_env:
        cmd += ["--api-key-env", args.api_key_env]
    if args.bench in ("libero", "libero_pro"):
        cmd += [
            "--robot",
            "libero_xpl",
            "--suite",
            cell["suite"],
            "--task",
            str(cell["task"]),
            "--seed",
            str(cell["seed"]),
            "--sam3-endpoint",
            sam3,
        ]
    elif args.bench == "robotwin":
        # the host hands this GPU to RoboTwin's client as CUDA_VISIBLE_DEVICES: a physical index
        cmd += [
            "--robot",
            "robotwin_xpl",
            "--suite",
            "demo_randomized",
            "--task",
            cell["task"],
            "--seed",
            str(cell["seed"]),
            "--sam3-endpoint",
            sam3,
            "--cuda-device",
            gpu,
        ]
    elif args.bench == "robolab":
        cmd += [
            "--robot",
            "robolab_xpl",
            "--task",
            cell["task"],
            "--seed",
            str(cell["seed"]),
            "--sam3-endpoint",
            sam3,
            "--exit-hard",
        ]
    return cmd


def seconds(value: float | None) -> str:
    """0 s, 0.48 s, 12.3 s."""

    if value is None:
        return "?"
    if value < 0.005:
        return "0 s"
    return f"{value:.2f} s" if value < 10 else f"{value:.1f} s"


def api_line(row: dict[str, Any]) -> str:
    """Per reply: the model's time, the time in the server's line and the network, when timed."""

    api = row.get("api") or {}
    replies = api.get("replies") or 0
    if not replies:
        return ""
    per = {
        key: (api[key] / replies if api.get(key) is not None else None)
        for key in ("inference_s", "queue_s", "network_s")
    }
    return (
        f" | per reply: model {seconds(per['inference_s'])}, queue {seconds(per['queue_s'])}, "
        f"network {seconds(per['network_s'])} ({replies} replies)"
    )


def row_from_result(
    args: argparse.Namespace, cell: dict[str, Any], result: dict[str, Any], wall: float
) -> dict[str, Any]:
    ending = result.get("ending") or {}
    gen = result.get("generation") or {}
    return {
        "bench": args.bench,
        "tag": cell["tag"],
        "cell": {k: v for k, v in cell.items() if k != "tag"},
        "status": result.get("status"),
        # the paper's success: the benchmark's check held after some native action within the budget
        "solved_within_budget": bool(ending.get("solved_within_budget")),
        # the finish protocol's success: finish("success") with the check holding then
        "finish_success": bool(ending.get("success")),
        "first_solved_step": ending.get("first_solved_step"),
        "finish_status": ending.get("finish_status"),
        "ended_by": ending.get("ended_by"),
        "calls": result.get("tool_turns"),
        "env_steps": result.get("env_steps"),
        "input_tokens": gen.get("input_tokens"),
        "output_tokens": gen.get("output_tokens"),
        "requests": gen.get("requests"),
        "policy_wall_s": result.get("policy_wall_s"),
        "wall_s": round(wall, 1),
        "error": result.get("error"),
        "model": args.model,
        # the server's own timing of the replies (the PyRUA-Coder API), summed over the episode
        "api": gen.get("api_timing"),
        "quota_exhausted": any("insufficient_quota" in str(e) for e in gen.get("errors") or []),
    }


def run_play(
    args: argparse.Namespace, cell: dict[str, Any], out: Path, url: str, sam3: str, gpu: str
) -> dict[str, Any]:
    env = dict(os.environ)
    if (
        args.bench != "robotwin"
    ):  # RoboTwin's host starts its client on the GPU it is given (play_cmd)
        env["CUDA_VISIBLE_DEVICES"] = gpu
    if args.bench in ("libero", "libero_pro", "robotwin"):
        # one BLAS / OpenMP thread per episode process, as in the paper's runs (many run at once)
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["no_proxy"] = env["NO_PROXY"] = ",".join(
        filter(None, [env.get("no_proxy", ""), "127.0.0.1", "localhost", "::1"])
    )
    cmd = play_cmd(args, cell, out, url, sam3, gpu)
    started = time.time()
    with open(f"{out}.log", "ab") as log:
        proc = subprocess.run(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(out.parent)
        )
    result_path = out / "result.json"
    if not result_path.is_file():
        return {
            "bench": args.bench,
            "tag": cell["tag"],
            "status": "no_result",
            "rc": proc.returncode,
            "wall_s": round(time.time() - started, 1),
        }
    return row_from_result(args, cell, json.loads(result_path.read_text()), time.time() - started)


def robodojo_manifest(
    bench: Path, task: str, layout: int, info: str, run_id: str, policy: str
) -> None:
    """RoboDojo's resume manifest that leaves every layout of the task but ``layout`` out: its
    client takes layouts from the front and skips the abandoned ones, so it runs exactly one."""

    layouts = bench / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5" / str(ROBODOJO_LAYOUT_SET)
    count = sum(1 for p in layouts.glob(f"{task}_*.json") if p.stem[len(task) + 1 :].isdigit())
    if not 0 <= layout < count:
        raise ValueError(f"layout {layout} of {task}: {layouts} holds {count}")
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
                "abandoned_layout_ids": [i for i in range(count) if i != layout],
                "details": {},
                "restart_count": 0,
            },
            indent=1,
        )
        + "\n"
    )


def run_robodojo(
    args: argparse.Namespace, cell: dict[str, Any], out: Path, url: str, sam3: str, gpu: str
) -> dict[str, Any]:
    bench = Path(os.environ["ROBODOJO_SOURCE_ROOT"]).resolve()
    policy = args.robodojo_policy
    ckpt = args.model.replace("/", "_")
    info = f"ckpt_name={ckpt},action_type=joint"
    run_id = f"{Path(args.out).name}_{cell['tag']}_{int(time.time())}"
    robodojo_manifest(bench, cell["task"], cell["layout"], info, run_id, policy)
    env = dict(os.environ)
    env.pop("CUDA_VISIBLE_DEVICES", None)
    env.update(
        PYRUALEAN_BASE_URL=url,
        PYRUALEAN_MODEL=args.model,
        PYRUALEAN_RESULT_DIR=str(out / "episode"),
        ROBODOJO_RUN_ID=run_id,
        PYRUALEAN_API_KEY_ENV=args.api_key_env or "",
        PYRUA_CODER_WIRE_FORMAT=args.wire_format,
    )
    env["no_proxy"] = env["NO_PROXY"] = ",".join(
        filter(None, [env.get("no_proxy", ""), "127.0.0.1", "localhost", "::1"])
    )
    cmd = [
        "bash",
        "scripts/robodojo.sh",
        "eval",
        "--policy-dir",
        f"XPolicyLab/policy/{policy}",
        "--task",
        cell["task"],
        "--ckpt",
        ckpt,
        "--policy-env",
        args.robodojo_policy_env,
        "--eval-env",
        args.robodojo_eval_env,
        "--env-cfg",
        "arx_x5",
        "--action-type",
        "joint",
        "--seed",
        str(ROBODOJO_LAYOUT_SET),
        "--policy-gpu",
        gpu,
        "--env-gpu",
        gpu,
        "--eval-num",
        "1",
    ]
    started = time.time()
    with open(f"{out}.log", "ab") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(bench))
    official = (
        bench
        / "eval_result"
        / "RoboDojo"
        / cell["task"]
        / policy
        / "arx_x5"
        / f"{ROBODOJO_LAYOUT_SET}_{info}"
        / run_id
        / "_result.json"
    )
    ours = sorted((out / "episode").glob("*/result.json"))
    details = (json.loads(official.read_text()).get("details") or {}) if official.is_file() else {}
    if not details or not ours:
        return {
            "bench": args.bench,
            "tag": cell["tag"],
            "status": "no_result",
            "rc": proc.returncode,
            "wall_s": round(time.time() - started, 1),
        }
    row = row_from_result(args, cell, json.loads(ours[0].read_text()), time.time() - started)
    verdict = next(iter(details.values()))
    row["robodojo_success"] = bool(verdict.get("success"))
    row["robodojo_score"] = verdict.get("score")
    return row


def worker(
    args: argparse.Namespace,
    todo: list[dict[str, Any]],
    gpu: str,
    url: str,
    sam3: str,
    lock: threading.Lock,
    failed: threading.Event,
) -> None:
    out_root = Path(args.out)
    for cell in todo:
        if (out_root / "STOP").exists():
            return
        done = out_root / "done" / cell["tag"]
        if done.exists():
            continue
        try:
            (out_root / "claims" / cell["tag"]).mkdir()
        except FileExistsError:
            continue
        if args.bench in MIN_FREE_MB:
            while free_mb(gpu) < MIN_FREE_MB[args.bench]:
                if (out_root / "STOP").exists():
                    (out_root / "claims" / cell["tag"]).rmdir()
                    return
                time.sleep(15)
        row: dict[str, Any] = {}
        for attempt in range(1, args.attempts + 1):
            out = out_root / "ep" / cell["tag"]
            if out.exists():
                # Retain diagnostics from failures and interrupted runs.
                out.rename(out.with_name(f"{out.name}.previous-{time.time_ns()}"))
            out.mkdir(parents=True)
            try:
                runner = run_robodojo if args.bench == "robodojo" else run_play
                row = runner(args, cell, out, url, sam3, gpu)
            except Exception as exc:  # noqa: BLE001 - recorded, then retried
                row = {
                    "bench": args.bench,
                    "tag": cell["tag"],
                    "status": "runner_error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            row["attempt"] = attempt
            if row.get("status") not in INFRA or row.get("quota_exhausted"):
                break
            if attempt < args.attempts:
                time.sleep(10)
        with lock:
            with open(out_root / "rows.jsonl", "a") as fh:
                fh.write(json.dumps(row) + "\n")
            if row.get("status") in (*INFRA, "planner_error", "error") or row.get(
                "quota_exhausted"
            ):
                failed.set()
            else:
                done.touch()
        print(
            f"{time.strftime('%H:%M:%S')} {cell['tag']}: {row.get('status')} "
            f"solved={row.get('solved_within_budget')} "
            f"finish={row.get('finish_success')}{api_line(row)}",
            flush=True,
        )
        if row.get("quota_exhausted"):
            with lock:
                if not (out_root / "STOP").exists():
                    (out_root / "STOP").write_text("the API account's quota is used up\n")
                    print(
                        f"{time.strftime('%H:%M:%S')} the API account's "
                        "quota is used up: no new cells start; "
                        "the cells that ran are kept, and the run resumes from here once the "
                        "quota is raised "
                        "(delete <out>/STOP first)",
                        flush=True,
                    )
            return


def watch_queue(args: argparse.Namespace, stop: threading.Event, every_s: float = 15.0) -> None:
    """Say when this account's requests wait in the API's line (the PyRUA-Coder API answers
    ``GET <base-url>/queue``; for a server that does not, this stops at its first answer)."""

    import urllib.error
    import urllib.request

    key = os.environ.get(args.api_key_env) if args.api_key_env else None
    url = args.base_url.split(",")[0].rstrip("/") + "/queue"
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    said = 0.0
    while not stop.wait(every_s):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=10
            ) as response:  # noqa: S310
                status = json.loads(response.read())
        except urllib.error.HTTPError:
            return  # no such endpoint on this server, or not readable with this key
        except Exception:  # noqa: BLE001 - a missed look is retried at the next one
            continue
        you = status.get("you") if isinstance(status, dict) else None
        waiting = (you or {}).get("waiting") or 0
        if not waiting or time.time() - said < 2 * every_s:
            continue
        said = time.time()
        eta = you.get("eta_s")
        model = (status.get("recent") or {}).get("inference_s_p50")
        print(
            f"{time.strftime('%H:%M:%S')} API busy: {waiting} "
            "of your requests are waiting in the server's line, "
            f"{you.get('ahead') or 0} ahead of them"
            + (f", about {seconds(eta)} to go" if isinstance(eta, (int, float)) else "")
            + (
                f"; once a request starts the model takes about {seconds(model)}"
                if isinstance(model, (int, float))
                else ""
            ),
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="pyrualean coder eval",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--bench", choices=BENCHES, required=True)
    parser.add_argument("--out", help="the run's directory (resumable)")
    provider.add_arguments(parser, multiple=True)
    parser.add_argument(
        "--sam3",
        default=os.environ.get("PYRUALEAN_SAM3_ENDPOINT", ""),
        help=(
            "SAM3 service(s) host:port, comma-separated (not used by robodojo, which loads its own)"
        ),
    )
    parser.add_argument(
        "--slots", default="0:8", help='"gpu:count ..." cells at a time per simulator GPU'
    )
    parser.add_argument("--python", default=sys.executable, help="the simulator's interpreter")
    parser.add_argument(
        "--attempts",
        type=int,
        default=3,
        help="tries of a cell that fails before the model is asked",
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="only the first N cells of the protocol"
    )
    parser.add_argument(
        "--reclaim",
        action="store_true",
        help=(
            "release the claims of cells that never finished "
            "(only when no other runner shares --out)"
        ),
    )
    parser.add_argument(
        "--every", type=int, default=1, help="every N-th cell of the protocol (a spread subset)"
    )
    parser.add_argument(
        "--robodojo-policy",
        default="PyRUA_Lean",
        help="the policy's directory in XPolicyLab/policy",
    )
    parser.add_argument(
        "--robodojo-policy-env",
        default=os.environ.get("PYRUA_ROBODOJO_POLICY_ENV", "pyrua-policy"),
        help="conda env of the policy server",
    )
    parser.add_argument(
        "--robodojo-eval-env",
        default=os.environ.get("PYRUA_ROBODOJO_SIM_ENV", "pyrua-sim"),
        help="conda env of RoboDojo's simulator",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the selected cells as JSON without a server, simulator or writes",
    )
    args = parser.parse_args(argv)
    if args.every < 1 or args.attempts < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--every, --limit and --attempts must be positive")
    todo = cells(args.bench)[:: args.every][: args.limit]
    if args.dry_run:
        print(json.dumps({"bench": args.bench, "count": len(todo), "cells": todo}))
        return 0
    if not args.out:
        parser.error("--out is required for evaluation")
    urls = provider.resolve(parser, args, multiple=True)
    slots = []
    for spec in args.slots.split():
        gpu, _, count = spec.partition(":")
        if not gpu or not count.isdecimal() or int(count) < 1:
            parser.error("--slots expects space-separated gpu:count pairs with positive counts")
        slots.extend([gpu] * int(count))
    if not slots:
        parser.error("--slots needs at least one worker")
    # episodes run in their own working directory: hand them absolute paths
    args.out = str(Path(args.out).resolve())
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)
    metadata = out_root / "run.json"
    if not metadata.exists():
        if (
            any((out_root / name).exists() for name in ("rows.jsonl", "claims", "done", "ep"))
            and not metadata.exists()
        ):
            parser.error("cannot resume existing results without run.json")
        # A runner may join while another is starting. Publish one complete record
        # before creating subdirectories and validate the winning configuration.
        record = {**vars(args), "cells": len(todo), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        with tempfile.NamedTemporaryFile(mode="w", dir=out_root) as tmp:
            json.dump(record, tmp, indent=1)
            tmp.flush()
            try:
                os.link(tmp.name, metadata)
            except FileExistsError:
                pass
    previous = json.loads(metadata.read_text())
    if any(
        previous.get(k) != getattr(args, k)
        for k in ("bench", "model", "every", "limit", "wire_format", "base_url")
    ):
        parser.error(
            "use a new --out when changing the benchmark, model, endpoint or cell selection"
        )
    if args.bench == "robodojo" and previous.get("robodojo_policy") != args.robodojo_policy:
        parser.error("use a new --out when --robodojo-policy differs or is missing from run.json")
    for sub in ("claims", "done", "ep"):
        (out_root / sub).mkdir(parents=True, exist_ok=True)
    if args.reclaim:
        for cell in todo:
            claim = out_root / "claims" / cell["tag"]
            if claim.exists() and not (out_root / "done" / claim.name).exists():
                claim.rmdir()
    sams = [s for s in args.sam3.split(",") if s] or [""]
    lock = threading.Lock()
    threads = []
    stop_watch = threading.Event()
    if urls[0] == provider.HOSTED:
        threading.Thread(target=watch_queue, args=(args, stop_watch), daemon=True).start()
    failed = threading.Event()

    def run_slot(gpu: str, url: str, sam: str) -> None:
        try:
            worker(args, todo, gpu, url, sam, lock, failed)
        except Exception as exc:
            failed.set()
            print(f"Evaluation worker stopped ({exc})", file=sys.stderr)

    slots = slots[: len(todo)]
    for index, gpu in enumerate(slots):
        if (out_root / "STOP").exists():
            break
        thread = threading.Thread(
            target=run_slot,
            args=(gpu, urls[index % len(urls)], sams[index % len(sams)]),
            daemon=True,
        )
        thread.start()
        threads.append(thread)
        if index + 1 < len(slots):
            time.sleep(2 if args.bench not in MIN_FREE_MB else 10)
    for thread in threads:
        thread.join()
    stop_watch.set()
    completed = sum((out_root / "done" / cell["tag"]).exists() for cell in todo)
    print(f"done: {completed}/{len(todo)} cells", flush=True)
    if completed < len(todo):
        print(
            "Some cells are unfinished. Use --reclaim only after all runners have stopped.",
            file=sys.stderr,
        )
    return int(failed.is_set() or (out_root / "STOP").exists() or completed < len(todo))


if __name__ == "__main__":
    raise SystemExit(main())
