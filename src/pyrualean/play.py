# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Drive one episode: boot the robot's host, build the prompt, run the agent loop, judge, record.

The host (``--robot``) boots the simulator for one cell and hands back a toolkit; the robot class
wraps it as ``robo``; :mod:`pyrualean.openai_runtime` runs the agent loop against any
OpenAI-compatible ``/v1/chat/completions`` endpoint (an SGLang server of PyRUA-Coder); this module
owns the budgets, the verdict and ``result.json``.  One episode per process::

    python -m pyrualean.play --robot libero_xpl --suite libero_goal --task 0 --seed 40 \\
        --out runs/demo --model PyRUA-Coder-1.0 --base-url http://127.0.0.1:30000/v1

The defaults of the command line are the settings of the paper's evaluation (thinking off,
temperature 0.6, top-p 0.95, top-k 20, 8192 tokens a reply, 100 ``python`` calls, 120 replies,
20 nudges, the ``finish`` protocol).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from ._backend import Ledger
from .arms import ArmToolkit
from .episode_end import EPISODE_ENDS
from .hosts.common import RESULT_SCHEMA, stop_all
from .openai_runtime import API_PROTOCOLS, normalize_api_protocol, normalize_reasoning_effort, run_openai_agent
from .prompt import api_reference
from .robots import ROBOTS, RobotAdapter, get_adapter
from .sandbox import DESCRIPTION as SANDBOX_DESCRIPTION

#: The settings of the paper's evaluation: the ``python``-call budget, the wall-clock ceiling
#: (far above an episode's length, so the speed of the server decides nothing), and the sampling
#: and transcript options of :func:`pyrualean.openai_runtime.run_openai_agent`.
EVAL_MAX_TURNS = 100
EVAL_BUDGET_S = 43200.0
EVAL_OPENAI_OPTIONS: dict[str, Any] = {
    "thinking": False,
    "temperature": 0.6,
    "max_tokens": 8192,
    "max_replies": 120,
    "nudges": 20,
    "request_timeout_s": 3600,
    "extra_body": {"top_p": 0.95, "top_k": 20},
}


def _recordable(options: dict[str, Any]) -> dict[str, Any]:
    """What of a host's boot options ``result.json`` can hold: live objects by their type."""

    kept: dict[str, Any] = {}
    for key, value in options.items():
        try:
            json.dumps(value)
        except (TypeError, ValueError):
            kept[key] = f"<{type(value).__name__}>"
        else:
            kept[key] = value
    return kept


def _conclude(backend: Any) -> None:
    """Tell a backend that the policy has finished, where it wants to know: a host that runs a
    benchmark's own evaluation loop (RoboDojo's client) lets that loop judge the scene once, when
    the policy is done."""

    conclude = getattr(backend, "conclude", None)
    if callable(conclude):
        conclude()


def _evaluator_ended(backend: Any, robo: Any) -> bool:
    """Whether the benchmark had ended the episode before the agent stopped: its evaluator solved or
    failed it, or its native-action budget is spent (``episode_over``, else the robot's latches)."""

    over = getattr(backend, "episode_over", None)
    try:
        if callable(over) and over():
            return True
    except Exception:  # noqa: BLE001 - a failed read is not an end
        pass
    return bool(getattr(robo, "_done", False) or getattr(robo, "_truncated", False))


def build_prompt(
    card: Any,
    *,
    adapter: RobotAdapter | None = None,
    max_calls: int | None = EVAL_MAX_TURNS,
    episode_end: str = "finish",
) -> str:
    """The prompt of one episode: the contract, the API reference of ``robo`` and the task card
    (:mod:`pyrualean.harness`).  ``max_calls`` is the ``python``-call budget the card states;
    ``episode_end`` the protocol the card describes (:mod:`pyrualean.episode_end`)."""

    from .episode_end import check_episode_end
    from .harness import coder_contract, render_card

    adapter = adapter or get_adapter(getattr(card, "robot", ""))
    protocol = check_episode_end(episode_end)
    sections = [
        coder_contract().rstrip(),
        "# API reference (the `robo` object)\n\n" + api_reference(adapter.robot_cls),
        render_card(card, max_calls=max_calls, episode_end=protocol),
    ]
    return "\n\n".join(sections)


def play_episode(
    cell: Any,
    out_dir: Path,
    *,
    model: str,
    base_url: str | None = None,
    api_key_env: str | None = None,
    robot: str,
    max_turns: int | None = EVAL_MAX_TURNS,
    budget_s: float = EVAL_BUDGET_S,
    boot_options: dict[str, Any] | None = None,
    openai_options: dict[str, Any] | None = None,
    episode_end: str = "finish",
    max_attempts: int = 3,
    duplex: bool = False,
    duplex_config: Any = None,
    steering_channel: Any = None,
    controller: Any = None,
    voice_stream: Any = None,
    on_task_finished: Any = None,
) -> dict[str, Any]:
    """Run one episode on ``cell`` and write ``result.json`` (and the transcript files) to ``out_dir``.

    ``robot`` selects the adapter (robot class and host module); ``cell`` is that host's ``Cell``
    and ``boot_options`` its ``boot`` keyword arguments.  The model is served at ``base_url`` (an
    OpenAI-compatible endpoint; the key is read from ``api_key_env``); ``openai_options`` are the
    keyword arguments of :func:`pyrualean.openai_runtime.run_openai_agent` (default: the paper's
    evaluation settings, :data:`EVAL_OPENAI_OPTIONS`).  ``max_turns`` is the ``python``-call budget
    and ``budget_s`` a wall-clock ceiling.

    ``episode_end`` is the episode's protocol (:mod:`pyrualean.episode_end`).  Under ``finish`` (the
    default, the protocol of the paper) the host's evaluator ends nothing: it notes the first native
    action after which the task held, the episode ends with the model's ``finish`` or a budget, and
    ``environment_success`` is ``finish(status="success")`` with the evaluator's verdict holding
    then.  ``result.json`` records how the episode ended under ``ending``
    (:func:`pyrualean.episode_end.outcome`), including ``solved_within_budget``: whether the task
    held after some native action within the budget (the simulator success the paper reports).
    """

    from .episode_end import check_episode_end, ended_by, episode_record, outcome
    from .harness import CODER_VERSION, check_coder_robot, coder_card_version
    from .robotwin_judging import latched as robotwin_latched

    adapter = get_adapter(robot)
    host = adapter.host_module()
    boot_options = dict(boot_options or {})
    protocol = check_episode_end(episode_end)
    # the class that presents the coder API, and a scene in the canonical frame from a host that
    # has to translate its own
    robot_cls = check_coder_robot(adapter.robot_cls)
    if getattr(host, "CANONICAL_OPTION", False):
        boot_options["canonical"] = True
    #: the host takes ``episode_end``: its evaluator can leave a solved episode running
    if protocol == "finish" and getattr(host, "EPISODE_END_OPTION", False):
        boot_options["episode_end"] = protocol
    options = dict(EVAL_OPENAI_OPTIONS if openai_options is None else openai_options)
    out_dir.mkdir(parents=True, exist_ok=True)
    workspace = out_dir / "workspace"
    if workspace.exists():
        shutil.rmtree(workspace)
    workspace.mkdir()
    started = time.perf_counter()
    result: dict[str, Any] = {
        "schema": RESULT_SCHEMA,
        "system": "pyrualean",
        "robot": adapter.name,
        "suite": cell.suite,
        "task": cell.task,
        "seed": cell.seed,
        "task_language": None,
        "model": model,
        "max_turns": max_turns,
        "environment_success": False,
        "status": "boot_error",
        "reason": None,
        "error": None,
        "finish": None,
        "calls": 0,
        "stateful_calls": 0,
        "env_steps": 0,
        "tool_turns": 0,
        "policy_wall_s": None,
        "startup_s": None,
        "total_wall_s": None,
        "timeout_s": budget_s,
        "max_episode_steps": cell.max_episode_steps,
        "prompt": None,
        "generation": None,
        "host": {
            "python": sys.executable,
            "cuda_device": cell.cuda_device,
            "harness": {"name": "coder", "version": CODER_VERSION},
            "coder_card_version": coder_card_version(protocol),
            # who ends the episode: the model's finish, or the evaluator when the task is done
            "episode_end": protocol,
            "runtime": "skydive_duplex" if duplex else "openai",
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "notes": [],
    }
    toolkit = None
    daemons: list[Any] = []
    ledger = Ledger()
    arm_toolkit: ArmToolkit | None = None
    try:
        toolkit, daemons = host.boot(cell, out_dir, **boot_options)
        result["host"]["boot_options"] = _recordable(boot_options)
        result["host"]["sandbox"] = SANDBOX_DESCRIPTION
        result["startup_s"] = time.perf_counter() - started
        backend = host.make_backend(toolkit)
        card = host.dump_card(toolkit, cell, out_dir)
        result["task_language"] = card.task_language
        robo = robot_cls(backend, ledger=ledger)
        # The contract tells the agent its working directory is the scratch workspace; make that
        # true for code run by the `python` tool.  Everything the host touches from here on uses
        # absolute paths.
        os.chdir(workspace)
        arm_toolkit = ArmToolkit(
            robo,
            workspace=workspace,
            max_turns=max_turns,
            # under finish a result says when no native action is taken any more
            episode_end=protocol,
        )
        prompt = build_prompt(card, adapter=adapter, max_calls=max_turns, episode_end=protocol)
        (out_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        result["prompt"] = {
            "chars": len(prompt),
            "sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "images": list(card.images.values()),
        }
        events_path = out_dir / "openai_events.jsonl"
        stderr_path = out_dir / "openai_stderr.txt"
        events_path.write_bytes(b"")
        stderr_path.write_bytes(b"")
        images = list(card.images.values())
        if not base_url:
            base_url = os.environ.get("OPENAI_BASE_URL") or os.environ.get("PYRUALEAN_BASE_URL")
        if not base_url:
            raise ValueError("no model endpoint: pass --base-url (or set OPENAI_BASE_URL)")
        result["host"]["base_url"] = base_url
        result["host"]["api_protocol"] = normalize_api_protocol(options.get("api_protocol"))
        result["host"]["reasoning_effort"] = normalize_reasoning_effort(
            options.get("reasoning_effort")
        )
        policy_started = time.perf_counter()
        attempts = 0
        generation: dict[str, Any] | None = None
        while True:
            attempts += 1
            remaining = budget_s - (time.perf_counter() - policy_started)
            if remaining <= 0:
                status, returncode = "timeout", None
                break
            if duplex:
                from .skydive.duplex_runtime import run_skydive_duplex_agent

                generation = run_skydive_duplex_agent(
                    prompt,
                    images,
                    arm_toolkit,
                    model=model,
                    base_url=base_url,
                    api_key=(
                        os.environ.get(api_key_env)
                        if api_key_env
                        else os.environ.get("OPENAI_API_KEY")
                    ),
                    max_turns=max_turns,
                    budget_s=remaining,
                    out_dir=out_dir,
                    on_timeout=lambda: robo._stop_episode("timeout"),
                    should_stop=getattr(backend, "episode_over", None),
                    episode_end=protocol,
                    duplex_config=duplex_config,
                    steering_channel=steering_channel,
                    controller=controller,
                    voice_stream=voice_stream,
                    on_task_finished=on_task_finished,
                    **options,
                )
            else:
                generation = run_openai_agent(
                    prompt,
                    images,
                    arm_toolkit,
                    model=model,
                    base_url=base_url,
                    api_key=(
                        os.environ.get(api_key_env)
                        if api_key_env
                        else os.environ.get("OPENAI_API_KEY")
                    ),
                    max_turns=max_turns,
                    budget_s=remaining,
                    out_dir=out_dir,
                    on_timeout=lambda: robo._stop_episode("timeout"),
                    # a backend whose environment somebody else owns says when that owner has ended
                    # the episode
                    should_stop=getattr(backend, "episode_over", None),
                    episode_end=protocol,
                    **options,
                )
            status, returncode = generation["status"], generation["returncode"]
            if status == "error":
                # The provider failed after the retries: judged below like any other provider
                # failure (planner_error when nothing was solved and finish was never called).
                status = "completed"
            # A model server that failed before the robot was touched (overload, transport error)
            # is retried; the episode state is untouched.
            if (
                status == "completed"
                and generation.get("errors")
                and not arm_toolkit.turns
                and attempts < max_attempts
            ):
                result["notes"].append(
                    f"attempt {attempts}: the model server failed before any tool call; retrying"
                )
                time.sleep(15)
                continue
            break
        result["policy_wall_s"] = time.perf_counter() - policy_started
        result["status"] = status
        result["reason"] = "timeout" if status == "timeout" else None
        result["openai_returncode"] = returncode
        result["planner_attempts"] = attempts
        result["generation"] = generation or {
            "runtime": "openai",
            "errors": ["the wall clock expired before the agent started"],
            "tool_calls": {},
        }
        result["finish"] = arm_toolkit.finish
        result["generation"]["sandbox_flags"] = arm_toolkit.sandbox_flags
        if arm_toolkit.sandbox_flags:
            result["notes"].append(
                f"{len(arm_toolkit.sandbox_flags)} cell(s) raised sandbox audit flags; "
                "see tool_turns.json"
            )
        # what ended the episode, before the host's conclude ends it for every one of them
        evaluator_ended = _evaluator_ended(backend, robo)
        _conclude(backend)
        record = episode_record(backend)
        ending = outcome(
            protocol,
            finish=arm_toolkit.finish,
            solved_at_end=bool(backend.solved()),
            first_solved_step=record.get("first_solved_step"),
            # the benchmark's own score where its client reports one (RoboDojo under finish)
            score=record.get("score"),
            # RoboTwin's event tasks under finish: the check held once before finish
            latched=robotwin_latched(adapter.name, cell.task, protocol),
            ended=ended_by(
                evaluator_ended=evaluator_ended,
                call_budget=arm_toolkit.turn_budget_exhausted,
                finish=arm_toolkit.finish,
                status=status,
            ),
        )
        result["ending"] = ending
        result["environment_success"] = ending["success"]
        if (
            status == "completed"
            and arm_toolkit.turn_budget_exhausted
            and not result["environment_success"]
        ):
            result["status"] = "call_budget"
            result["reason"] = f"call budget exhausted ({max_turns})"
        elif (
            status == "completed"
            and result["generation"].get("max_turns_hit")
            and not result["environment_success"]
        ):
            result["status"] = "call_budget"
            result["reason"] = f"reply cap reached ({options.get('max_replies')})"
        if (
            result["status"] == "completed"
            and result["generation"].get("errors")
            and arm_toolkit.finish is None
            and not result["environment_success"]
        ):
            # The model server dropped the session and the agent never got to finish: an
            # infrastructure failure, to be rerun rather than counted against the policy.
            result["status"] = "planner_error"
            result["reason"] = "model server error mid-episode"
        result["env_steps_total"] = backend.env_steps()
        if status == "completed" and returncode != 0:
            result["notes"].append(f"the agent loop exited {returncode}")
        if result["generation"].get("errors"):
            result["notes"].append(f"the model server reported errors; see {events_path.name}")
    except BaseException as exc:  # noqa: BLE001 - the result records the failure
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
        if result["status"] == "boot_error":
            result["notes"].append("host failed before the agent started")
        else:
            result["status"] = "error"
    finally:
        result["calls"] = len(ledger)
        result["stateful_calls"] = ledger.stateful_calls()
        result["env_steps"] = ledger.env_steps()
        if arm_toolkit is not None:
            result["tool_turns"] = len(arm_toolkit.turns)
            (out_dir / "tool_turns.json").write_text(
                json.dumps(arm_toolkit.turns, indent=2, ensure_ascii=False) + "\n"
            )
        ledger.write_jsonl(out_dir / "calls.jsonl")
        stop_all(toolkit, daemons)
        result["total_wall_s"] = time.perf_counter() - started
        (out_dir / "result.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    return result


def build_parser(robot: str, prog: str = "python -m pyrualean.play") -> tuple[argparse.ArgumentParser, Any]:
    """The ``play`` command line for ``robot``, and the robot's host module."""

    host = get_adapter(robot).host_module()
    parser = argparse.ArgumentParser(prog=prog, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", default=robot, choices=ROBOTS)
    host.add_cell_args(parser)
    host.add_boot_args(parser)
    parser.add_argument("--out", type=Path, required=True, help="the episode's output directory")
    parser.add_argument(
        "--cuda-device",
        type=int,
        default=None,
        help="the simulator's GPU, as nvidia-smi numbers it (robotwin_xpl starts RoboTwin's client "
        "with CUDA_VISIBLE_DEVICES set to it), and SAM3's when it runs in this process",
    )
    parser.add_argument(
        "--max-episode-steps",
        type=int,
        default=None,
        help="native-action budget (default: the benchmark's own for the cell)",
    )
    parser.add_argument("--model", default="PyRUA-Coder-1.0", help="the served model's name")
    parser.add_argument(
        "--base-url", default=None, help="OpenAI-compatible endpoint, e.g. http://127.0.0.1:30000/v1"
    )
    parser.add_argument(
        "--api-key-env", default=None, help="environment variable holding the key (default OPENAI_API_KEY)"
    )
    parser.add_argument(
        "--api-protocol",
        choices=API_PROTOCOLS,
        default=os.environ.get("PYRUALEAN_API_PROTOCOL", "qwen"),
        help="chat-completions wire protocol: qwen (default, raw XML) or openai_tools (standard OpenAI tool_calls)",
    )
    parser.add_argument(
        "--reasoning-effort",
        default=os.environ.get("PYRUALEAN_REASONING_EFFORT") or None,
        help="optional reasoning_effort for openai_tools reasoning models (e.g. low, medium, high, xhigh)",
    )
    parser.add_argument("--max-turns", type=int, default=EVAL_MAX_TURNS, help="python-call budget (100)")
    parser.add_argument(
        "--budget-s", type=float, default=EVAL_BUDGET_S, help="wall-clock ceiling of an episode (43200)"
    )
    parser.add_argument(
        "--episode-end",
        choices=EPISODE_ENDS,
        default="finish",
        help=(
            "who ends a judged episode (pyrualean.episode_end): finish (default: the model's "
            "finish ends the episode and is judged then) or evaluator (the benchmarks' own: the "
            "evaluator ends the episode the moment the task holds)"
        ),
    )
    parser.add_argument(
        "--exit-hard",
        action="store_true",
        help="leave without the interpreter's shutdown once result.json is written (Isaac Sim's can hang)",
    )
    group = parser.add_argument_group("sampling (the paper's evaluation settings by default)")
    group.add_argument("--temperature", type=float, default=EVAL_OPENAI_OPTIONS["temperature"])
    group.add_argument("--top-p", type=float, default=EVAL_OPENAI_OPTIONS["extra_body"]["top_p"])
    group.add_argument("--top-k", type=int, default=EVAL_OPENAI_OPTIONS["extra_body"]["top_k"])
    group.add_argument("--max-tokens", type=int, default=EVAL_OPENAI_OPTIONS["max_tokens"], help="per reply")
    group.add_argument(
        "--max-replies", type=int, default=EVAL_OPENAI_OPTIONS["max_replies"], help="model replies per episode"
    )
    group.add_argument("--nudges", type=int, default=EVAL_OPENAI_OPTIONS["nudges"])
    group.add_argument(
        "--request-timeout-s", type=float, default=EVAL_OPENAI_OPTIONS["request_timeout_s"]
    )
    dgroup = parser.add_argument_group("skydive full-duplex harness")
    dgroup.add_argument(
        "--duplex",
        action="store_true",
        default=os.environ.get("PYRUALEAN_DUPLEX", "0") in ("1", "true", "yes"),
        help="run with the Skydive-style full-duplex harness (streaming exec + reflexes + KV window)",
    )
    def _env_int(name: str, default: int) -> int:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            return default

    dgroup.add_argument("--transit-chunk", type=int, default=3, help="RoboDojo 5 Hz transit chunk size")
    dgroup.add_argument(
        "--kv-vision-hi",
        type=int,
        default=_env_int("PYRUALEAN_KV_VISION_HI", 14),
        help="vision window compaction trigger",
    )
    dgroup.add_argument(
        "--kv-vision-lo",
        type=int,
        default=_env_int("PYRUALEAN_KV_VISION_LO", 4),
        help="images kept after compaction",
    )
    dgroup.add_argument(
        "--duplex-profile",
        choices=(
            "auto",
            "default",
            "static_eval",
            "astra_eval",
            "astra_static",
            "hosted_api",
            "hosted_api_static",
        ),
        default=os.environ.get("PYRUALEAN_PROFILE") or "auto",
        help=(
            "DuplexConfig preset ('auto' picks astra_eval for --api-protocol openai_tools, "
            "hosted_api for pyrua-coder-api.pku-dagroup.com, default otherwise)"
        ),
    )
    dgroup.add_argument("--image-format", choices=("auto", "png", "jpeg"), default="auto")
    dgroup.add_argument("--no-stream-exec", action="store_true", help="ablation: disable streaming exec")
    dgroup.add_argument("--no-prefetch", action="store_true", help="ablation: disable SAM3 prefetch")
    dgroup.add_argument("--no-reflex", action="store_true", help="ablation: disable Tier-0 reflexes")
    dgroup.add_argument("--inject-state", action="store_true", help="attach compact state_proj per turn")
    dgroup.add_argument(
        "--duplex-s3",
        action="store_true",
        default=os.environ.get("PYRUALEAN_DUPLEX_S3", "0") in ("1", "true", "yes"),
        help=(
            "enable full S3 pipelined preset (1-cell prompt + assistant prefill + coalescing + "
            "prefix-preserving preempt; pass --duplex-lookahead to also opt in to cross-turn lookahead)"
        ),
    )
    dgroup.add_argument(
        "--duplex-1cell",
        action="store_true",
        default=os.environ.get("PYRUALEAN_DUPLEX_1CELL", "0") in ("1", "true", "yes"),
        help="append zero-comment 1-cell Move-First streaming prompt and flat grasp guard",
    )
    dgroup.add_argument(
        "--duplex-prefill",
        action="store_true",
        default=os.environ.get("PYRUALEAN_DUPLEX_PREFILL", "0") in ("1", "true", "yes"),
        help="enable Turn-1 & post-preempt assistant prefill (continue_final_message)",
    )
    dgroup.add_argument(
        "--duplex-coalesce",
        action="store_true",
        default=os.environ.get("PYRUALEAN_DUPLEX_COALESCE", "0") in ("1", "true", "yes"),
        help="coalesce consecutive pure-Python statements at motion/perception boundaries",
    )
    dgroup.add_argument(
        "--duplex-lookahead",
        action="store_true",
        default=os.environ.get("PYRUALEAN_DUPLEX_LOOKAHEAD", "0") in ("1", "true", "yes"),
        help="enable cross-turn in-flight pipelined lookahead with Arrival Consistency Gate",
    )
    dgroup.add_argument(
        "--duplex-bilingual",
        action="store_true",
        default=os.environ.get("PYRUALEAN_DUPLEX_BILINGUAL", "0") in ("1", "true", "yes"),
        help="enable bilingual (EN/ZH) live steering and human-handover prompt rules",
    )
    dgroup.add_argument(
        "--duplex-continuous",
        action="store_true",
        default=os.environ.get("PYRUALEAN_DUPLEX_CONTINUOUS", "0") in ("1", "true", "yes"),
        help="keep episode open across sequential follow-up voice/text tasks on warm KV cache",
    )
    dgroup.add_argument(
        "--voice-sys1-url",
        default=os.environ.get("PYRUALEAN_VOICE_SYS1_URL"),
        help="FastSys1 sub-50ms audio intent service URL (e.g. http://127.0.0.1:8100)",
    )
    dgroup.add_argument(
        "--voice-asr-url",
        default=os.environ.get("PYRUALEAN_VOICE_ASR_URL"),
        help="OpenAI-compatible bilingual Whisper ASR service URL",
    )
    dgroup.add_argument(
        "--voice-whisper-dir",
        default=os.environ.get("PYRUALEAN_VOICE_WHISPER_DIR"),
        help="local HuggingFace Whisper model directory for dedicated single-thread bilingual ASR",
    )
    dgroup.add_argument(
        "--no-voice",
        action="store_true",
        help="explicitly disable voice stream even if PYRUALEAN_VOICE_* env vars are set",
    )
    dgroup.add_argument(
        "--steering-stdin",
        action="store_true",
        help="read live redirects from stdin, /next TEXT to queue, or /wav PATH with an ASR service",
    )
    return parser, host


def openai_options(args: argparse.Namespace) -> dict[str, Any]:
    """The :func:`run_openai_agent` keyword arguments a parsed command line asks for."""

    options = json.loads(json.dumps(EVAL_OPENAI_OPTIONS))
    options.update(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        max_replies=args.max_replies,
        nudges=args.nudges,
        request_timeout_s=args.request_timeout_s,
    )
    options["extra_body"] = {"top_p": args.top_p, "top_k": args.top_k}
    api_protocol = getattr(args, "api_protocol", "qwen")
    if api_protocol and api_protocol != "qwen":
        options["api_protocol"] = api_protocol
        options["enable_http2"] = True
    img_fmt = str(getattr(args, "image_format", "auto") or "auto")
    if img_fmt in ("png", "jpeg"):
        options["image_transport_format"] = img_fmt
    reasoning_effort = getattr(args, "reasoning_effort", None)
    if reasoning_effort:
        options["reasoning_effort"] = reasoning_effort
    return options


def episode_options(args: argparse.Namespace, robot: str, host: Any) -> dict[str, Any]:
    """The :func:`play_episode` keywords a parsed ``play`` command line asks for."""

    duplex = bool(getattr(args, "duplex", False))
    dcfg = None
    voice_stream = None
    if duplex:
        from .skydive.config import DuplexConfig
        from .skydive.duplex_runtime import is_hosted_pyrua_api

        api_protocol = str(getattr(args, "api_protocol", "qwen") or "qwen").strip().lower()
        req_profile = str(getattr(args, "duplex_profile", "auto") or "auto").strip().lower()
        base_url_arg = str(getattr(args, "base_url", "") or "")
        is_auto_astra = req_profile == "auto" and api_protocol == "openai_tools"
        is_auto_hosted = req_profile == "auto" and (not is_auto_astra) and is_hosted_pyrua_api(base_url_arg)
        if is_auto_astra:
            eff_profile = "astra_eval"
        elif is_auto_hosted:
            eff_profile = "hosted_api"
        elif req_profile in ("auto", "default"):
            eff_profile = ""
        else:
            eff_profile = req_profile

        no_reflex = bool(getattr(args, "no_reflex", False))
        s3_preset = bool(getattr(args, "duplex_s3", False))
        continuous = bool(getattr(args, "duplex_continuous", False))
        raw_cont_wait = os.environ.get("PYRUALEAN_CONTINUOUS_IDLE_WAIT_S", "").strip()
        try:
            cont_wait_s = (
                max(0.0, float(raw_cont_wait)) if raw_cont_wait else 120.0
            ) if continuous else 0.0
        except ValueError:
            cont_wait_s = 120.0 if continuous else 0.0
        img_fmt = str(getattr(args, "image_format", "auto") or "auto")
        if eff_profile:
            overrides: dict[str, Any] = {}
            if img_fmt in ("png", "jpeg"):
                overrides["image_transport_format"] = img_fmt
            if bool(getattr(args, "no_stream_exec", False)):
                overrides["enable_streaming_exec"] = False
            if bool(getattr(args, "no_prefetch", False)):
                overrides["enable_speculative_prefetch"] = False
            if no_reflex:
                overrides.update(
                    enable_slip_reflex=False,
                    enable_stall_reflex=False,
                    enable_visual_servo_reflex=False,
                    enable_scene_change_preempt=False,
                )
            if s3_preset:
                overrides.update(
                    enable_1cell_streaming=True,
                    coalesce_pure_python_stmts=True,
                    preserve_completed_prefix_on_preempt=True,
                )
            if bool(getattr(args, "duplex_1cell", False)):
                overrides["enable_1cell_streaming"] = True
            if bool(getattr(args, "duplex_prefill", False)):
                overrides["enable_assistant_prefill"] = True
            if bool(getattr(args, "duplex_coalesce", False)):
                overrides["coalesce_pure_python_stmts"] = True
            if bool(getattr(args, "duplex_lookahead", False)):
                overrides["enable_cross_turn_lookahead"] = True
            if bool(getattr(args, "duplex_bilingual", False)):
                overrides["enable_bilingual_steering"] = True
            if continuous:
                overrides["enable_continuous_session"] = True
                overrides["continuous_idle_wait_s"] = cont_wait_s
            if bool(getattr(args, "inject_state", False)):
                overrides["inject_state_projection"] = True
            dcfg = DuplexConfig.from_profile(eff_profile, **overrides)
        else:
            dcfg = DuplexConfig.from_env(
                enable_streaming_exec=not bool(getattr(args, "no_stream_exec", False)),
                enable_speculative_prefetch=not bool(getattr(args, "no_prefetch", False)),
                enable_1cell_streaming=s3_preset or bool(getattr(args, "duplex_1cell", False)),
                enable_assistant_prefill=s3_preset or bool(getattr(args, "duplex_prefill", False)),
                coalesce_pure_python_stmts=s3_preset or bool(getattr(args, "duplex_coalesce", False)),
                enable_cross_turn_lookahead=bool(getattr(args, "duplex_lookahead", False)),
                preserve_completed_prefix_on_preempt=s3_preset,
                enable_bilingual_steering=bool(getattr(args, "duplex_bilingual", False)),
                enable_continuous_session=continuous,
                continuous_idle_wait_s=cont_wait_s,
                enable_slip_reflex=not no_reflex,
                enable_stall_reflex=not no_reflex,
                enable_visual_servo_reflex=not no_reflex,
                enable_scene_change_preempt=not no_reflex,
                transit_chunk_size=int(getattr(args, "transit_chunk", 3)),
                kv_vision_hi=int(getattr(args, "kv_vision_hi", 14)),
                kv_vision_lo=int(getattr(args, "kv_vision_lo", 4)),
                image_transport_format="png" if img_fmt == "auto" else img_fmt,
                inject_state_projection=bool(getattr(args, "inject_state", False)),
            )
        no_voice = bool(getattr(args, "no_voice", False))
        sys1_url = None if no_voice else getattr(args, "voice_sys1_url", None)
        asr_url = None if no_voice else getattr(args, "voice_asr_url", None)
        whisper_dir = None if no_voice else getattr(args, "voice_whisper_dir", None)
        if sys1_url or asr_url or whisper_dir or getattr(args, "steering_stdin", False):
            from .skydive.reflex import SteeringChannel
            from .skydive.voice import FastSys1Client, VoiceDuplexStream, WhisperAsrWorker

            sys1_client = FastSys1Client(sys1_url) if sys1_url else None
            asr_worker = (
                WhisperAsrWorker(model_dir=whisper_dir, asr_url=asr_url)
                if (asr_url or whisper_dir)
                else None
            )
            voice_stream = VoiceDuplexStream(
                SteeringChannel(),
                sys1_client=sys1_client,
                asr_worker=asr_worker,
            )
    return dict(
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        robot=robot,
        max_turns=args.max_turns,
        budget_s=args.budget_s,
        boot_options=host.boot_options(args),
        openai_options=openai_options(args),
        episode_end=args.episode_end,
        duplex=duplex,
        duplex_config=dcfg,
        voice_stream=voice_stream,
    )


def main(argv: list[str] | None = None) -> int:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--robot", default="libero_xpl", choices=ROBOTS)
    known, _ = pre.parse_known_args(argv)
    parser, host = build_parser(known.robot)
    args = parser.parse_args(argv)
    if args.steering_stdin and (not args.duplex or args.no_voice):
        parser.error("--steering-stdin requires --duplex and is incompatible with --no-voice")
    cell = host.cell_from_args(args)
    opts = episode_options(args, known.robot, host)
    vs = opts.get("voice_stream")
    try:
        if args.steering_stdin:
            from .skydive.stdin_control import listen

            with listen(vs, continuous=opts["duplex_config"].enable_continuous_session):
                result = play_episode(cell, args.out.resolve(), **opts)
        else:
            result = play_episode(cell, args.out.resolve(), **opts)
    finally:
        if vs is not None:
            vs.close()
    ending = result.get("ending") or {}
    print(
        json.dumps(
            {
                "status": result.get("status"),
                "success": result.get("environment_success"),
                "solved_within_budget": ending.get("solved_within_budget"),
                "finish": result.get("finish"),
                "tool_turns": result.get("tool_turns"),
                "env_steps": result.get("env_steps"),
                "policy_wall_s": result.get("policy_wall_s"),
            },
            ensure_ascii=False,
        )
    )
    code = 0 if result["status"] not in ("boot_error", "error") else 2
    if args.exit_hard:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(code)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
