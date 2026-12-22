# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0


"""Uni Direct and Clean episodes, with local or prepared simulators."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..prompt import TaskCard
from ..uni_gripper import for_episode
from .uni_backend import UniBackend

INTEGRATIONS = (
    "robouse",
    "libero_plus",
    "libero_pro",
    "robotwin",
    "rmbench",
    "calvin",
    "robodojo",
    "robolab",
    "robouniverse",
)


@dataclass(frozen=True)
class Cell:
    integration: str
    suite: str | None = None
    task: str | None = None
    seed: int | None = None
    max_episode_steps: int | None = None
    cuda_device: int | None = None


def add_cell_args(parser):
    parser.add_argument("--task", help="Expected native task ID (or LIBERO task index)")
    parser.add_argument("--suite", help="Expected suite or task config")
    parser.add_argument(
        "--seed", type=int, help="Local seed, or expected seed on a prepared server"
    )


def add_uni_args(parser):
    parser.add_argument("--integration", choices=INTEGRATIONS)
    parser.add_argument("--tool-profile", choices=("direct", "clean"), default="direct")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--env-url", help="Prepared Uni episode HTTP(S) URL")
    source.add_argument("--robouse-task", help="Bundled RoboUse path or absolute task directory")
    source.add_argument("--native-config", help="Local Uni simulator preparation JSON")
    parser.add_argument("--env-python", help="Python executable of the native Uni service")
    parser.add_argument("--worker-python", help="Local RoboUse worker interpreter")
    parser.add_argument(
        "--depth", action="store_true", help="Enable depth on a local Direct simulator"
    )
    parser.add_argument("--run-id", help="Expected prepared episode ID")


def add_boot_args(parser):
    add_uni_args(parser)
    parser.add_argument("--sam3-endpoint", help="Direct SAM3 HTTP(S) URL")


def cell_from_args(args):
    if not args.integration and not args.robouse_task:
        raise ValueError("Select --integration for this episode")
    return Cell(
        args.integration or "robouse",
        args.suite,
        args.task,
        args.seed,
        getattr(args, "max_episode_steps", None),
        getattr(args, "cuda_device", None),
    )


def boot_options(args):
    return dict(
        env_url=args.env_url,
        robouse_task=args.robouse_task,
        native_config=args.native_config,
        env_python=args.env_python,
        profile=args.tool_profile,
        sam3_url=args.sam3_endpoint,
        depth=args.depth,
        worker_python=args.worker_python,
        run_id=args.run_id,
    )


def _session_config(cell, info, env_url, profile, sam3_url, run_id, out_dir):
    from uni_robot_agent import SessionConfig

    if info.integration != cell.integration or info.integration not in INTEGRATIONS:
        raise ValueError(f"Unexpected Uni integration {info.integration!r}")
    if cell.max_episode_steps not in (None, 10000, info.environment.max_episode_steps):
        raise ValueError("Set the native step budget in the environment configuration")
    if info.environment.metadata.get("physical_hardware") or not info.environment.cameras:
        raise ValueError("Only simulated gripper episodes with RGB cameras are supported")
    if info.lifecycle != "active" or info.next_sequence != 1:
        raise ValueError("Start a fresh Uni episode before playing")
    meta = info.metadata
    task = str(meta.get("task_id", meta.get("task", info.task)))
    suite = meta.get("suite", meta.get("task_config"))
    for label, expected, actual in (
        ("seed", cell.seed, meta.get("seed")),
        ("suite", cell.suite, suite),
        ("run ID", run_id, info.episode_id),
    ):
        if expected is not None and str(expected) != str(actual):
            raise ValueError(f"Expected {label} {expected!r}, received {actual!r}")
    if cell.task is not None and str(cell.task) != task:
        if "task_index" not in meta or str(meta["task_index"]) != str(cell.task):
            raise ValueError(f"Expected task {cell.task!r}, received {task!r}")
    options = {"task": task, "run_id": info.episode_id}
    if cell.integration == "robolab":
        options.update(seed=meta["seed"], instruction_type=meta["instruction_type"])
    if cell.integration == "robodojo":
        options["include_extra_task_requirements"] = False
    return SessionConfig(
        integration=cell.integration,
        env_url=env_url,
        tool_profile=profile,
        integration_options=options,
        tool_return_mode="immediate",
        sam3_url=sam3_url,
        no_sam3=not sam3_url,
        output_dir=out_dir / "uni",
    )


def has_robouniverse():
    from importlib.util import find_spec

    return (
        find_spec("uni_robot_agent") is not None
        and find_spec("uni_robot_agent.integrations.robouniverse") is not None
    )


def validate_options(
    cell,
    *,
    env_url=None,
    robouse_task=None,
    native_config=None,
    env_python=None,
    profile="direct",
    sam3_url=None,
    depth=False,
    worker_python=None,
    run_id=None,
):
    if profile not in ("direct", "clean") or (
        profile == "clean" and (cell.integration == "robouniverse" or sam3_url or depth)
    ):
        raise ValueError("Clean requires RGB, no SAM3 and a Clean-capable integration")
    if sum(map(bool, (env_url, robouse_task, native_config))) != 1:
        raise ValueError("Supply one of --env-url, --native-config or --robouse-task")
    if (env_url and (env_python or depth)) or (worker_python and not robouse_task):
        raise ValueError("Configure workers and depth on the prepared server")
    if env_url or sam3_url:
        from urllib.parse import urlsplit

        for endpoint in (env_url, sam3_url):
            if endpoint:
                parts = urlsplit(endpoint)
                if (
                    parts.scheme not in {"http", "https"}
                    or not parts.hostname
                    or parts.username is not None
                    or parts.query
                    or parts.fragment
                ):
                    raise ValueError(
                        "Use an HTTP(S) service URL without credentials, query or fragment"
                    )
    if not env_url and run_id:
        raise ValueError("Local Uni servers generate their own run ID")
    if robouse_task and cell.integration != "robouse":
        raise ValueError("Local --robouse-task needs robouse and generates its own run ID")
    if cell.cuda_device is not None:
        raise ValueError("Select the device in the Uni environment, not via --cuda-device")
    if cell.integration not in INTEGRATIONS:
        raise ValueError(f"Unsupported simulation {cell.integration!r}")

    if native_config and cell.integration in ("robouse", "robouniverse"):
        raise ValueError("This integration does not accept --native-config")
    if native_config and not cell.task:
        raise ValueError("Supply --task with --native-config")


def boot(
    cell,
    out_dir,
    *,
    rpent_root=None,
    env_url=None,
    robouse_task=None,
    native_config=None,
    env_python=None,
    profile="direct",
    sam3_url=None,
    depth=False,
    worker_python=None,
    run_id=None,
):
    validate_options(
        cell,
        env_url=env_url,
        robouse_task=robouse_task,
        native_config=native_config,
        env_python=env_python,
        profile=profile,
        sam3_url=sam3_url,
        depth=depth,
        worker_python=worker_python,
        run_id=run_id,
    )
    try:
        from uni_robot_agent.services.environment.client import EnvironmentClient
    except ImportError as exc:
        raise ImportError(
            "Install the uni extra in the Lean host interpreter (Python 3.11+)"
        ) from exc

    if cell.integration == "robouniverse" and not has_robouniverse():
        raise ImportError("RoboUniverse needs the Uni source revision in docs/robots/uni.md")
    servers = []
    try:
        if not env_url:
            from .uni_server import LocalServer

            server = LocalServer(
                cell,
                out_dir,
                task=robouse_task,
                config=native_config,
                python=env_python,
                depth=depth,
                worker_python=worker_python,
            )
            servers.append(server)
            env_url, run_id = server.url, server.run_id
        client = EnvironmentClient(env_url)
        try:
            info = client.connect()
        finally:
            client.close()
        config = _session_config(cell, info, env_url, profile, sam3_url, run_id, out_dir)
        return UniBackend(config, info, out_dir), servers
    except BaseException:
        for server in servers:
            server.stop()
        raise


def make_backend(toolkit):
    return toolkit


def bind_adapter(adapter, backend):
    return for_episode(adapter, backend)


def dump_card(toolkit, cell, out_dir: Path):
    info = toolkit.info
    desc, meta = info.environment, info.metadata
    state = toolkit.execute_tool("view_env_state", {})["state"]
    facts = {
        "profile": toolkit.profile,
        "control Hz": desc.control_frequency_hz,
        "initial arms": state["arms"],
        "camera names": toolkit.cameras,
        "localization methods": toolkit.methods,
        "calibration": state["calibration"],
    }
    if toolkit.gaps:
        facts["full opening in metres per arm (gripper=1)"] = toolkit.gaps
    if desc.metadata.get("control_constraints"):
        facts["motion constraints"] = desc.metadata["control_constraints"]
    if info.integration == "robouniverse":
        facts["settling"] = "After release and withdrawal, hold 15-25 steps. Finish adds no steps."
    variant = meta.get("suite") or meta.get("task_config") or meta.get("backend")
    card = TaskCard(
        robot="uni_gripper",
        suite=f"{info.integration}/{variant}" if variant else info.integration,
        task=meta.get("task_id", meta.get("task", info.task)),
        seed=meta.get("seed"),
        task_language=toolkit.instruction,
        object_names=[],
        facts=facts,
        max_env_steps=desc.max_episode_steps,
        images={name: str(toolkit.image_path(name, 0)) for name in state["cameras"]},
    )
    (out_dir / "card.json").write_text(card.to_json(), encoding="utf-8")
    identity = {
        "episode_id": info.episode_id,
        "integration": info.integration,
        "tool_profile": toolkit.profile,
        "max_episode_steps": desc.max_episode_steps,
        "session_dir": str(toolkit.session.session_dir),
        "task": card.task,
        "suite": card.suite,
        "depth_cameras": [c.name for c in desc.cameras if c.has_depth],
        **{
            k: meta[k]
            for k in (
                "task_index",
                "init_state_index",
                "native_revision",
                "seed",
                "layout_sha256",
                "task_sha256",
                "backend",
                "worker_family",
                "scene",
                "benchmark_revision",
                "initial_state_sha256",
                "reset_source",
                "settle_steps",
                "instruction_type",
                "renderer",
            )
            if k in meta
        },
    }
    (out_dir / "uni_episode.json").write_text(json.dumps(identity, indent=2))
    return card
