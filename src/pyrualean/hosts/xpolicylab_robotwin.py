# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""RoboTwin through its own evaluation client and XPolicyLab.

The host of ``--robot robotwin_xpl``.  RoboTwin evaluates a policy as two processes that talk
XPolicyLab's websocket protocol (RoboTwin README, "Evaluate Policies via XPolicyLab"): the
evaluation client (``scripts/eval_policy.sh`` -> ``scripts/eval_policy_xpolicylab.py``) owns
the simulator, picks the seeds (from ``100000 * (1 + seed)`` on, skipping those its scripted
expert cannot solve), writes the instruction, counts the task's own action budget
(``env_cfg/task_config/_eval_step_limit.yml``) and checks the task's success predicate after
every simulator step; a policy server answers ``update_obs`` / ``get_action``.  This host is
the policy server's side.

Two ways in:

*   XPolicyLab started both processes (``XPolicyLab/policy/PyRUA_Lean_RoboTwin/eval.sh``, or
    RoboTwin's ``eval_policy.sh multitask``): the adapter's ``model.py`` owns a
    :class:`.xpolicylab_bridge.Bridge` and plays one episode per trial of the client;
    :func:`boot` is given that bridge and starts nothing.
*   One cell on its own (``pyrualean play --robot robotwin_xpl``, how the paper's numbers were
    produced, ``eval/run_robotwin.sh``): :func:`boot` serves a bridge with XPolicyLab's policy server in a thread and
    starts the client itself, through the adapter's ``robotwin_client.py``, on the one seed
    of the cell (``PYRUALEAN_ROBOTWIN_START_SEED``, ``--test_num 1``).  The client still runs
    its expert check first; should the expert fail there, the client would go on to the next
    seed, and the boot is refused instead.

``robotwin_client.py`` is RoboTwin's client script with what its loop lacks for a policy
that writes programs while the episode runs (RoboDojo's client has a per-policy ``deploy.py``
for that; RoboTwin's has the loop inline): the measured joint and finger positions and the
step count in every observation, ``get_action`` asked again while the program thinks, the
episode ended when the program has finished.  Depth images and 640 x 480 cameras are two
switches of RoboTwin's task configuration, set by the same wrapper; the task configuration
file itself (``demo_randomized``) and the tree are not touched.

``episode_end`` (:data:`EPISODE_END_OPTION`, :mod:`pyrualean.episode_end`) is the protocol: under
``evaluator`` (RoboTwin's own, the default) the client ends the episode the moment its predicate
holds; under ``finish`` it notes that moment, runs on, and judges the scene when the program has
finished or the step limit is reached (the wrapper's ``defer_success``).  The host tells the client
it starts (``PYRUALEAN_EPISODE_END``) and refuses a client whose status names another protocol.

With ``canonical=True`` (``play_episode`` passes it, see :data:`CANONICAL_OPTION`) the toolkit
presents the scene in the canonical frame and :func:`dump_card` writes the station's numbers on
the card (``station``); the robot is :class:`pyrualean.robotwin_xpl.RobotwinXplRobot`.

Needs: a RoboTwin checkout with its XPolicyLab submodule (``--source-root`` /
``ROBOTWIN_SOURCE_ROOT``), the interpreter of RoboTwin's simulator environment for the client
(``ROBOTWIN_CLIENT_PYTHON``, default: this one) and ``websockets >= 13`` + ``msgpack-numpy``
here.  SAM3 is a service (``--sam3-endpoint`` / ``PYRUALEAN_SAM3_ENDPOINT``, see
:mod:`.sam3_service`) or, without one, loaded in this process (:mod:`.sam3_local`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..prompt import TaskCard
from ..robodojo import _arm_state
from . import robotwin_kinematics as kin
from .robotwin_native import CAMERAS, RobotwinBackend, RobotwinToolkit, status_of
from .xpolicylab_bridge import EPISODE_END_VAR, Bridge, BridgeEnv, check_client_episode_end, serve

POLICY_NAME = "PyRUA_Lean_RoboTwin"
ROBOT = "robotwin_xpl"
ADAPTER_DIR = Path("integrations") / "xpolicylab" / POLICY_NAME
TASK_CONFIGS = ("demo_randomized", "demo_clean")
#: XPolicyLab's action profile for two six-joint arms with one gripper joint each (RoboTwin's
#: README: "arx_x5 matches RoboTwin's default aloha-agilex layout").
ENV_CFG_TYPE = "arx_x5"
#: RoboTwin's camera type for this robot: the stock field of view at 640 x 480.
CAMERA_TYPE = "Large_D435"
BOOT_TIMEOUT_S = 1500.0
#: :func:`boot` takes ``canonical``: under the coder harness ``play_episode`` sets it, and the scene
#: is presented in the canonical frame (``pyrualean.harness``).
CANONICAL_OPTION = True
#: :func:`boot` takes ``episode_end`` (:mod:`pyrualean.episode_end`): under ``finish`` the client does
#: not end a solved episode; it judges the scene when the program has finished.
EPISODE_END_OPTION = True


@dataclass(frozen=True)
class Cell:
    """One RoboTwin evaluation cell: a task name, a task config and an exact scene seed."""

    suite: str
    task: str
    seed: int
    max_episode_steps: int = 2000
    cuda_device: int | None = None

    @property
    def tag(self) -> str:
        return f"{self.task}_{self.suite.replace('demo_', '')}_s{self.seed}"


def add_cell_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--task", required=True, help="RoboTwin task name, e.g. click_bell")
    parser.add_argument(
        "--suite",
        default="demo_randomized",
        help="RoboTwin task config (demo_randomized = the evaluation setting)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=100000,
        help="exact scene seed; one the client's expert check passes (from 100000 on)",
    )


def cell_from_args(args: argparse.Namespace) -> Cell:
    return Cell(
        suite=str(args.suite),
        task=str(args.task),
        seed=int(args.seed),
        cuda_device=getattr(args, "cuda_device", None),
    )


def add_boot_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--source-root",
        default=os.environ.get("ROBOTWIN_SOURCE_ROOT"),
        help="RoboTwin checkout, XPolicyLab inside (default: $ROBOTWIN_SOURCE_ROOT)",
    )
    parser.add_argument(
        "--sam3-endpoint",
        default=os.environ.get("PYRUALEAN_SAM3_ENDPOINT"),
        help="http://host:port of a SAM3 service (default: $PYRUALEAN_SAM3_ENDPOINT; "
        "without one SAM3 is loaded in this process)",
    )


def boot_options(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "source_root": getattr(args, "source_root", None),
        "sam3_endpoint": getattr(args, "sam3_endpoint", None),
    }


def resolve_source_root(explicit: str | None = None) -> Path:
    value = explicit or os.environ.get("ROBOTWIN_SOURCE_ROOT")
    if not value:
        raise FileNotFoundError(
            "a RoboTwin checkout: pass --source-root or set ROBOTWIN_SOURCE_ROOT"
        )
    root = Path(value).expanduser().resolve()
    if not (root / "scripts" / "eval_policy_xpolicylab.py").is_file():
        raise FileNotFoundError(f"not a RoboTwin tree with its XPolicyLab client: {root}")
    if not (root / "XPolicyLab" / "client_server" / "ws" / "model_server.py").is_file():
        raise FileNotFoundError(f"the XPolicyLab submodule of {root} is not checked out")
    return root


def adapter_dir() -> Path:
    """This library's XPolicyLab adapter for RoboTwin (``policy/PyRUA_Lean_RoboTwin``)."""

    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / ADAPTER_DIR / "robotwin_client.py").is_file():
            return parent / ADAPTER_DIR
    raise FileNotFoundError(f"{ADAPTER_DIR} not found above {here}")


def _import_server(source: Path) -> None:
    """Make XPolicyLab's policy server importable in this process."""

    for entry in (str(source / "XPolicyLab"), str(source)):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _Client:
    """The evaluation client's process."""

    def __init__(self, proc: subprocess.Popen, bridge: Bridge, log: Any) -> None:
        self.proc, self.bridge, self.log = proc, bridge, log

    def alive(self) -> bool:
        return self.proc.poll() is None

    def stop(self) -> None:
        self.bridge.finish()
        try:
            self.proc.wait(timeout=90)
        except subprocess.TimeoutExpired:
            for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 10)):
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    os.killpg(self.proc.pid, sig)
                try:
                    self.proc.wait(timeout=wait)
                    break
                except subprocess.TimeoutExpired:
                    continue
        with contextlib.suppress(Exception):
            self.log.close()


def _sam3(endpoint: str | None, cell: Cell, env_only: bool) -> Any:
    if env_only:
        return None
    endpoint = endpoint or os.environ.get("PYRUALEAN_SAM3_ENDPOINT")
    if endpoint:
        from . import sam3_service

        return sam3_service.Remote(endpoint)
    from . import sam3_local

    return sam3_local.shared(cuda_device=cell.cuda_device)


def _toolkit(
    bridge: Bridge,
    cell: Cell,
    out_dir: Path,
    env_only: bool,
    sam3_endpoint: str | None,
    alive: Any = None,
    canonical: bool = False,
) -> RobotwinToolkit:
    toolkit = RobotwinToolkit(
        BridgeEnv(bridge, alive), _sam3(sam3_endpoint, cell, env_only), out_dir, canonical=canonical
    )
    (out_dir / "frame.json").write_text(
        json.dumps(
            {
                "frame": "canonical" if toolkit.shift is not None else "robotwin",
                "shift": toolkit.shift.to_json() if toolkit.shift is not None else None,
                "robotwin_table_z": round(float(toolkit.native_table_z), 5),
                "table_z": round(float(toolkit.table_z), 5),
            },
            indent=1,
        )
        + "\n"
    )
    return toolkit


def _log_tail(path: Path, lines: int = 12) -> str:
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def boot(
    cell: Cell,
    out_dir: Path,
    *,
    env_only: bool = False,
    source_root: str | None = None,
    sam3_endpoint: str | None = None,
    bridge: Bridge | None = None,
    boot_timeout_s: float = BOOT_TIMEOUT_S,
    camera_type: str | None = CAMERA_TYPE,
    client_python: str | None = None,
    canonical: bool = False,
    episode_end: str = "evaluator",
    **_: Any,
) -> tuple[RobotwinToolkit, list[Any]]:
    """Start the policy server and RoboTwin's evaluation client; return ``(toolkit, daemons)``.

    With ``bridge`` nothing is started: the client is already talking to a policy server that
    serves that bridge (XPolicyLab started both; the adapter's ``model.py`` runs the episode).
    ``env_only`` leaves SAM3 out (enough to dump a task card and to move).  ``canonical``
    presents the scene in the canonical frame (the coder harness).  ``episode_end`` is the protocol
    (:mod:`pyrualean.episode_end`): the client is told it, and refused if it runs another.
    """

    from ..episode_end import check_episode_end

    check_episode_end(episode_end)
    out_dir.mkdir(parents=True, exist_ok=True)
    if bridge is not None:
        bridge.first_obs(boot_timeout_s)
        check_client_episode_end(bridge, episode_end)
        return _toolkit(bridge, cell, out_dir, env_only, sam3_endpoint, canonical=canonical), []
    source = resolve_source_root(source_root)
    _import_server(source)
    bridge = Bridge()
    port = _free_port()
    server = serve(bridge, "127.0.0.1", port)
    daemons: list[Any] = [server]
    log_path = out_dir / "robotwin_eval_client.log"
    try:
        gpu = 0 if cell.cuda_device is None else int(cell.cuda_device)
        additional_info = "ckpt_name=pyrualean,action_type=joint"
        cmd = [
            client_python or os.environ.get("ROBOTWIN_CLIENT_PYTHON") or sys.executable,
            str(adapter_dir() / "robotwin_client.py"),
            "--bench_name", "RoboTwin",
            "--task_name", cell.task,
            "--env_cfg_type", ENV_CFG_TYPE,
            "--policy_name", POLICY_NAME,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--protocol", "ws",
            "--eval_batch", "false",
            "--root_dir", str(source),
            "--device_id", str(gpu),
            "--additional_info", additional_info,
            "--seed", "0",
            "--task_config", cell.suite,
            "--test_num", "1",
        ]  # fmt: skip
        env = dict(os.environ)
        env.update(
            CUDA_VISIBLE_DEVICES=str(gpu),
            PYTHONUNBUFFERED="1",
            PYRUALEAN_ROBOTWIN_START_SEED=str(int(cell.seed)),
            PYRUALEAN_ROBOTWIN_DEPTH="1",
            PYRUALEAN_ROBOTWIN_CAMERAS=str(camera_type or ""),
        )
        env[EPISODE_END_VAR] = episode_end
        env.pop("ROBOTWIN_EVAL_ARGS_FILE", None)
        log = open(log_path, "ab")  # noqa: SIM115 - lives with the client
        proc = subprocess.Popen(  # noqa: S603 - RoboTwin's own client, fixed arguments
            cmd, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        client = _Client(proc, bridge, log)
        daemons.append(client)
        (out_dir / "host.json").write_text(
            json.dumps(
                {
                    "source": str(source),
                    "port": port,
                    "seed": cell.seed,
                    "camera_type": camera_type,
                    "episode_end": episode_end,
                    "cmd": cmd,
                },
                indent=1,
            )
            + "\n"
        )
        try:
            first = bridge.first_obs(
                boot_timeout_s, alive=lambda: client.alive() and server.error is None
            )
        except RuntimeError as exc:
            raise RuntimeError(f"{exc}\n--- {log_path.name} ---\n{_log_tail(log_path)}") from exc
        status = status_of(first)
        (out_dir / "client_status.json").write_text(
            json.dumps({k: v for k, v in status.items() if k != "measured"}, indent=1) + "\n"
        )
        seed = status.get("seed")
        if seed is not None and int(seed) != int(cell.seed):
            raise RuntimeError(
                f"RoboTwin's client started seed {seed}, not {cell.seed}: it skipped seed "
                f"{cell.seed} of {cell.task} in this tree"
            )
        check_client_episode_end(bridge, episode_end)
        toolkit = _toolkit(
            bridge, cell, out_dir, env_only, sam3_endpoint, alive=client.alive, canonical=canonical
        )
        # what the task's check reads that its instruction may not say (open_laptop's arm; the
        # client sends it under finish only): the card states it
        toolkit.task_facts = status.get("task_facts") or None
    except BaseException:
        for daemon in reversed(daemons):
            with contextlib.suppress(Exception):
                daemon.stop()
        raise
    return toolkit, daemons


def make_backend(toolkit: RobotwinToolkit) -> RobotwinBackend:
    return RobotwinBackend(toolkit)


def _fmt(values: Any) -> str:
    return "[" + ", ".join(f"{float(v):.3f}" for v in values) + "]"


def dump_card(toolkit: RobotwinToolkit, cell: Cell, out_dir: Path, robot: str = ROBOT) -> TaskCard:
    """Write ``card.json`` plus the step-0 images and return the card.

    RoboDojo's card in the terms ``move_to`` takes (both arms' initial grasp points, gripper
    angles and openings, the task's own native-action budget) plus what RoboDojo's card need
    not say because it is a constant there: the height of this scene's table, measured from
    the head camera's first depth image.  Nothing privileged (no object poses).

    A toolkit in the canonical frame (the coder harness) has the table where RoboDojo's is; its
    card has the station's numbers instead (``station``: the arms, their bases, the grippers,
    the cameras, the reach, judging ``"sim"``), and no table-height line.
    """

    record = toolkit.state.records[0]
    raw = record["state"]
    card_dir = out_dir / "card"
    card_dir.mkdir(exist_ok=True)
    images: dict[str, str] = {}
    for camera in CAMERAS:
        source = toolkit.state.artifact_path(f"{camera}.png", step=0)
        if source.is_file():
            target = card_dir / f"{camera}.png"
            shutil.copyfile(source, target)
            images[camera] = str(target)
    facts: dict[str, Any] = {}
    for arm in kin.ARMS:
        start = _arm_state(raw, arm)
        facts[f"{arm} arm initial grasp point [x, y, z]"] = f"{_fmt(start.tcp_pos)} m"
        facts[f"{arm} gripper initial pitch / yaw / roll"] = (
            f"{round(start.pitch)} / {round(start.yaw)} / {round(start.roll)} deg"
        )
        facts[f"{arm} gripper opening"] = f"{start.gripper:.2f} (1 = open, 0 = closed)"
    canonical = getattr(toolkit, "shift", None) is not None
    if not canonical:
        facts["table surface height (this scene)"] = f"z = {toolkit.table_z:.3f} m"
    try:
        budget = int(toolkit._status().get("step_limit"))
    except (TypeError, ValueError):
        budget = cell.max_episode_steps
    facts["native action budget"] = f"{budget} (a motion call spends one or more)"
    station = None
    if canonical:
        from ..harness import station_from_modules
        from . import robotwin_dojo_tools as tools

        station = station_from_modules(
            record.get("cameras"),
            {arm: raw.get(f"{arm}_arm_joint_state") for arm in kin.ARMS},
            kinematics=kin,
            tools=tools,
            camera_names=CAMERAS,
        ).to_json()
    card = TaskCard(
        suite=cell.suite,
        task=cell.task,
        seed=cell.seed,
        task_language=record["instruction"],
        object_names=[],
        images=images,
        max_env_steps=budget,
        robot=robot,
        facts=facts,
        station=station,
        # the canonical frame's shift: the judging lines of some tasks name this episode's heights
        frame=toolkit.shift.to_json() if canonical else None,
        task_facts=getattr(toolkit, "task_facts", None) or None,
    )
    (out_dir / "card.json").write_text(card.to_json() + "\n", encoding="utf-8")
    return card


__all__ = [
    "CAMERA_TYPE",
    "CANONICAL_OPTION",
    "Cell",
    "ENV_CFG_TYPE",
    "EPISODE_END_OPTION",
    "POLICY_NAME",
    "ROBOT",
    "TASK_CONFIGS",
    "adapter_dir",
    "add_boot_args",
    "add_cell_args",
    "boot",
    "boot_options",
    "cell_from_args",
    "dump_card",
    "make_backend",
    "resolve_source_root",
]
