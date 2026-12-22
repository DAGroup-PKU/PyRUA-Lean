# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0


"""Own one local simulation server for the lifetime of one Lean host."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import uuid
from pathlib import Path


def robouse_args(task, worker_python, python):
    from robouse.tasks import bundled_tasks_root
    from uni_robot_agent.integrations.robouse.deployment import CAMERAS
    from uni_robot_agent.integrations.robouse.tasks import load
    from uni_robot_agent.integrations.robouse.worker_tasks import family

    path = Path(task).expanduser()
    if not path.is_absolute():
        path = bundled_tasks_root() / path
    native, _, _ = load(path)
    spec = native.spec
    backend, sim = spec["backend"], spec.get("sim")
    cameras = (
        (["scene", "close"] if sim == "isaaclab" else ["scene", "front"])
        if sim
        else CAMERAS[backend]
    )

    argv = ["--task-dir", str(path.resolve()), "--backend", backend, "--cameras", *cameras]
    if sim:
        argv.extend(["--sim", sim])
    if family(spec):
        argv.extend(["--worker-python", str(Path(worker_python or python).expanduser().absolute())])
    elif worker_python:
        raise ValueError("--worker-python is for RoboCasa, ManiSkill and GPU workers")

    return backend, argv


# The launcher owns host, port, output, identity and task. Limit the JSON file to
# the native preparation parameters of the selected integration.
NATIVE_OPTIONS = {
    "libero_plus": {"native_root", "init_state_index", "settle_steps", "max_steps"},
    "libero_pro": {"native_root", "init_state_index", "settle_steps", "max_steps"},
    "robotwin": {"native_root", "instruction_type", "max_steps"},
    "rmbench": {"native_root", "instruction_type", "max_steps"},
    "calvin": {
        "native_root",
        "benchmark_root",
        "scene",
        "initial_state",
        "scene_reset",
        "no_egl",
        "max_steps",
    },
    "robodojo": {"native_root", "layout", "layout_sha256", "no_camera_calibration"},
    "robolab": {"instruction_type", "device", "record_video", "compact_gpu_buffers"},
}


def native_args(cell, options):
    name = cell.integration
    if name not in NATIVE_OPTIONS or not cell.task:
        raise ValueError("Choose a supported native simulation and supply --task")
    if not isinstance(options, dict) or set(options) - NATIVE_OPTIONS[name]:
        raise ValueError(f"Allowed {name} preparation settings: {sorted(NATIVE_OPTIONS[name])}")
    if name != "robolab" and not options.get("native_root"):
        raise ValueError("Missing native_root in --native-config")
    args = ["--task", str(cell.task)]
    if name.startswith("libero_"):
        if not cell.suite:
            raise ValueError("LIBERO requires --suite")
        args.extend(["--suite", cell.suite])
    elif name in ("robotwin", "rmbench") and cell.suite:
        args.extend(["--task-config", cell.suite])
    elif cell.suite:
        raise ValueError(f"{name} does not accept --suite")
    if name == "calvin" and (
        not options.get("benchmark_root")
        or bool(options.get("initial_state")) == bool(options.get("scene_reset"))
    ):
        raise ValueError("CALVIN needs benchmark_root and either initial_state or scene_reset")
    if name == "robodojo":
        if (
            cell.seed not in (0, None)
            or not options.get("layout")
            or not options.get("layout_sha256")
        ):
            raise ValueError("RoboDojo requires seed 0, layout and layout_sha256")
    if name == "robolab":
        args.append("--headless")
    for key, value in options.items():
        flag = "--" + key.replace("_", "-")
        if key in {
            "scene_reset",
            "no_egl",
            "no_camera_calibration",
            "record_video",
            "compact_gpu_buffers",
        }:
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be a boolean")
            if value:
                args.append(flag)
        elif type(value) in (str, int):
            if key in {"native_root", "benchmark_root", "initial_state", "layout"}:
                value = Path(value).expanduser().resolve()
            args.extend([flag, str(value)])
        else:
            raise ValueError(f"Invalid {key}")
    return args


class LocalServer:
    def __init__(
        self, cell, out_dir, *, task=None, config=None, depth=False, worker_python=None, python=None
    ):
        python = str(python or sys.executable)
        out_dir = out_dir.resolve()
        if "/" in python:
            python = str(Path(python).expanduser().absolute())
        name = cell.integration
        backend = cwd = None
        if task:
            backend, params = robouse_args(task, worker_python, python)
        else:
            options = json.loads(Path(config).read_text(encoding="utf-8"))
            params = native_args(cell, options)
            if depth and options.get("no_camera_calibration"):
                raise ValueError("Depth requires camera calibration")
            if name == "calvin":
                # CALVIN's URDF reader opens robot meshes relative to data/.
                cwd = Path(options["native_root"]).expanduser().resolve() / "data"
        entry = "environment.server" if name in ("robouse", "robodojo", "robolab") else "server"
        module = f"uni_robot_agent.integrations.{name}.{entry}"
        self.run_id = uuid.uuid4().hex
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"

        argv = [
            python,
            "-m",
            module,
            *params,
            "--output-dir",
            str(out_dir / "environment"),
            "--run-id",
            self.run_id,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        if name == "robolab":
            if depth:
                raise ValueError("RoboLab only provides RGB")
        elif not depth:
            argv.append("--no-depth")
        elif name != "robodojo":
            argv.append("--depth")
        if cell.seed is not None and name != "robodojo":
            argv.extend(["--seed", str(cell.seed)])
        if sys.platform == "darwin" and (
            backend == "libero" or name in ("libero_plus", "libero_pro")
        ):
            # Only change the renderer in the isolated pinned simulator process.
            argv[1:3] = [str(Path(__file__).with_name("uni_libero_mac.py")), module]
        log = out_dir / "environment.log"
        with log.open("wb") as stream:
            self.proc = subprocess.Popen(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 600
            while self.proc.poll() is None:
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Uni startup timed out, see {log}")
                try:
                    with socket.create_connection(("127.0.0.1", port), timeout=1):
                        return
                except OSError:
                    time.sleep(0.2)
            raise RuntimeError(f"Uni exited ({self.proc.returncode}) during startup, see {log}")
        except BaseException:
            self.stop()
            raise

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
