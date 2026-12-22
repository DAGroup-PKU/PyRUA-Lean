# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""List admitted RoboUse tasks or exercise a fresh Uni simulation without an LLM.

The probe consumes one episode, captures RGB, holds for two commands and reads
the final native verdict. An unsolved task is an expected result of this probe.
"""

import json
from pathlib import Path

from pyrualean.hosts import uni
from pyrualean.hosts.common import stop_all
from pyrualean.robots import get_adapter


def catalog():
    from robouse.tasks import bundled_tasks_root
    from uni_robot_agent.integrations.robouse.deployment import profile_for
    from uni_robot_agent.integrations.robouse.tasks import load
    from uni_robot_agent.integrations.robouse.worker_tasks import GPU_TASKS

    root = bundled_tasks_root()
    tasks = {}
    for file in sorted(root.rglob("task.md")):
        try:
            task, _, _ = load(file.parent)
        except ValueError:
            continue
        tasks[file.parent.relative_to(root).as_posix()] = profile_for(task.spec)
    return {"bundled": tasks, "external_gpu_ids": GPU_TASKS}


def write_worker_probes(root):
    """Generate smoke-test inputs only, without touching any benchmark assets."""
    from uni_robot_agent.integrations.robouse.worker_tasks import GPU_TASKS

    root.mkdir(parents=True, exist_ok=False)
    for sim, names in GPU_TASKS.items():
        for task in names:
            directory = root / task
            directory.mkdir()
            (directory / "task.md").write_text(
                f"""---
schema_version: '1.3'
task:
  name: robouse/{task}
  description: 'Lean simulated worker smoke test'
robouse:
  id: {task}
  backend: gpu
  sim: {sim}
  env: {task}
  seed: 0
---
Exercise the {task} simulation.
""",
                encoding="utf-8",
            )


def check_rgb(camera, image):
    if image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise RuntimeError(f"Invalid RGB image for {camera}: {image.shape}")
    if (image == image[0, 0]).all():
        raise RuntimeError(f"Uniform RGB image for {camera}: {image.shape}")
    return image.shape


def add_arguments(parser):
    parser.add_argument("--out", required=True, type=Path, help="New episode directory")
    uni.add_cell_args(parser)
    uni.add_boot_args(parser)


def probe(args):
    cell = uni.cell_from_args(args)
    options = uni.boot_options(args)
    uni.validate_options(cell, **options)
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError(f"--out needs a new directory: {out}")
    out.mkdir(parents=True)
    backend, servers = uni.boot(cell, out, **options)
    try:
        adapter = uni.bind_adapter(get_adapter("uni_gripper"), backend)
        card = uni.dump_card(backend, cell, out)
        robot = adapter.robot_cls(backend)
        before = robot.state().step
        motion = robot.hold(2)
        scene = robot.capture()
        if scene.step != before + 2 or scene.step != motion.state.step:
            raise RuntimeError("Expected motion to step physics and capture to preserve the step")
        images = {c: check_rgb(c, robot.image(c)) for c in scene.cameras}
        if set(images) != set(adapter.cameras):
            raise RuntimeError("Missing camera views after capture")
        backend.conclude_with_claim(None)
        report = dict(
            suite=card.suite,
            task=card.task,
            seed=card.seed,
            profile=backend.profile,
            cameras=images,
            arms=list(scene.arms),
            steps=scene.step,
            task_success=backend.solved(),
        )
        (out / "probe.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report))
    finally:
        stop_all(backend, servers)
