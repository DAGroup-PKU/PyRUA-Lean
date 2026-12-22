# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0


"""Serialize SDK calls from the CLI, MCP and agent threads on one session owner."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Event
from typing import Any

from .._backend import EpisodeFinished, ToolError

MOTIONS = {"move", "hold", "grasp", "release"}


def _arm_view(arm):
    # The Clean model view already uses the action representation.
    arm = dict(arm)
    if "control_pose" in arm:
        from uni_robot_agent.tools.gripper.pose import quaternion_to_rpy

        control = arm.pop("control_pose")
        arm["pose"] = [*control["position"], *quaternion_to_rpy(control["quaternion"]).tolist()]
    return arm


class UniBackend:
    def __init__(self, config, info, out_dir):
        self.info = info
        self.profile = config.tool_profile
        self.instruction = info.metadata.get("instruction") or info.task
        self.cameras = tuple(c.name for c in info.environment.cameras)
        self.frames = out_dir / "frames"
        self.states: dict[int, dict[str, Any]] = {}
        self.steps = 0
        self.verdict: bool | None = None
        self.cancelled = Event()
        self.closed = False
        self.session = None
        self.owner = ThreadPoolExecutor(1, thread_name_prefix="uni-session")
        try:
            self.owner.submit(self._start, config).result()
        except BaseException:
            self.close()
            raise

    def _start(self, config):
        from uni_robot_agent import Session

        self.session = Session(config).start()
        self.schemas = {s["name"]: s["input_schema"] for s in self.session.tools.list()}
        required = {"move", "hold", "capture_scene", "finish"}
        if self.profile == "direct":
            required.update(("grasp", "release"))
        missing = required.difference(self.schemas)
        if missing:
            raise ValueError(f"Missing Uni tools: {sorted(missing)}")
        locate = self.schemas.get("locate", {}).get("properties", {})
        self.methods = tuple(locate.get("method", {}).get("enum", ()))
        target = self.schemas["move"]["properties"]["targets"]["items"]["properties"]
        self.gaps = {}
        if "gripper_opening_m" in target:
            models = self.info.environment.metadata["gripper_opening_models"]
            self.gaps = {arm: model["max_opening_m"] for arm, model in models.items()}
        self._execute("capture_scene", {})
        if self.steps or self.states[0]["ended"]:
            raise ValueError("Expected a fresh Uni episode at step zero")

    def _record(self, payload, images):
        state = payload["state"]
        step = int(state["native_steps"])
        if step < self.steps:
            raise ToolError("state", "Stale observation returned by Uni")
        self.steps = step
        calibration = payload.get(
            "camera_calibration", payload.get("observation", {}).get("cameras", {})
        )
        self.states[step] = {
            "task": self.instruction,
            "step": step,
            "ended": state["ended"],
            "arms": {k: _arm_view(v) for k, v in state["arms"].items()},
            "snapshot_id": payload.get("snapshot_id") or "",
            "cameras": tuple(im.name for im in images if im.name in self.cameras),
            "calibration": {
                k: {
                    key: v[key]
                    for key in ("image_size", "intrinsic_K", "T_world_from_optical", "calibration")
                    if key in v
                }
                for k, v in calibration.items()
            },
        }
        for im in images:
            if im.name in self.cameras:
                path = self.image_path(im.name, step)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(im.data)

    def image_path(self, camera, step):
        # Labels come from external services. Keep them out of file paths.
        return self.frames / str(step) / f"camera-{self.cameras.index(camera)}.png"

    def _state(self, step=-1):
        current = self.steps if step == -1 else step
        if current not in self.states:
            raise ToolError("state", f"No observation recorded at native step {current}")
        return self.states[current]

    def artifact(self, name: str, step: int = -1) -> bytes:
        state = self._state(step)
        if name not in state["cameras"]:
            raise ToolError(
                "artifact", f"No {name!r} image at step {state['step']}. Try capture()."
            )
        return self.image_path(name, state["step"]).read_bytes()

    def env_steps(self):
        return self.steps

    def solved(self):
        return self.verdict

    def cancel(self):
        # SDK cancellation does not interrupt a running motion. Never replay it.
        self.cancelled.set()

    def execute_tool(self, name, input_dict):
        return self.owner.submit(self._execute, name, input_dict).result()

    def _metric_targets(self, targets):
        # RoboLab and RoboDojo control pad gap in metres. Keep the same
        # normalized API for policies while leaving explicit metric goals intact.
        result = []
        for item in targets:
            target = dict(item)
            if "gripper" in target:
                amount = target.pop("gripper")
                arm = target.get("arm")
                if (
                    "gripper_opening_m" in target
                    or arm not in self.gaps
                    or type(amount) not in (int, float)
                    or not 0 <= amount <= 1
                ):
                    raise ToolError("move", "Use one opening per known arm, with gripper in [0,1]")
                target["gripper_opening_m"] = amount * self.gaps[arm]
            result.append(target)
        return result

    def _execute(self, name, args):
        if name == "view_env_state":
            return {"state": deepcopy(self._state(**args))}
        if name not in MOTIONS | {"capture_scene", "locate"} or name not in self.schemas:
            raise ToolError(name, "Unavailable for this episode")
        if self.cancelled.is_set():
            raise EpisodeFinished("cancelled")
        if name in MOTIONS and self._state()["ended"]:
            raise EpisodeFinished("truncated")
        if name == "move" and self.gaps:
            args = {**args, "targets": self._metric_targets(args["targets"])}
        try:
            output = self.session.tools.call(name, args)
            data = output.to_dict(for_model=True)
            if data.get("execution_uncertain"):
                self.cancel()
            if not output.success or output.error:
                if name in MOTIONS and not data.get("no_execution") and not self.cancelled.is_set():
                    # A rejected motion can still have advanced the simulator.
                    self._execute("capture_scene", {})
                raise ToolError(name, output.error or "Uni tool failed")
            if name == "locate":
                return {
                    k: v
                    for k, v in data.items()
                    if k not in ("camera_calibration", "observation_path")
                }
            self._record(data, output.images)
        except ToolError:
            raise
        except Exception as exc:
            if name in MOTIONS:
                self.cancel()
            raise ToolError(name, str(exc)) from exc
        feedback = data.get("feedback", {})
        result = {
            "feedback": feedback,
            "step": self.steps,
            "image_error": data.get("artifact_error"),
            "targets_reached": feedback.get("targets_reached"),
            "stop_reason": feedback.get("stop_reason"),
        }
        return {"state": deepcopy(self._state()), "log": {"result": result}}

    def _finish(self, claim):
        if self.session is None:
            return
        try:
            if claim and not self.cancelled.is_set() and not self._state()["ended"]:
                status = claim.get("status")
                if status == "stuck":
                    status = "give_up"
                allowed = self.schemas["finish"]["properties"]["status"]["enum"]
                if status in allowed:
                    submitted = self.session.tools.call(
                        "finish", {"status": status, "summary": claim["summary"]}
                    )
                    if not submitted.success:
                        raise ToolError("finish", submitted.error or "Submission failed")
        finally:
            result = self.session.finish()
            if result is not None:
                self.verdict = result.task_success if result.accepted else None
        if result is None or not result.accepted:
            raise ToolError("finish", getattr(result, "failure_category", None) or "No verdict")

    def conclude_with_claim(self, claim):
        if self.closed:
            return
        self.closed = True
        try:
            self.owner.submit(self._finish, claim).result()
        finally:
            self.owner.shutdown()

    def close(self):
        self.conclude_with_claim(None)
