# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""A RoboDojo toolkit that needs nothing but an environment.

RPent's ``RoboDojoToolkit`` wraps RPent's simulator bridge and records RPent's artifacts.  Under
RoboDojo's own evaluation client there is no RPent: there is an observation (three colour
images and the robot's state, with a depth image and the cameras' matrices when the client's
configuration switches them on) and an action that takes joint targets.
:class:`NativeToolkit` is what the robot class needs on top of that and no more: the tools of
:mod:`.robodojo_tools` (through the depth image where the observation has one, from colour
alone where it has not), ``segment``, the recorded steps (``view_env_state``, the images and
the cameras' calibration of each step) and the envelope RPent's toolkit wraps a
state-changing tool's result in, which :func:`pyrualean._backend.unwrap` reads.

``env`` is anything with ``get_obs() -> dict`` (``vision`` / ``state`` / ``instruction``),
``step(action) -> (obs, reward, done, info)`` with ``info["status"]`` holding ``step`` and
``step_limit``, and ``get_status()``.  ``sam3_client`` segments an image by words or by a pixel
(RPent's ``Sam3Client`` interface).
"""

from __future__ import annotations

import base64
import io
import threading
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from . import robodojo_tools as tools

CAMERAS = ("cam_head", "cam_left_wrist", "cam_right_wrist")
STATEFUL = frozenset({"move_pose", "move_both", "grip", "grip_both", "home"})


class Cancelled(Exception):
    """The episode was stopped while a tool was running."""


class _Primitives:
    """What the tools of :mod:`.robodojo_tools` are bound to."""

    def __init__(self, env: Any, sam3_client: Any, colour_only: bool = True) -> None:
        self.env = env
        self.sam3_client = sam3_client
        #: no depth image is read, even where the observation has one
        self.colour_only = colour_only
        self._last_obs: dict[str, Any] | None = None
        self.cancelled = threading.Event()

    def _check_cancelled(self) -> None:
        if self.cancelled.is_set():
            raise Cancelled()


def _png(image: Any) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(np.asarray(image)[..., :3].astype(np.uint8)).save(buffer, format="PNG")
    return buffer.getvalue()


def _plain(value: Any) -> Any:
    """A state entry as plain lists and numbers (it is written to JSON and read back)."""

    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class Steps:
    """The recorded steps of an episode: the state in memory, the images on disk."""

    def __init__(self, out_dir: Path) -> None:
        self.root = Path(out_dir) / "steps"
        self.root.mkdir(parents=True, exist_ok=True)
        self.records: list[dict[str, Any]] = []

    def record(self, obs: dict[str, Any], status: dict[str, Any]) -> int:
        step = len(self.records)
        folder = self.root / f"{step:04d}"
        folder.mkdir(exist_ok=True)
        for name, cam in (obs.get("vision") or {}).items():
            color = (cam or {}).get("color")
            if color is not None:
                (folder / f"{name}.png").write_bytes(_png(color))
        try:
            spent = int(status.get("step", 0)) >= int(status.get("step_limit", 1 << 30))
        except (TypeError, ValueError):
            spent = False
        cameras = {}
        for name, cam in (obs.get("vision") or {}).items():
            cam = cam or {}
            pose = tools.extrinsic_of(cam)
            if cam.get("intrinsic_matrix") is None and pose is None:
                continue  # an observation without calibration: nothing to record
            cameras[name] = {
                "shape": _plain(cam.get("shape")),
                "has_depth": tools.depth_image(cam) is not None,
                "intrinsic_matrix": _plain(cam.get("intrinsic_matrix")),
                "extrinsic_matrix": _plain(pose),
            }
        self.records.append(
            {
                "state": _plain(obs.get("state") or {}),
                "instruction": str(obs.get("instruction") or obs.get("instructions") or ""),
                "truncated": bool(spent or status.get("over")),
                "cameras": cameras,
            }
        )
        return step

    def index(self, step: int) -> int:
        if not self.records:
            raise IndexError("no step recorded")
        index = len(self.records) + step if step < 0 else step
        if not 0 <= index < len(self.records):
            raise IndexError(f"step {step} is not recorded (0 .. {len(self.records) - 1})")
        return index

    def artifact_path(self, name: str, step: int = -1) -> Path:
        return self.root / f"{self.index(step):04d}" / name

    def load_bytes(self, name: str, step: int = -1) -> bytes:
        return self.artifact_path(name, step).read_bytes()


def segment(
    primitives: Any, text_prompt: str, camera: str = "cam_head", min_score: float = 0.2
) -> dict[str, Any]:
    """Segment an object by words in the current image of one camera (RPent's tool, as is)."""

    obs = tools._obs(primitives)
    cam = (obs.get("vision") or {}).get(camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return {"error": "sam3_client not configured"}
    res = sam3.segment(color, text_prompt=text_prompt, min_score=float(min_score))
    if not res.found:
        return {"camera": camera, "found": False, "text_prompt": text_prompt}
    mask = np.asarray(res.mask, dtype=bool)
    rows, cols = np.nonzero(mask)
    count = int(rows.size)
    return {
        "camera": camera,
        "found": True,
        "score": float(res.score) if res.score is not None else None,
        "box_px": [float(v) for v in res.box] if res.box is not None else None,
        "mask_shape": list(mask.shape),
        "mask_bits_b64": base64.b64encode(np.packbits(mask).tobytes()).decode("ascii"),
        "mask_moments": [count, int(rows.sum()), int(cols.sum())],
        "centroid_rc": [int(rows.sum()) // count, int(cols.sum()) // count] if count else None,
    }



def _shared_perception_host(primitives: Any) -> Any:
    """Lazily bind ``perception.bridge_spec.SharedPerceptionHost`` to ``primitives``."""
    host = getattr(primitives, "_shared_perception_host", None)
    if host is not None:
        return host
    from ..perception.bridge_spec import SharedPerceptionHost

    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        raise RuntimeError("sam3_client not configured")
    host = SharedPerceptionHost(sam3)
    primitives._shared_perception_host = host
    return host


def _camera_rgb_ke(primitives: Any, camera: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Return ``(rgb_u8, K_3x3, E_4x4, state_dict)`` for ``camera`` using only observation RGB + robot state."""
    from . import robodojo_sight as sight

    obs = tools._obs(primitives)
    cam = (obs.get("vision") or {}).get(camera)
    if cam is None:
        raise KeyError(f"camera {camera!r} not in observation")
    color = cam.get("color")
    if color is None:
        raise RuntimeError("camera color image missing")
    rgb = np.ascontiguousarray(np.asarray(color)[..., :3].astype(np.uint8))
    st = obs.get("state") or {}

    K_raw = cam.get("intrinsic_matrix")
    E_raw = tools.extrinsic_of(cam)
    if K_raw is not None and E_raw is not None:
        return rgb, np.asarray(K_raw, dtype=np.float64), np.asarray(E_raw, dtype=np.float64), st

    if camera == "cam_head":
        v = sight.head_view()
    elif camera in ("cam_left_wrist", "cam_right_wrist"):
        arm = "left" if camera == "cam_left_wrist" else "right"
        ee_pose = st.get(f"{arm}_ee_pose")
        if ee_pose is None:
            from . import robodojo_kinematics as kin

            joints = tools._joints(st, arm)
            ee_pose = kin.ee_pose_of(arm, joints)
        v = sight.wrist_view(ee_pose)
    else:
        raise ValueError(f"unsupported camera {camera!r}")

    K = np.array([[v.fx, 0.0, v.cx], [0.0, v.fy, v.cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    E = np.asarray(v.pose, dtype=np.float64)
    return rgb, K, E, st


def _robot_mask_for(
    camera: str,
    state: dict[str, Any],
    K: np.ndarray,
    E: np.ndarray,
    shape: tuple[int, int],
    *,
    pad_px: float = 4.0,
    scale: float = 0.85,
    between: bool = True,
) -> np.ndarray:
    from ..perception.robot_mask import compute_robot_mask

    return compute_robot_mask(
        camera,
        state,
        K=K,
        E=E,
        image_shape=shape,
        pad_px=pad_px,
        scale=scale,
        between=between,
    )


def segment_mask(
    primitives: Any,
    camera: str = "cam_head",
    text_prompt: str | None = None,
    points: list[list[float]] | None = None,
    point_labels: list[int] | None = None,
    box: list[float] | None = None,
    min_score: float = 0.1,
    multimask: bool = True,
) -> dict[str, Any]:
    """Return SAM3 binary masks as lossless PNG-base64 strings for current camera RGB."""
    import base64
    from PIL import Image

    obs = tools._obs(primitives)
    cam = (obs.get("vision") or {}).get(camera)
    if cam is None:
        return {"error": f"camera {camera!r} not in observation"}
    color = cam.get("color")
    if color is None:
        return {"error": "camera color image missing"}
    sam3 = getattr(primitives, "sam3_client", None)
    if sam3 is None:
        return {"error": "sam3_client not configured"}
    results = sam3.segment_masks(
        color,
        text_prompt=text_prompt,
        points=points,
        point_labels=point_labels,
        box=box,
        min_score=float(min_score),
        multimask=bool(multimask),
    )
    if not results:
        return {"camera": camera, "found": False, "scores": [], "masks_png_b64": []}
    scores: list[float] = []
    encoded: list[str] = []
    for sc, mask in results:
        buf = io.BytesIO()
        Image.fromarray((np.asarray(mask, dtype=np.uint8) * 255), mode="L").save(buf, format="PNG")
        scores.append(float(sc))
        encoded.append(base64.b64encode(buf.getvalue()).decode("ascii"))
    return {
        "camera": camera,
        "found": True,
        "score": scores[0],
        "scores": scores,
        "masks_png_b64": encoded,
    }


def robot_mask_tool(
    primitives: Any,
    camera: str = "cam_head",
    pad_px: float = 4.0,
    scale: float = 0.85,
    between: bool = True,
) -> dict[str, Any]:
    """Return exact capsule-projected robot self-occlusion mask as PNG-b64."""
    try:
        from ..perception.bridge_spec import encode_mask_b64

        rgb, K, E, st = _camera_rgb_ke(primitives, camera)
        m = _robot_mask_for(camera, st, K, E, rgb.shape[:2], pad_px=float(pad_px), scale=float(scale), between=bool(between))
        return {"camera": camera, "mask_png_b64": encode_mask_b64(m), "area_px": int(np.count_nonzero(m))}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"robot_mask failed: {exc}"}


def detect_candidates(
    primitives: Any,
    camera: str = "cam_head",
    exclude_robot: bool = False,
    robot_pad_px: float = 4.0,
    **params: Any,
) -> dict[str, Any]:
    """Run multi-candidate SAM3 + 3D spatial/geometric filtering via SharedPerceptionHost."""
    try:
        rgb, K, E, st = _camera_rgb_ke(primitives, camera)
        ign = (
            _robot_mask_for(camera, st, K, E, rgb.shape[:2], pad_px=float(robot_pad_px), between=True)
            if exclude_robot
            else None
        )
        host = _shared_perception_host(primitives)
        res = host.detect_candidates_rpc(rgb, K, E, params, ignore_mask=ign)
        res["camera"] = camera
        return res
    except Exception as exc:  # noqa: BLE001
        return {"error": f"detect_candidates failed: {exc}"}


def detect_changes(
    primitives: Any,
    camera: str = "cam_head",
    ref_step: int = 0,
    exclude_robot: bool = True,
    robot_pad_px: float = 6.0,
    **params: Any,
) -> dict[str, Any]:
    """DINOv2 dense patch change detection comparing current frame against recorded ``ref_step``."""
    try:
        from PIL import Image

        rgb_now, K, E, st_now = _camera_rgb_ke(primitives, camera)
        steps_obj = getattr(primitives, "_steps", None)
        if steps_obj is None:
            return {"error": "steps history not bound to primitives"}
        ref_idx = steps_obj.index(int(ref_step))
        ref_path = steps_obj.artifact_path(f"{camera}.png", step=ref_idx)
        rgb_ref = np.ascontiguousarray(np.asarray(Image.open(ref_path))[..., :3].astype(np.uint8))
        ign = None
        if exclude_robot:
            m_now = _robot_mask_for(camera, st_now, K, E, rgb_now.shape[:2], pad_px=float(robot_pad_px), between=True)
            st_ref = steps_obj.records[ref_idx].get("state") or {}
            m_ref = _robot_mask_for(camera, st_ref, K, E, rgb_ref.shape[:2], pad_px=float(robot_pad_px), between=True)
            ign = m_now | m_ref
        host = _shared_perception_host(primitives)
        res = host.detect_changes_rpc(rgb_now, rgb_ref, K, E, params, ignore_mask=ign)
        res["camera"] = camera
        return res
    except Exception as exc:  # noqa: BLE001
        return {"error": f"detect_changes failed: {exc}"}


def servo_align(
    primitives: Any,
    camera: str = "cam_left_wrist",
    exclude_robot: bool = True,
    robot_pad_px: float = 4.0,
    **params: Any,
) -> dict[str, Any]:
    """Discrete planar visual servoing error computation via SharedPerceptionHost."""
    try:
        rgb, K, E, st = _camera_rgb_ke(primitives, camera)
        ign = (
            _robot_mask_for(camera, st, K, E, rgb.shape[:2], pad_px=float(robot_pad_px), between=False)
            if exclude_robot
            else None
        )
        host = _shared_perception_host(primitives)
        res = host.servo_align_rpc(rgb, K, E, params, ignore_mask=ign)
        res["camera"] = camera
        return res
    except Exception as exc:  # noqa: BLE001
        return {"error": f"servo_align failed: {exc}"}


def verify_in_hand(
    primitives: Any,
    camera: str = "cam_left_wrist",
    arm: str | None = None,
    tcp_xyz: list[float] | None = None,
    exclude_robot: bool = True,
    robot_pad_px: float = 2.0,
    **params: Any,
) -> dict[str, Any]:
    """In-hand visual grasp verification via SharedPerceptionHost."""
    try:
        rgb, K, E, st = _camera_rgb_ke(primitives, camera)
        if tcp_xyz is None:
            use_arm = arm or ("left" if camera == "cam_left_wrist" else ("right" if camera == "cam_right_wrist" else "left"))
            tcp_pos = tools._tcp(use_arm, tools._joints(st, use_arm))
            tcp_xyz = [float(v) for v in tcp_pos[:3]]
        ign = (
            _robot_mask_for(camera, st, K, E, rgb.shape[:2], pad_px=float(robot_pad_px), between=False)
            if exclude_robot
            else None
        )
        host = _shared_perception_host(primitives)
        res = host.verify_in_hand_rpc(rgb, K, E, [float(v) for v in tcp_xyz[:3]], params, ignore_mask=ign)
        res["camera"] = camera
        return res
    except Exception as exc:  # noqa: BLE001
        return {"error": f"verify_in_hand failed: {exc}"}


def verify_slot_occupancy(
    primitives: Any,
    camera: str = "cam_head",
    **params: Any,
) -> dict[str, Any]:
    """Batch DINOv2 slot occupancy verification via SharedPerceptionHost."""
    try:
        rgb, K, E, _ = _camera_rgb_ke(primitives, camera)
        host = _shared_perception_host(primitives)
        res = host.verify_slot_occupancy_rpc(rgb, K, E, params)
        res["camera"] = camera
        return res
    except Exception as exc:  # noqa: BLE001
        return {"error": f"verify_slot_occupancy failed: {exc}"}


def embed_regions(
    primitives: Any,
    camera: str = "cam_head",
    **params: Any,
) -> dict[str, Any]:
    """Batch DINOv2 region embedding via SharedPerceptionHost."""
    try:
        rgb, _, _, _ = _camera_rgb_ke(primitives, camera)
        host = _shared_perception_host(primitives)
        res = host.embed_regions_rpc(rgb, params)
        res["camera"] = camera
        return res
    except Exception as exc:  # noqa: BLE001
        return {"error": f"embed_regions failed: {exc}"}


def match_photo_gallery(
    primitives: Any,
    camera: str = "cam_head",
    **params: Any,
) -> dict[str, Any]:
    """Match an image bbox against a cached static photo gallery using DINOv2."""
    try:
        rgb, _, _, _ = _camera_rgb_ke(primitives, camera)
        host = _shared_perception_host(primitives)
        res = host.match_photo_gallery_rpc(rgb, params)
        res["camera"] = camera
        return res
    except Exception as exc:  # noqa: BLE001
        return {"error": f"match_photo_gallery failed: {exc}"}


class NativeToolkit:
    """The robot's tools over a bare environment, with the steps they record."""

    def __init__(
        self,
        env: Any,
        sam3_client: Any,
        out_dir: Path,
        verdict: Callable[[], bool] | None = None,
        colour_only: bool | None = None,
    ) -> None:
        obs = env.get_obs()
        if colour_only is None:
            # what the observation offers decides: depth where the client sends it
            head = (obs.get("vision") or {}).get("cam_head") or {}
            colour_only = tools.depth_image(head) is None
        self._primitives = _Primitives(env, sam3_client, colour_only)
        self.state = Steps(out_dir)
        self._primitives._steps = self.state
        self._verdict = verdict
        self._lock = threading.Lock()
        self._primitives._last_obs = obs
        start = {arm: tools._joints(obs.get("state") or {}, arm) for arm in tools.ARMS}
        self._tools: dict[str, Callable[..., dict[str, Any]]] = {
            "held_mug_pose": partial(tools.held_mug_pose, self._primitives),
            "mug_release_plan": partial(tools.mug_release_plan, self._primitives),
            "mug_hang_plan": partial(tools.mug_hang_plan, self._primitives),
            "move_pose": partial(tools.move_pose, self._primitives, start),
            "move_both": partial(tools.move_both, self._primitives, start),
            "grip": partial(tools.grip, self._primitives),
            "grip_both": partial(tools.grip_both, self._primitives),
            "home": partial(tools.home, self._primitives, start),
            "locate": partial(tools.locate, self._primitives),
            "back_project": partial(tools.back_project, self._primitives),
            "segment": partial(segment, self._primitives),
            "segment_mask": partial(segment_mask, self._primitives),
            "robot_mask": partial(robot_mask_tool, self._primitives),
            "detect_candidates": partial(detect_candidates, self._primitives),
            "detect_changes": partial(detect_changes, self._primitives),
            "servo_align": partial(servo_align, self._primitives),
            "verify_in_hand": partial(verify_in_hand, self._primitives),
            "verify_slot_occupancy": partial(verify_slot_occupancy, self._primitives),
            "embed_regions": partial(embed_regions, self._primitives),
            "match_photo_gallery": partial(match_photo_gallery, self._primitives),
        }
        self.state.record(obs, self._status())

    def _status(self) -> dict[str, Any]:
        try:
            status = self._primitives.env.get_status()
        except Exception:  # noqa: BLE001 - optional metadata
            return {}
        return status if isinstance(status, dict) else {}

    def _envelope(self, step: int, tool: str | None, payload: dict[str, Any]) -> dict[str, Any]:
        index = self.state.index(step)
        record = self.state.records[index]
        return {
            "step": index,
            "task_language": record["instruction"],
            "terminated": False,
            "truncated": record["truncated"],
            "state": {
                "state": record["state"],
                "instruction": record["instruction"],
                "cameras": record["cameras"],
            },
            "log": {"tool": tool, "result": payload},
        }

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> dict[str, Any]:
        """Run one tool; a state-changing one answers with the step it recorded."""

        kwargs = dict(input_dict or {})
        if name == "view_env_state":
            try:
                return self._envelope(int(kwargs.get("step", -1)), name, {})
            except IndexError as exc:
                return {"error": str(exc)}
        handler = self._tools.get(name)
        if handler is None:
            return {"error": f"this RoboDojo host has no tool {name!r}"}
        with self._lock:
            try:
                payload = handler(**kwargs)
            except Cancelled:
                payload = {"interrupted": True, "code": "tool_cancelled"}
            except TypeError as exc:
                return {"error": f"{name}: {exc}"}
            if name not in STATEFUL:
                return payload
            obs = tools._obs(self._primitives)
            step = self.state.record(obs, self._status())
            return self._envelope(step, name, payload)

    def conclude(self) -> None:
        """The policy has finished: let the environment judge the scene as it stands."""

        conclude = getattr(self._primitives.env, "conclude", None)
        if callable(conclude):
            conclude()

    def solved(self) -> bool:
        return bool(self._verdict()) if self._verdict is not None else False

    def episode_over(self) -> bool:
        """Whether the environment's owner has ended the episode (a client that judges it)."""

        over = getattr(self._primitives.env, "episode_over", None)
        return bool(over()) if callable(over) else False

    def cancel_active_and_wait(self) -> None:
        self._primitives.cancelled.set()

    def close(self) -> None:
        self._primitives.cancelled.set()


class NativeBackend:
    """A :class:`NativeToolkit` as a :class:`pyrualean.Backend`."""

    def __init__(self, toolkit: NativeToolkit) -> None:
        self._toolkit = toolkit

    @property
    def toolkit(self) -> NativeToolkit:
        return self._toolkit

    @property
    def colour_only(self) -> bool:
        return bool(self._toolkit._primitives.colour_only)

    def execute_tool(self, name: str, input_dict: dict[str, Any]) -> Any:
        return self._toolkit.execute_tool(name, input_dict)

    def conclude(self) -> None:
        self._toolkit.conclude()

    def solved(self) -> bool:
        return self._toolkit.solved()

    def episode_over(self) -> bool:
        return self._toolkit.episode_over()

    def artifact(self, name: str, step: int = -1) -> bytes:
        return self._toolkit.state.load_bytes(name, step=step)

    def env_steps(self) -> int | None:
        step = self._toolkit._status().get("step")
        try:
            return int(step)
        except (TypeError, ValueError):
            return None

    def cancel(self) -> None:
        self._toolkit.cancel_active_and_wait()


__all__ = ["CAMERAS", "Cancelled", "NativeBackend", "NativeToolkit", "Steps", "segment"]
