# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""Task-agnostic RoboDojo geometry, camera, motion, and episode utilities.

Policy programs running inside the PyRUA sandbox may import these helpers via::

    from pyrualean.robodojo_utils import orient, angles_of, to_plane, carry_to_pose

Every function here is either pure math/geometry or a thin convenience wrapper
around the documented ``robo`` API (never touching simulator or host internals).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np


# ---------------------------------------------------------------- formatting & angles
def f3(v: Any) -> str:
    """Format the first three coordinates of ``v`` to millimetre precision."""
    return "(%.3f,%.3f,%.3f)" % tuple(float(x) for x in v[:3])


def ang(v: Any) -> float:
    """Angle in degrees of a 2D vector ``(x, y)``."""
    return math.degrees(math.atan2(v[1], v[0]))


def wrap90(d: float) -> float:
    """Wrap an angle in degrees into ``(-90, 90]``."""
    while d > 90:
        d -= 180
    while d <= -90:
        d += 180
    return d


def wrap180(d: float) -> float:
    """Wrap an angle in degrees into ``(-180, 180]``."""
    while d > 180:
        d -= 360
    while d <= -180:
        d += 360
    return d


def unit(a_deg: float) -> np.ndarray:
    """2D unit vector at ``a_deg`` degrees from ``+x``."""
    a = math.radians(a_deg)
    return np.array([math.cos(a), math.sin(a)])


def yaw_of_heading(v: Any) -> float:
    """Convert a 2D heading vector into RoboDojo gripper yaw (0 deg = ``+y``)."""
    return math.degrees(math.atan2(-v[0], v[1]))


def heading_of_yaw(yaw: float) -> np.ndarray:
    """Convert RoboDojo gripper yaw (degrees, 0 = ``+y``) into a 2D unit heading."""
    a = math.radians(yaw)
    return np.array([-math.sin(a), math.cos(a)])


# ---------------------------------------------------------------- 3D rotations & SO(3)
def rz(a: float) -> np.ndarray:
    """Rotation matrix about Z by ``a`` radians."""
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])


def ry(a: float) -> np.ndarray:
    """Rotation matrix about Y by ``a`` radians."""
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])


def rx(a: float) -> np.ndarray:
    """Rotation matrix about X by ``a`` radians."""
    c, s_ = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s_], [0.0, s_, c]])


def orient(p: float, y: float, r: float) -> np.ndarray:
    """TCP orientation matrix from RoboDojo ``(pitch, yaw, roll)`` in degrees."""
    return rz(math.radians(90.0 + y)) @ ry(math.radians(p)) @ rx(math.radians(r))


def angles_of(R: np.ndarray) -> tuple[float, float, float]:
    """Inverse of :func:`orient`: recover ``(pitch, yaw, roll)`` in degrees."""
    pt = R[:, 0]
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, -pt[2]))))
    yaw = math.degrees(math.atan2(pt[1], pt[0])) - 90.0
    base = orient(pitch, yaw, 0.0)
    rest = base.T @ R
    roll = math.degrees(math.atan2(rest[2, 1], rest[1, 1]))
    return pitch, wrap180(yaw), wrap180(roll)


def carry_rotation_at(R0: np.ndarray, R1: np.ndarray, fraction: float) -> np.ndarray:
    """Shortest SO(3) geodesic rotation from ``R0`` to ``R1`` at ``fraction`` in ``[0, 1]``."""
    delta = R0.T @ R1
    angle = math.acos(float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-8:
        return R0
    if abs(math.pi - angle) < 1e-5:
        _, vectors = np.linalg.eigh((delta + delta.T) / 2.0)
        axis = vectors[:, -1]
    else:
        axis = np.array(
            [delta[2, 1] - delta[1, 2], delta[0, 2] - delta[2, 0], delta[1, 0] - delta[0, 1]]
        ) / (2.0 * math.sin(angle))
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    a = angle * fraction
    return R0 @ (np.eye(3) + math.sin(a) * K + (1.0 - math.cos(a)) * (K @ K))


# ---------------------------------------------------------------- geometry & clearance
def pt_seg_dist(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Euclidean distance from each point in ``points`` (N, D) to segment ``[a, b]``."""
    ab = b - a
    t = np.clip(((points - a) @ ab) / max(1e-12, float(ab @ ab)), 0.0, 1.0)
    return np.linalg.norm(points - (a + t[:, None] * ab), axis=1)


def segment_gap(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray, n: int = 24) -> float:
    """Minimum sampled Euclidean distance between two line segments ``[a0, a1]`` and ``[b0, b1]``."""
    s = np.linspace(0.0, 1.0, n)[:, None]
    pa, pb = a0 + s * (a1 - a0), b0 + s * (b1 - b0)
    return float(np.linalg.norm(pa[:, None] - pb[None], axis=2).min())


# ---------------------------------------------------------------- camera & projection
def cam_mats(robo: Any, camera: str) -> tuple[np.ndarray, np.ndarray]:
    """Read ``(intrinsic_matrix, extrinsic_matrix)`` as float arrays for ``camera``."""
    m = robo.camera_meta(camera)
    return np.array(m["intrinsic_matrix"], float), np.array(m["extrinsic_matrix"], float)


def to_plane(rows: Any, cols: Any, K: np.ndarray, E: np.ndarray, z: float) -> np.ndarray:
    """Intersect camera rays through ``(rows, cols)`` with the horizontal plane ``Z = z``."""
    rows = np.asarray(rows, float)
    cols = np.asarray(cols, float)
    d = (
        np.stack(
            [(cols - K[0, 2]) / K[0, 0], -(rows - K[1, 2]) / K[1, 1], -np.ones(len(rows))],
            1,
        )
        @ E[:3, :3].T
    )
    o = E[:3, 3]
    t = (z - o[2]) / d[:, 2]
    return o[None, :] + d * t[:, None]


def project(
    K: np.ndarray,
    E: np.ndarray,
    Q: np.ndarray,
    *,
    width: int = 640,
    height: int = 480,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D world points ``Q`` (N, 3) into pixel ``(rows, cols, in_bounds)``."""
    o = E[:3, 3]
    pc = (Q - o[None, :]) @ E[:3, :3]
    zc = -pc[:, 2]
    zc_s = np.where(zc > 1e-3, zc, 1e-3)
    cols = K[0, 2] + K[0, 0] * pc[:, 0] / zc_s
    rows = K[1, 2] - K[1, 1] * pc[:, 1] / zc_s
    ok = (
        (zc > 0.01)
        & (cols >= 0)
        & (cols < width - 0.5)
        & (rows >= 0)
        & (rows < height - 0.5)
    )
    return rows, cols, ok


def wrist_mount(
    robo: Any,
    arm: str,
    *,
    cam_mats_fn: Callable[[str], tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Wrist camera intrinsics and rigid transform in the TCP frame, from live state."""
    st = robo.state().arm(arm)
    cam_name = "cam_%s_wrist" % arm
    K, E = cam_mats_fn(cam_name) if cam_mats_fn is not None else cam_mats(robo, cam_name)
    T = np.eye(4)
    T[:3, :3] = orient(st.pitch, st.yaw, st.roll)
    T[:3, 3] = st.tcp_pos
    return K, np.linalg.inv(T) @ E


def sam_box(
    robo: Any,
    prompt: str,
    cam: str,
    grow: float = 0.12,
    *,
    width: int = 640,
    height: int = 480,
    log: Callable[..., Any] = print,
) -> tuple[int, int, int, int, float] | None:
    """Segment ``prompt`` in ``cam`` and return an expanded, clamped ``(c0, r0, c1, r1, score)`` box."""
    try:
        sg = robo.segment(prompt, cam)
    except Exception as e:
        log("segment failed", prompt, e)
        return None
    if not sg.found or sg.box is None:
        return None
    c0, r0, c1, r1 = [float(v) for v in list(sg.box)[:4]]
    if c1 - c0 < 10 or r1 - r0 < 10:
        return None
    gc, gr = grow * (c1 - c0), grow * (r1 - r0)
    return (
        int(max(0, c0 - gc)),
        int(max(0, r0 - gr)),
        int(min(width, c1 + gc)),
        int(min(height, r1 + gr)),
        float(sg.score or 0),
    )


# ---------------------------------------------------------------- motion & lifecycle
def moved(r: Any, tol: float = 0.03) -> bool:
    """Return True when move result ``r`` planned a path and ended within ``tol`` metres."""
    return r is not None and r.path is not None and r.dist_to_target_m < tol


def withdrew(r: Any) -> bool:
    """Return True when a withdrawal executed without refusal, blockage, or reported failure."""
    return (
        r is not None
        and r.path is not None
        and not getattr(r, "blocked", False)
        and not getattr(r, "ik_error", None)
        and not getattr(r, "failure_reason", None)
    )


def ik_refused(r: Any) -> bool:
    """Return True when the planner refused the pose before sending any motion."""
    return (
        r is not None
        and r.path is None
        and not getattr(r, "blocked", False)
        and bool(
            getattr(r, "ik_error", None)
            or getattr(r, "failure_reason", None) == "ik_tolerance_unmet"
        )
    )


def mv(
    robo: Any,
    arm: str,
    xyz: Any,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    grip: int = 0,
    path: str = "auto",
    tag: str = "",
    position_tolerance_m: float | None = None,
    orientation_tolerance_deg: float | None = None,
    *,
    key_tags: tuple[str, ...] = (),
    log: Callable[..., Any] = print,
) -> Any:
    """Execute ``robo.move_to`` with optional precision tolerances and compact failure/key-tag logging."""
    xyz = [float(v) for v in xyz]
    try:
        precision: dict[str, float] = {}
        if position_tolerance_m is not None:
            precision["position_tolerance_m"] = position_tolerance_m
        if orientation_tolerance_deg is not None:
            precision["orientation_tolerance_deg"] = orientation_tolerance_deg
        r = robo.move_to(
            xyz, arm=arm, gripper=grip, pitch=pitch, yaw=yaw, roll=roll, path=path, **precision
        )
    except ValueError as e:
        log("mv", tag, "ValueError", e)
        return None
    if getattr(r, "failure_reason", None):
        log(
            "motion failure %s: %s; IK residual %s m / %s deg; tracking residual %s m"
            % (
                tag,
                r.failure_reason,
                r.ik_position_error_m,
                r.ik_orientation_error_deg,
                r.tracking_position_error_m,
            )
        )
    if r.reached and not r.blocked and tag not in key_tags:
        return r
    log(
        "mv %s %s %s p%s y%s: ok=%s d=%.3f z=%.3f blk=%s %s st=%d%s"
        % (
            tag,
            arm[0],
            f3(xyz),
            pitch,
            None if yaw is None else round(yaw, 1),
            int(r.reached),
            r.dist_to_target_m,
            r.final_xyz[2],
            int(r.blocked),
            r.path,
            r.steps_used,
            (" ik=" + r.ik_error[:50]) if r.ik_error else "",
        )
    )
    return r


def gentle(
    robo: Any,
    arm: str,
    xyz: Any,
    pitch: float,
    yaw: float,
    tag: str = "",
    roll: float = 0,
    *,
    step_m: float = 0.015,
    move_fn: Callable[..., Any] | None = None,
    log: Callable[..., Any] = print,
) -> Any:
    """Move a weakly held object in short linear steps, falling back to ``auto`` if a piece fails."""
    do_mv = move_fn if move_fn is not None else (lambda *a, **kw: mv(robo, *a, log=log, **kw))
    st = robo.state().arm(arm)
    c = np.array(st.tcp_pos, float)
    t = np.array(xyz, float)
    k = max(1, int(math.ceil(np.linalg.norm(t - c) / step_m)))
    r = None
    for i in range(1, k + 1):
        q = c + (t - c) * (i / float(k))
        r = do_mv(arm, q, pitch=pitch, yaw=yaw, roll=roll, grip=1, path="line", tag=tag)
        if not moved(r, 0.02):
            return do_mv(arm, t, pitch=pitch, yaw=yaw, roll=roll, grip=1, path="auto", tag=tag + "a")
        if robo.state().arm(arm).gripper < 0.02:
            log("gentle: slice lost on the way")
            return r
    return r


def carry_to_pose(
    robo: Any,
    arm: str,
    xyz: Any,
    pitch: float | None = None,
    yaw: float | None = None,
    roll: float | None = None,
    path: str = "auto",
    tag: str = "",
    weak: bool = False,
    pos_tol: float = 0.004,
    ori_tol: float = 2.0,
    *,
    max_attempts: int = 5,
    move_fn: Callable[..., Any] | None = None,
    gentle_fn: Callable[..., Any] | None = None,
    log: Callable[..., Any] = print,
) -> Any:
    """Keep the grasp and refine the same absolute pose for up to ``max_attempts`` tries."""
    do_mv = move_fn if move_fn is not None else (lambda *a, **kw: mv(robo, *a, log=log, **kw))
    do_gentle = (
        gentle_fn
        if gentle_fn is not None
        else (lambda a, x, p, y, tg, roll=0: gentle(robo, a, x, p, y, tag=tg, roll=roll, move_fn=do_mv, log=log))
    )
    st = robo.state().arm(arm)
    angles = [
        st.pitch if pitch is None else pitch,
        st.yaw if yaw is None else yaw,
        st.roll if roll is None else roll,
    ]
    previous = None
    r = None
    for attempt in range(max_attempts):
        if robo.state().arm(arm).gripper < 0.02:
            return None
        if attempt == 0 and weak:
            r = do_gentle(arm, xyz, angles[0], angles[1], tag, roll=angles[2])
        else:
            r = do_mv(
                arm,
                xyz,
                pitch=angles[0],
                yaw=angles[1],
                roll=angles[2],
                grip=1,
                path=path,
                tag=tag if attempt == 0 else tag + "-refine",
                position_tolerance_m=pos_tol,
                orientation_tolerance_deg=ori_tol,
            )
        if r is None or robo.state().arm(arm).gripper < 0.02:
            return r
        if moved(r, pos_tol) and r.orientation_error_deg <= ori_tol:
            return r
        if getattr(r, "failure_reason", None):
            return r  # Precision-mode failures already include closed-loop settling.
        # Do not push repeatedly into an obstruction or retry a refused plan.
        if r.path is None or getattr(r, "ik_error", None) or getattr(r, "blocked", False):
            break
        error = r.dist_to_target_m + 0.1 * math.radians(r.orientation_error_deg)
        if previous is not None and error >= previous - 0.00005:
            break
        previous = error
        log(
            "carry refine %s: attempt %d, error %.4f m / %.2f deg; keeping grip"
            % (tag, attempt + 1, r.dist_to_target_m, r.orientation_error_deg)
        )
    return r


def safe_home(
    robo: Any,
    arm: str,
    home_tcp: dict[str, Any] | None = None,
    *,
    move_fn: Callable[..., Any] | None = None,
    log: Callable[..., Any] = print,
    summary: list[str] | None = None,
) -> None:
    """Rise above tabletop obstacles, transit near start TCP, then call ``robo.home``."""
    do_mv = move_fn if move_fn is not None else (lambda *a, **kw: mv(robo, *a, log=log, **kw))
    arms = ("left", "right") if arm == "both" else (arm,)
    for a in arms:
        c = robo.state().arm(a).tcp_pos
        if c[2] < 1.0:
            do_mv(a, [c[0], c[1], min(1.05, c[2] + 0.08)], path="line", tag="up-home")
        h0 = home_tcp.get(a) if home_tcp is not None else None
        c = robo.state().arm(a).tcp_pos
        if h0 is not None and math.hypot(c[0] - h0[0], c[1] - h0[1]) > 0.05:
            do_mv(a, [h0[0], h0[1], max(1.0, h0[2], min(c[2], 1.05))], path="auto", tag="to-home")
    h = None
    for _ in range(3):
        h = robo.home(arm)
        if h.reached:
            return
    if h is not None:
        log("home %s not reached: joint error %.3f" % (arm, h.max_joint_error_rad))
        if summary is not None:
            summary.append("home %s err %.3f" % (arm, h.max_joint_error_rad))


def look_at(
    robo: Any,
    arm: str,
    xy: Any,
    target_z: float,
    H: float = 0.11,
    *,
    opening: float | None = None,
    move_fn: Callable[..., Any] | None = None,
    log: Callable[..., Any] = print,
) -> str | None:
    """Position ``arm``'s wrist camera about ``H`` above ``(xy, target_z)`` looking nearly straight down."""
    do_mv = move_fn if move_fn is not None else (lambda *a, **kw: mv(robo, *a, log=log, **kw))
    side = 90.0 if arm == "right" else -90.0
    if opening is not None:
        st = robo.state().arm(arm)
        if abs(st.gripper - opening) > 0.03:
            robo.set_gripper(arm, robo.CLOSE)
            robo.set_gripper(arm, robo.OPEN, opening=opening)
    for pitch, yaw, hh in (
        (60, side, H),
        (60, side, H - 0.025),
        (45, side, H),
        (60, 0.0, H),
        (45, 0.0, H),
    ):
        hd = heading_of_yaw(yaw)
        if pitch == 60:
            g = np.asarray(xy) - 0.014 * hd
            z = target_z + hh - 0.0775
        else:
            g = np.asarray(xy) - 0.035 * hd
            z = target_z + hh - 0.070
        r = do_mv(arm, [g[0], g[1], z], pitch=pitch, yaw=yaw, roll=0, path="auto", tag="look")
        if moved(r, 0.02) and r.orientation_error_deg < 6:
            return "cam_%s_wrist" % arm
    return None


def finished(robo: Any, last_g: list[Any] | None = None, *, arm: str = "left") -> bool:
    """Spend one idle gripper command and read RoboDojo's 1-step-lagged ``truncated`` flag."""
    try:
        g = robo.set_gripper(arm, robo.OPEN)
        if last_g is not None:
            last_g[0] = g
        return bool(robo.state().truncated)
    except Exception:
        return False


def steps_left(
    robo: Any,
    last_g: list[Any] | None = None,
    *,
    arm: str = "left",
    default_limit: int = 1400,
) -> int:
    """Poll remaining native steps without opening a gripper that appears to be holding an object."""
    g = last_g[0] if last_g is not None else None
    try:
        opening = robo.state().arm(arm).gripper
        g = robo.set_gripper(arm, robo.CLOSE if 0.02 < opening < 0.80 else robo.OPEN)
        if last_g is not None:
            last_g[0] = g
    except Exception:
        pass
    if g is None or g.step is None:
        return 0
    lim = g.step_limit if g.step_limit else default_limit
    return int(lim) - int(g.step)


__all__ = [
    "ang",
    "angles_of",
    "cam_mats",
    "carry_rotation_at",
    "carry_to_pose",
    "f3",
    "finished",
    "gentle",
    "heading_of_yaw",
    "ik_refused",
    "look_at",
    "moved",
    "mv",
    "orient",
    "project",
    "pt_seg_dist",
    "rx",
    "ry",
    "rz",
    "safe_home",
    "sam_box",
    "segment_gap",
    "steps_left",
    "to_plane",
    "unit",
    "withdrew",
    "wrap180",
    "wrap90",
    "wrist_mount",
    "yaw_of_heading",
]
