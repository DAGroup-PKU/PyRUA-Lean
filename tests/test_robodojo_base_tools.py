"""Unit tests for pyrualean.robodojo_utils and its sandbox allowlist."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from pyrualean import robodojo_utils as ru
from pyrualean.sandbox import ALLOWED_SUBMODULES, audit_source, make_builtins


def test_rotation_and_angle_roundtrips():
    assert ru.f3([1.2345, -0.5, 0.0004, 9.9]) == "(1.234,-0.500,0.000)"
    assert ru.wrap90(120.0) == pytest.approx(-60.0)
    assert ru.wrap90(-90.0) == pytest.approx(90.0)
    assert ru.wrap180(270.0) == pytest.approx(-90.0)
    assert ru.wrap180(-180.0) == pytest.approx(180.0)

    for yaw in (-135.0, -90.0, -15.0, 0.0, 42.5, 90.0, 179.0):
        hd = ru.heading_of_yaw(yaw)
        assert np.linalg.norm(hd) == pytest.approx(1.0)
        assert ru.yaw_of_heading(hd) == pytest.approx(yaw, abs=1e-9)

    for pitch, yaw, roll in ((60.0, 90.0, 0.0), (45.0, -35.0, 12.0), (10.0, 175.0, -25.0)):
        R = ru.orient(pitch, yaw, roll)
        np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
        p2, y2, r2 = ru.angles_of(R)
        np.testing.assert_allclose(ru.orient(p2, y2, r2), R, atol=1e-12)


def test_carry_rotation_and_segment_geometry():
    R0 = ru.orient(60.0, 90.0, 0.0)
    R1 = ru.orient(30.0, 20.0, -15.0)
    np.testing.assert_allclose(ru.carry_rotation_at(R0, R1, 0.0), R0, atol=1e-12)
    np.testing.assert_allclose(ru.carry_rotation_at(R0, R1, 1.0), R1, atol=1e-12)
    Rmid = ru.carry_rotation_at(R0, R1, 0.5)
    np.testing.assert_allclose(Rmid.T @ Rmid, np.eye(3), atol=1e-12)

    pts = np.array([[0.0, 0.0], [0.5, 0.2], [2.0, 0.0]])
    dists = ru.pt_seg_dist(pts, np.array([0.0, 0.0]), np.array([1.0, 0.0]))
    np.testing.assert_allclose(dists, [0.0, 0.2, 1.0], atol=1e-12)
    gap = ru.segment_gap(
        np.array([0.0, 0.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 0.0, 0.25]),
        np.array([1.0, 0.0, 0.25]),
    )
    assert gap == pytest.approx(0.25, abs=1e-12)


def test_projection_roundtrip_and_camera_helpers():
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]])
    E = np.eye(4)
    E[:3, 3] = [0.1, -0.2, 1.2]
    Q = np.array([[0.1, -0.2, 0.9], [0.15, -0.18, 0.9]])
    rows, cols, ok = ru.project(K, E, Q)
    assert ok.all()
    back = ru.to_plane(rows, cols, K, E, 0.9)
    np.testing.assert_allclose(back, Q, atol=1e-9)

    robo = SimpleNamespace(
        camera_meta=lambda cam: {"intrinsic_matrix": K, "extrinsic_matrix": E},
        state=lambda: SimpleNamespace(
            arm=lambda a: SimpleNamespace(tcp_pos=np.array([0.0, 0.0, 1.0]), pitch=60.0, yaw=0.0, roll=0.0)
        ),
        segment=lambda prompt, cam: SimpleNamespace(found=True, box=[100, 100, 200, 200], score=0.95),
    )
    K2, T_tcp_cam = ru.wrist_mount(robo, "right")
    np.testing.assert_allclose(K2, K)
    assert T_tcp_cam.shape == (4, 4)
    assert ru.sam_box(robo, "obj", "cam_right_wrist", grow=0.1) == (90, 90, 210, 210, 0.95)


def test_motion_status_and_lifecycle_helpers():
    ok_res = SimpleNamespace(
        path="line", dist_to_target_m=0.002, blocked=False, ik_error=None, failure_reason=None
    )
    refused = SimpleNamespace(
        path=None, dist_to_target_m=0.1, blocked=False, ik_error="no ik", failure_reason=None
    )
    assert ru.moved(ok_res, 0.01) and ru.withdrew(ok_res) and not ru.ik_refused(ok_res)
    assert not ru.moved(refused) and not ru.withdrew(refused) and ru.ik_refused(refused)

    calls = []
    arm_state = SimpleNamespace(gripper=0.15)
    robo = SimpleNamespace(
        OPEN="open",
        CLOSE="close",
        state=lambda: SimpleNamespace(arm=lambda a: arm_state, truncated=True),
        set_gripper=lambda a, cmd: (calls.append((a, cmd)) or SimpleNamespace(step=400, step_limit=1400)),
    )
    last_g = [None]
    assert ru.steps_left(robo, last_g) == 1000
    assert calls[-1] == ("left", "close")
    assert ru.finished(robo, last_g) is True
    assert calls[-1] == ("left", "open")


def test_sandbox_allows_only_explicit_robodojo_utils_submodule(tmp_path):
    assert "pyrualean.robodojo_utils" in ALLOWED_SUBMODULES
    builtins_map = make_builtins(tmp_path)

    ns = {"__builtins__": builtins_map}
    exec("from pyrualean.robodojo_utils import orient, wrap180\nval = wrap180(200.0)\n", ns)
    assert ns["val"] == pytest.approx(-160.0)
    assert audit_source("from pyrualean.robodojo_utils import orient, wrap180\n") == []
    assert audit_source("from pyrualean import robodojo_utils\n") == []

    # Top-level pyrualean package and host internals remain strictly blocked.
    for forbidden in (
        "import pyrualean",
        "import pyrualean.robodojo_utils",
        "from pyrualean import robodojo_utils, hosts",
        "from pyrualean.hosts import robodojo_tools",
        "import pyrualean.hosts.robodojo_tools",
    ):
        with pytest.raises(ImportError, match="not available inside the policy sandbox"):
            exec(forbidden, {"__builtins__": builtins_map})
        assert "import:pyrualean" in audit_source(forbidden)
