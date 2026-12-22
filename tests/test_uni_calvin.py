"""Opt-in CALVIN scene D regression with public pixels and native single-task scoring."""

import os
from pathlib import Path

import pytest


@pytest.mark.skipif(not os.getenv("PYRUALEAN_CALVIN_PYTHON"), reason="needs native CALVIN")
def test_open_drawer(tmp_path):
    from pyrualean.hosts import uni
    from pyrualean.hosts.common import stop_all
    from pyrualean.robots import get_adapter

    cell = uni.Cell("calvin", task="open_drawer", seed=0)
    config = Path(__file__).parents[1] / "examples/uni/calvin.json"
    backend, servers = uni.boot(
        cell,
        tmp_path,
        native_config=config,
        env_python=os.environ["PYRUALEAN_CALVIN_PYTHON"],
        depth=True,
    )
    try:
        robot = uni.bind_adapter(get_adapter("uni_gripper"), backend).robot_cls(backend)
        uni.dump_card(backend, cell, tmp_path)
        handle = robot.locate("pixels", camera="static", points=[[150, 116]])
        x, y, z = handle["geometry"]["points_xyz"][0]
        assert (x, y, z) == pytest.approx((0.20, -0.255, 0.38), abs=0.01)

        def move(y, z, g):
            robot.move(
                [dict(arm="arm", pose=[0.198, y, z, 3.1415, 0, 1.5708], gripper=g)],
                profile="precision",
            )

        for height in (0.51, 0.44, 0.365):
            move(-0.24, height, 1)
        robot.grasp(["arm"], steps=12)
        for offset in (-0.30, -0.36, -0.42, -0.48):
            if robot.state().ended:
                break
            move(offset, 0.368, 0)
        backend.conclude_with_claim(None)
        assert backend.solved() is True
    finally:
        stop_all(backend, servers)
