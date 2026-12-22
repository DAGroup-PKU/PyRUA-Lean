"""Regression checks with a disturbance the ideal upstream fake does not model."""
from pathlib import Path
import runpy

import pytest
from pyrualean.hosts import robodojo_tools as tools

fixtures = runpy.run_path(str(Path(__file__).with_name("test_robodojo_motion.py")))
SimArms, Primitives = fixtures["_SimArms"], fixtures["_Primitives"]


class DisturbedArms(SimArms):
    disturbance = 0.003

    def step(self, action):
        _, reward, done, info = super().step(action)
        # A repeatable compliance/contact error after the servo follows its target.
        self.joints["right"][0] += self.disturbance
        return self.get_obs(), reward, done, info


def test_inactive_reference_does_not_walk_with_feedback_across_tools():
    env = DisturbedArms()
    prims = Primitives(env)
    start = {a: [0.0] * 6 for a in tools.ARMS}
    for xyz in ([-0.25, -0.15, 0.95], [-0.20, -0.15, 1.0]):
        tools.move_pose(prims, start, xyz, arm="left", pitch=60, yaw=0)
    tools.grip(prims, "left", -1)
    tools.home(prims, start, arm="left")
    assert env.joints["right"][0] == pytest.approx(env.disturbance)
    assert all(a["right_arm_joint_state"] == [0.0] * 6 for a in env.actions)


def test_explicit_motion_rebases_only_the_moved_arm_and_keeps_squeeze():
    env = SimArms()
    prims = Primitives(env)
    start = {a: [0.0] * 6 for a in tools.ARMS}
    tools.move_pose(prims, start, [0.25, -0.15, 0.95], arm="right", pitch=60)
    target = list(env.joints["right"])
    env.block["right"] = 0.16
    assert tools.grip(prims, "right", 1)["holding"]
    n = len(env.actions)
    tools.move_pose(prims, start, [-0.25, -0.15, 0.95], arm="left", pitch=60)
    tools.grip(prims, "left", -1)
    assert all(a["right_arm_joint_state"] == target for a in env.actions[n:])
    assert all(a["right_ee_joint_state"] == [0.0] for a in env.actions[n:])


def test_blocked_motion_latches_achieved_pose_instead_of_continuing_to_push():

    class Blocked(SimArms):
        def step(self, action):
            _, reward, done, info = super().step(action)
            self.joints["right"] = [0.0] * 6
            return self.get_obs(), reward, done, info

    env = Blocked()
    prims = Primitives(env)
    start = {a: [0.0] * 6 for a in tools.ARMS}
    result = tools.move_pose(prims, start, [0.25, -0.15, 0.95], arm="right", pitch=60)
    assert not result["reached"]
    n = len(env.actions)
    tools.grip(prims, "left", 1)
    assert all(a["right_arm_joint_state"] == [0.0] * 6 for a in env.actions[n:])


def test_new_episode_has_independent_anchors():
    first = Primitives(SimArms())
    tools.grip(first, "left", 1)
    env = SimArms()
    env.joints["right"] = [0.2] * 6
    tools.grip(Primitives(env), "left", 1)
    assert all(a["right_arm_joint_state"] == [0.2] * 6 for a in env.actions)


def test_cancellation_keeps_other_arm_reference():
    env = SimArms()
    prims = Primitives(env)
    def cancelled():
        raise RuntimeError("cancelled")
    prims._check_cancelled = cancelled
    with pytest.raises(RuntimeError, match="cancelled"):
        tools.move_pose(prims, {a: [0.0] * 6 for a in tools.ARMS},
                        [-0.25, -0.15, 0.95], arm="left", pitch=60)
    assert prims._joint_hold["targets"]["right"] == [0.0] * 6


def test_rejected_motion_does_not_accept_passive_drift():
    env = SimArms()
    prims = Primitives(env)
    tools.grip(prims, "left", 1)
    env.joints["right"][0] = 0.01
    tools.move_pose(prims, {a: [0.0] * 6 for a in tools.ARMS},
                    [0.25, -0.15, 0.95], arm="right", path="invalid")
    tools.grip(prims, "left", -1)
    assert env.joints["right"][0] == pytest.approx(0.0)
