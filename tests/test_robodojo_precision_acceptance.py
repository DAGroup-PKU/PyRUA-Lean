"""A preferred IK margin must not reject a pose meeting the caller's contract."""
from pathlib import Path
import runpy
import numpy as np
import pytest
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.hosts import robodojo_tools as tools

fixture = runpy.run_path(str(Path(__file__).with_name('test_robodojo_motion.py')))
SimArms, Primitives = fixture['_SimArms'], fixture['_Primitives']
START = {a: [0.] * 6 for a in tools.ARMS}
XYZ = [-.04238273257628715, -.17186812356677264, 1.0477378964927837]
ANGLES = [59.61, 94.86, 1.88]


def target(z=None):
    t = np.eye(4); t[:3, 3] = XYZ; t[:3, :3] = kin.orientation(*ANGLES)
    if z is not None: t[2, 3] = z
    return t


def test_recorded_l5_rise_executes_with_original_tolerance():
    # Reconstructed starting joints: this is a FK/tracking regression, not native replay.
    env = SimArms()
    q = kin.best_solution('right', target(1.0107), [0.] * 6)
    assert q.ok and not q.collides
    env.joints['right'] = list(q.q)
    r = tools.move_pose(Primitives(env), START, XYZ, arm='right', pitch=ANGLES[0],
        yaw=ANGLES[1], roll=ANGLES[2], gripper=1, path='line',
        position_tolerance_m=.004, orientation_tolerance_deg=2.)
    assert r['reached'], r
    assert r['failure_reason'] is None and r['path'] == 'line' and env.actions
    pose = kin.fk('right', env.joints['right'])
    assert np.linalg.norm(kin.tcp(pose)-XYZ) <= .004
    assert kin.rotation_error(pose[:3, :3], target()[:3, :3]) <= 2.
    assert all(a['right_ee_joint_state']==[0.] and a['left_arm_joint_state']==START['left'] for a in env.actions)


def test_same_pose_is_still_rejected_when_caller_requires_tighter_precision():
    env = SimArms()
    r = tools.move_pose(Primitives(env), START, XYZ, arm='right', pitch=ANGLES[0],
        yaw=ANGLES[1], roll=ANGLES[2], gripper=1, path='line',
        position_tolerance_m=.002, orientation_tolerance_deg=1.)
    assert not r['reached'] and r['failure_reason']=='ik_tolerance_unmet'
    assert not env.actions


@pytest.mark.parametrize('collision,pos,rot,expected', [
    (True, .003, 1., 'planned_collision'),
    (False, .0041, 1., 'ik_tolerance_unmet'),
    (False, .003, 2.1, 'ik_tolerance_unmet')])
def test_fallback_never_bypasses_clearance_or_either_tolerance(monkeypatch,collision,pos,rot,expected):
    monkeypatch.setattr(kin, 'best_solution', lambda *a, **kw:kin.IKResult(tuple([0.]*6),pos,rot,False,collision))
    env=SimArms()
    r=tools.move_pose(Primitives(env),START,XYZ,arm='right',pitch=ANGLES[0],yaw=ANGLES[1],roll=ANGLES[2],
        gripper=1,path='line',position_tolerance_m=.004,orientation_tolerance_deg=2.)
    assert not r['reached'] and r['failure_reason']==expected and not env.actions
