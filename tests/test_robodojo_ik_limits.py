"""Regressions from a held-object carry near a wrist joint limit."""
import numpy as np
import pytest
from pyrualean.hosts import robodojo_kinematics as kin


def carry_target():
    t = np.eye(4)
    t[:3, 3] = [.032116957541287544, -.1357561639065097, 1.0374496143760987]
    t[:3, :3] = kin.orientation(65.74649089384567, -1.0327920724938338, 1.1353143818347642)
    return t


def test_feasible_seed_at_limit_is_not_destroyed():
    seed = [.8377419929170746, 2.077580701944201, 2.5556370249453977,
            -1.75, .31620126192317044, .8262702786062128]
    r = kin.solve('right', carry_target(), seed)
    assert r.ok and r.pos_err_m < .002 and r.rot_err_deg < 1
    assert not r.collides


@pytest.mark.parametrize('seed', [[0]*6, [0, -1, 1, 0, 0, 0]])
def test_historical_carry_is_solved_within_pose_tolerance(seed):
    r = kin.best_solution('right', carry_target(), seed)
    assert r.ok and not r.collides
    assert r.pos_err_m < .002 and r.rot_err_deg < 1
    lo, hi = np.array(kin.JOINT_LIMITS).T
    assert np.all(np.array(r.q) >= lo) and np.all(np.array(r.q) <= hi)


def test_unreachable_target_keeps_best_seed_instead_of_worsening():
    t = carry_target()
    t[2, 3] += .15
    seed = [0]*6
    initial = kin.fk('right', seed)
    def cost(pose):
        return np.linalg.norm(kin.tcp(pose)-t[:3, 3])**2 + (.2*np.linalg.norm(kin._rotvec(t[:3, :3]@pose[:3, :3].T)))**2
    r = kin.solve('right', t, seed)
    assert not r.ok
    assert cost(kin.fk('right', r.q)) <= cost(initial)


@pytest.mark.parametrize('xyz,angles', [([.25, -.15, .90], [90, 0, 0]),
                                      ([-.135, -.053, .926], [60, 90, 0])])
def test_existing_converged_and_unresolved_camera_solutions_are_preserved(xyz, angles):
    t = np.eye(4); t[:3, 3] = xyz; t[:3, :3] = kin.orientation(*angles)
    old = kin._solve_seed('right', t, [0]*6)
    new = kin.solve('right', t, [0]*6)
    if old.ok or not new.ok:
        np.testing.assert_array_equal(new.q, old.q)
    else:
        assert new.pos_err_m <= .002 and new.rot_err_deg <= 1
