"""Explicit arrival precision: test planning, delayed tracking and failure semantics."""
from pathlib import Path
from types import SimpleNamespace
import runpy
import numpy as np
import pytest
from pyrualean.hosts import robodojo_tools as tools
from pyrualean.hosts import robodojo_kinematics as kin
from pyrualean.robodojo import RobodojoRobot

fixtures = runpy.run_path(str(Path(__file__).with_name('test_robodojo_motion.py')))
SimArms, Primitives = fixtures['_SimArms'], fixtures['_Primitives']
START = {a: [0.] * 6 for a in tools.ARMS}


def target():
    t = np.eye(4);t[:3,3]=[.25,-.15,.95];t[:3,:3]=kin.orientation(60,0,0)
    return t


class SlowArms(SimArms):
    def step(self, action):
        before = {a: np.array(q) for a,q in self.joints.items()}
        _, reward, done, info = super().step(action)
        for arm in self.joints:
            self.joints[arm] = (before[arm]+.12*(np.array(self.joints[arm])-before[arm])).tolist()
        return self.get_obs(), reward, done, info


def test_sub_joint_deadband_error_still_settles_to_tcp_tolerance():
    env=SlowArms();q=list(kin.best_solution('right',target(),[0]*6).q)
    env.joints['right']=q.copy();env.joints['right'][0]+=.009
    result=tools.move_pose(Primitives(env),START,target()[:3,3],arm='right',pitch=60,yaw=0,roll=0,
                          gripper=1,position_tolerance_m=.0002,orientation_tolerance_deg=.05)
    assert result['reached'],result
    assert result['steps_used']>8
    end=kin.fk('right',env.joints['right'])
    assert np.linalg.norm(kin.tcp(end)-target()[:3,3])<=.0002
    assert kin.rotation_error(end[:3,:3],target()[:3,:3])<=.05
    assert result['failure_reason'] is None
    assert all(a['left_arm_joint_state']==[0.]*6 and a['right_ee_joint_state']==[0.] for a in env.actions)


def test_precise_call_rejects_near_pose_without_moving(monkeypatch):
    q=kin.best_solution('right',target(),[0]*6).q
    monkeypatch.setattr(kin,'best_solution',lambda *a,**k:kin.IKResult(q,.006,0.,False,False))
    env=SimArms();prims=Primitives(env)
    r=tools.move_pose(prims,START,target()[:3,3],pitch=60,position_tolerance_m=.002)
    assert not r['reached'] and r['failure_reason']=='ik_tolerance_unmet'
    assert r['ik_position_error_m']==.006 and not env.actions
    legacy=tools.move_pose(prims,START,target()[:3,3],pitch=60)
    assert legacy['path'] and legacy.get('note') and env.actions


def test_reachable_but_colliding_solution_never_executes(monkeypatch):
    monkeypatch.setattr(kin,'best_solution',lambda *a,**k:kin.IKResult(tuple([0.]*6),0.,0.,True,True))
    env=SimArms();r=tools.move_pose(Primitives(env),START,target()[:3,3],pitch=60,position_tolerance_m=.002)
    assert not r['reached'] and r['failure_reason']=='planned_collision' and not env.actions


def test_stalled_tracking_returns_failure_and_preserves_other_arm():
    class Jammed(SimArms):
        def step(self,action):
            q=self.joints['right'].copy();_,reward,done,info=super().step(action)
            self.joints['right']=q
            return self.get_obs(),reward,done,info
    env=Jammed();prims=Primitives(env)
    r=tools.move_pose(prims,START,target()[:3,3],pitch=60,gripper=1,position_tolerance_m=.002)
    assert not r['reached'] and r['failure_reason']=='tracking_stalled'
    assert 'not confirmed' in r['note']
    assert r['tracking_position_error_m']>.002
    n=len(env.actions);tools.grip(prims,'left',-1)
    assert all(a['right_arm_joint_state']==[0.]*6 and a['right_ee_joint_state']==[0.] for a in env.actions[n:])


def test_native_budget_can_interrupt_precision_without_false_success():
    env=SlowArms(step_limit=2)
    r=tools.move_pose(Primitives(env),START,target()[:3,3],pitch=60,position_tolerance_m=.0002)
    assert not r['reached'] and r['failure_reason']=='budget_exhausted'
    assert len(env.actions)==2


@pytest.mark.parametrize('tol',[0,-.1,float('nan'),float('inf')])
def test_invalid_precision_does_not_send_actions(tol):
    env=SimArms();r=tools.move_pose(Primitives(env),START,target()[:3,3],position_tolerance_m=tol)
    assert 'error' in r and not env.actions


def test_line_endpoint_honors_submillimeter_precision():
    t=target();q=kin.best_solution('right',t,[0]*6).q;t[2,3]-=.01
    ways,why=kin.line_path('right',q,t,pos_tol=.0001,rot_tol_deg=.03)
    assert why is None
    assert np.linalg.norm(kin.tcp(kin.fk('right',ways[-1]))-t[:3,3])<=.0001


def test_public_interface_forwards_precision_and_failure_diagnostics():
    # No environment or network: exercise the real public argument forwarding and result builder.
    fake=SimpleNamespace(_stateful=lambda tool,kw,build:(tool,kw),_move=lambda *a:None)
    tool,kw=RobodojoRobot.move_to(fake,[.2,-.1,.9],position_tolerance_m=.001,orientation_tolerance_deg=.5)
    assert tool=='move_pose' and kw['position_tolerance_m']==.001 and kw['orientation_tolerance_deg']==.5
    fake=SimpleNamespace(_latest_state=lambda:SimpleNamespace(truncated=False))
    result=RobodojoRobot._move(fake,'right',(.2,-.1,.9),dict(failure_reason='tracking_stalled',
        position_tolerance_m=.001,orientation_tolerance_deg=.5,ik_position_error_m=.0001,
        tracking_position_error_m=.004))
    assert not result.reached and result.failure_reason=='tracking_stalled'
    assert result.ik_position_error_m==.0001 and result.tracking_position_error_m==.004


def test_cancellation_interrupts_settling_without_releasing_grip():
    env=SlowArms();prims=Primitives(env)
    count=[0]
    def cancel():
        count[0]+=1
        if count[0]>4:
            raise RuntimeError('cancelled')
    prims._check_cancelled=cancel
    with pytest.raises(RuntimeError,match='cancelled'):
        tools.move_pose(prims,START,target()[:3,3],pitch=60,gripper=1,position_tolerance_m=.0001)
    assert env.actions and all(a['right_ee_joint_state']==[0.] for a in env.actions)
    assert prims._joint_hold['targets']['left']==[0.]*6
