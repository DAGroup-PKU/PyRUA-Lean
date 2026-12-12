"""Read-only release-pose search from estimated CAD and public robot state.

Keep all existing clearances, the 60 degree release envelope and >=6 mm
estimated peg engagement. Every returned intermediate pose has an IK and joint
path check; execution must still validate its measured state at every step.
"""
import copy,math,time
import numpy as np
from scipy.spatial.transform import Rotation
from . import rack_parts,release_clearance,validate_motion,check_pose,bases_from_joints
from .. import robodojo_kinematics as kin
from ...hang_mugs_geometry import model,segment_mesh_gap


def plan_release(state,arm,scene,commands=None,max_seconds=90.):
    commands=dict(commands or {});commands[arm]=0.0
    started=time.monotonic();stats=dict(candidates=0,geometry_pass=0,ik_pass=0,path_pass=0,static_rejections=0,path_rejections=0)
    def done(ok,reason,**kw):return dict(accepted=ok,reason=reason,seconds=time.monotonic()-started,stats=stats,**kw)
    if scene.get('phase')!='seat' or arm not in scene.get('held',{}):return done(False,'held cup at seating stage required')
    held=scene['held'][arm]
    if not held.get('observed'):return done(False,'fresh held pose required')
    scene=copy.deepcopy(scene);scene.pop('release_sweep',None)
    parts=rack_parts(scene);target=next((p for p in parts if p[0]==scene.get('target')),None)
    if target is None or target[0]=='pole':return done(False,'valid support peg required')
    _,root,tip,rad=target;axis=(tip-root)/np.linalg.norm(tip-root);horizontal=axis.copy();horizontal[2]=0.;horizontal/=np.linalg.norm(horizontal)
    initial=kin.fk(arm,state[arm+'_arm_joint_state']);Rg=initial[:3,:3];tcp=kin.tcp(initial);relR=np.asarray(held['R']);relt=np.asarray(held['t']);R=Rg@relR;t=tcp+Rg@relt;cad=model(held['model']);hole=t+R@cad['hole_center']
    # Rotate around the actual estimated peg axis, not a parallel axis through
    # the aperture centroid, which would scrape the aperture during the turn.
    pivot=root+axis*np.dot(hole-root,axis);tip_r=scene['rack']['tip_r'];center=np.asarray(scene['pose'][:2]);current=float(np.dot(pivot[:2]-center,horizontal[:2]));pad=float(scene.get('padding_m',.003))
    for angle in (0.,15.,-15.,30.,-30.,45.,-45.,60.,-60.,90.,-90.,120.,-120.,180.):
        for support in (.006,.008,.012,.016,.022):
            if time.monotonic()-started>max_seconds:return done(False,'release candidate search time limit')
            stats['candidates']+=1;shift=(tip_r-support-current)/np.linalg.norm(axis[:2]);newpivot=pivot+axis*shift;W=Rotation.from_rotvec(axis*math.radians(angle)).as_matrix();rr=W@R;tt=newpivot+W@(t-pivot);Rh=W@Rg;goal_tcp=tt-Rh@relt;newhole=tt+rr@cad['hole_center'];engagement=tip_r-float(np.dot(newhole[:2]-center,horizontal[:2]))
            if engagement<.006-1e-7:continue
            if segment_mesh_gap((root-tt)@rr,(tip-tt)@rr,rad,cad,limit=.012)<-.001:continue
            # Solve the final pose first to avoid expensive envelope checks for
            # geometrically promising but unreachable wrist orientations.
            goal=np.eye(4);goal[:3,:3]=Rh;goal[:3,3]=goal_tcp
            sol=kin.solve(arm,goal,state[arm+'_arm_joint_state'],pos_tol=.003,rot_tol_deg=2.)
            if not sol.ok or sol.collides:continue
            stats['ik_pass']+=1
            joints={a:np.asarray(state[a+'_arm_joint_state']) for a in ('left','right')};joints[arm]=np.asarray(sol.q)
            margin,why=check_pose(state,joints,scene,bases_from_joints(state),{**commands,arm:1.})
            if margin<0:
                stats['static_rejections']+=1;stats['last_static_rejection']=why;continue
            actual=kin.fk(arm,sol.q);actual_R=actual[:3,:3]@relR;actual_t=kin.tcp(actual)+actual[:3,:3]@relt;actual_hole=actual_t+actual_R@cad['hole_center'];engagement=tip_r-float(np.dot(actual_hole[:2]-center,horizontal[:2]))
            if engagement<.006-1e-7:continue
            release_gap,_=release_clearance(cad,actual_R,actual_t,parts,scene['target'],pad)
            if release_gap<0:continue
            stats['geometry_pass']+=1
            waypoints=[];virtual=copy.deepcopy(state);valid=True
            # Translate along the support, then rotate in <=5 degree increments.
            fractions=[(float(f),0.) for f in np.linspace(0,1,max(1,int(math.ceil(abs(shift)/.008)))+1)[1:]]
            if abs(angle)>1e-8:fractions += [(1.,float(f)) for f in np.linspace(0,1,int(math.ceil(abs(angle)/5))+1)[1:]]
            for f,turn in fractions:
                if time.monotonic()-started>max_seconds:return done(False,'release path search time limit')
                ww=Rotation.from_rotvec(axis*math.radians(angle*turn)).as_matrix();rh=ww@Rg;tw=pivot+axis*(shift*f)+ww@(t-pivot);cp=tw-rh@relt;g=np.eye(4);g[:3,:3]=rh;g[:3,3]=cp
                ik=kin.solve(arm,g,virtual[arm+'_arm_joint_state'],pos_tol=.003,rot_tol_deg=2.)
                reason='IK/robot clearance' if not ik.ok or ik.collides else validate_motion(virtual,{arm:ik.q},scene,commands)
                if reason:
                    stats['path_rejections']+=1;stats['last_path_rejection']=reason;valid=False;break
                virtual[arm+'_arm_joint_state']=list(ik.q);waypoints.append(dict(tcp=cp.tolist(),R=rh.tolist()))
            if not valid:continue
            stats['path_pass']+=1
            return done(True,'guarded release pose found',waypoints=waypoints,angle_deg=angle,support_mm=engagement*1000,shift_mm=shift*np.linalg.norm(axis[:2])*1000,release_margin_mm=release_gap*1000)
    return done(False,'no guarded reachable release candidate')
