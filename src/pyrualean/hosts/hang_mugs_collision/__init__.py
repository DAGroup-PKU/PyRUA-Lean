"""Joint-path checks against policy-estimated rack and TCP-attached CAD.
No simulator objects, contacts, depth, or layouts are read. Rejected motions execute zero steps.
"""
import math
from functools import lru_cache
import numpy as np
from .. import robodojo_kinematics as kin
from .robot_spheres import RobotGeometry,pair_clearance
from ...hang_mugs_geometry import model,segment_mesh_gap,point_segment

class SceneCollision(RuntimeError):pass
@lru_cache(1)
def robot():return RobotGeometry()

def rack_parts(scene):
    h=scene['rack'];x,y,psi=scene['pose'];out=[('pole',np.array([x,y,h['base_top']]),np.array([x,y,h['pole_top']]),h['pole_r'])]
    for level,angles in [('low',(0.,math.pi)),('high',(0.,math.pi)),('mid',(math.pi/2,-math.pi/2))]:
        for side,a in enumerate(angles):
            u=np.array([math.cos(psi+a),math.sin(psi+a),0.]);tip=np.r_[x,y,h[level]]+h['tip_r']*u;r0=h['pole_r']*.5;root=np.r_[x,y,h[level]-(h['tip_r']-r0)*math.tan(math.radians(22))]+r0*u
            out.append((level+':'+str(side),root,tip,h['peg_r']))
    return out

def bases_from_joints(state):
    out={}
    from scipy.spatial.transform import Rotation
    for arm in ('left','right'):
        q=state[arm+'_arm_joint_state'];a=robot().frames(q)['link6'];b=kin.fk(arm,q);R=b[:3,:3]@a[:3,:3].T;t=b[:3,3]-R@a[:3,3];out[arm]=np.r_[t,Rotation.from_matrix(R).as_quat(scalar_first=True)]
    return out

def spheres(q,base,raw,command):
    raw=float(np.asarray(raw).ravel()[0]);width=max(0.,.0023+.1091*raw) if command is not None and command<=.05 else max(0.,.108*raw-.0192)
    # Include the complete commanded finger opening sweep.
    final=width if command is None else max(0.,.108*command-.0192)
    aa=robot().world_spheres(q,base,max(0.,min(width,final)/2-.0004));bb=robot().world_spheres(q,base,max(0.,max(width,final)/2-.0004))
    return (aa[0]+bb[0])/2,np.maximum(aa[1],bb[1])+np.linalg.norm(aa[0]-bb[0],axis=1)/2,aa[2]

def release_clearance(cad,R,t,parts,target,pad):
    """Check gravity-directed release swing against non-target pegs.

    Resting against the central vertical pole after release is physically valid
    for mug-rack equilibrium and arrests further inward swing; every non-target
    peg remains strictly guarded.
    """
    from scipy.spatial.transform import Rotation
    pivot=t+R@cad['hole_center'];best=(float('inf'),'none')
    pole=next((p for p in parts if p[0]=='pole'),None)
    pegs=[p for p in parts if p[0] not in (target,'pole')]
    com=t+R@np.array([0.,0.,float(cad['bounds_hi'][2])*.45])-pivot
    g_axis=np.cross(com,np.array([0.,0.,-1.]));gn=float(np.linalg.norm(g_axis))
    g_axis=g_axis/gn if gn>1e-6 else np.array([1.,0.,0.])
    pz0=float(pole[1][2]) if pole is not None else 0.;pz1=float(pole[2][2]) if pole is not None else 0.
    pxy=pole[1][:2] if pole is not None else None;prad=float(pole[3]) if pole is not None else 0.
    pts_pole=cad['outline']
    for dz in (0.,-.004):
        for yaw_deg in (-5.,0.,5.):
            Wy=Rotation.from_rotvec([0.,0.,math.radians(yaw_deg)]).as_matrix()
            for deg in (0,12,24,36,48):
                Ws=Rotation.from_rotvec(g_axis*math.radians(deg)).as_matrix()@Wy
                if deg>0 and (Ws@com)[2]>com[2]+1e-4:break
                rr=Ws@R;tt=pivot+np.array([0.,0.,dz])+Ws@(t-pivot)
                for name,a,b,rad in pegs:
                    gap=segment_mesh_gap((a-tt)@rr,(b-tt)@rr,rad+.001,cad,limit=.015)
                    if gap<best[0]:best=(gap,'release sweep vs rack/'+name)
                    if gap<0:return best
                if pxy is not None:
                    pw=pts_pole@rr.T+tt
                    in_z=(pw[:,2]>=pz0)&(pw[:,2]<=pz1)
                    if np.any(in_z) and float(np.min(np.linalg.norm(pw[in_z,:2]-pxy,axis=1)))<=prad+.001:
                        break
    return best


def check_pose(state,joints,scene,bases,commands):
    parts=rack_parts(scene);pad=float(scene.get('padding_m',.003));arm_margin=.002;best=(float('inf'),'none');ss={}
    for arm in ('left','right'):
        ss[arm]=spheres(joints[arm],bases[arm],state[arm+'_ee_joint_state'],commands.get(arm))
        c,r,n=ss[arm]
        for name,a,b,rad in parts:
            gaps=np.sqrt(point_segment(c,a,b))-r-rad-pad;k=int(np.argmin(gaps));g=float(gaps[k])-arm_margin
            if g<best[0]:best=(g,arm+'/'+n[k]+' vs rack/'+name)
        h=scene['rack'];xy=np.linalg.norm(c[:,:2]-scene['pose'][:2],axis=1)-h['base_r'];dz=np.abs(c[:,2]-(.765+h['base_top'])/2)-(h['base_top']-.765)/2
        gaps=np.linalg.norm(np.maximum(np.c_[xy,dz],0),axis=1)+np.minimum(np.maximum(xy,dz),0)-r-pad-arm_margin;k=int(np.argmin(gaps))
        if gaps[k]<best[0]:best=(float(gaps[k]),arm+'/'+n[k]+' vs rack/base')
    gap,links=pair_clearance(ss['left'],ss['right'])
    if gap-.002<best[0]:best=(gap-.002,'inter-arm '+str(links))
    for arm,held in scene.get('held',{}).items():
        fk=kin.fk(arm,joints[arm]);R=fk[:3,:3]@np.asarray(held['R']);t=kin.tcp(fk)+fk[:3,:3]@np.asarray(held['t']);cad=model(held['model'])
        if scene.get('release_sweep'):
            gap,why=release_clearance(cad,R,t,parts,scene.get('target'),pad)
            if gap<best[0]:best=(gap,why)
        phase=scene.get('phase')
        for name,a,b,rad in parts:
            aa=(a-t)@R;bb=(b-t)@R
            # Only the selected support may touch the mug during final seating;
            # at release, gentle resting contact against the central pole is also valid.
            seating=phase=='seat' and scene.get('target')==name
            pole_rest=phase=='seat' and name=='pole' and bool(scene.get('release_sweep'))
            if seating or pole_rest:
                mug_pad=0.;margin=-.0015
            elif phase=='insert' and scene.get('target')==name:
                mug_pad=min(pad,.0015);margin=.0005
            elif name=='pole' and phase in ('insert','seat'):
                mug_pad=min(pad,.0015);margin=0.
            elif phase in ('insert','seat'):
                mug_pad=max(pad,.004);margin=.001
            else:
                mug_pad=max(pad,.008);margin=.001
            gap=segment_mesh_gap(aa,bb,rad+mug_pad,cad,limit=.012)-margin
            if gap<best[0]:best=(gap,'held '+arm+' vs rack/'+name)
        # A capsule encloses the complete base disk, including its top and rim.
        # Conservative near the base; the held cup must also clear this part.
        h=scene['rack'];x,y,_=scene['pose'];a=np.array([x,y,.765]);b=np.array([x,y,h['base_top']])
        gap=segment_mesh_gap((a-t)@R,(b-t)@R,h['base_r']+pad,cad,limit=.012)-.001
        if gap<best[0]:best=(gap,'held '+arm+' vs rack/base envelope')
        # Clearance to the other robot, including its observer fingers.
        other='right' if arm=='left' else 'left';centers,radii,names=ss[other];local=(centers-t)@R
        lo=cad['vertices'].min(0);hi=cad['vertices'].max(0)
        for p,rad,name in zip(local,radii,names):
            if np.any(p+rad+.005<lo) or np.any(p-rad-.005>hi):continue
            gap=segment_mesh_gap(p,p,float(rad),cad,limit=.012)-.002
            if gap<best[0]:best=(gap,'held '+arm+' vs '+other+'/'+name)
    return best

def validate_motion(state,targets,scene,commands):
    if scene is None:return None
    if scene.get('phase') in ('insert','seat') and any(not d.get('observed') for d in scene.get('held',{}).values()):return 'rack guard: fresh held pose required before insertion'
    if not isinstance(scene,dict) or 'rack' not in scene or 'pose' not in scene:raise ValueError('Invalid estimated rack scene')
    q={a:np.asarray(state[a+'_arm_joint_state'],float) for a in ('left','right')};go={a:np.asarray(targets.get(a,q[a]),float) for a in q};bases=bases_from_joints(state)
    # Conservative 3 mm link-travel bound from sum of absolute joint travel.
    travel=max(float(np.sum(abs(go[a]-q[a]))) for a in q);count=max(1,int(math.ceil(travel*.8/.003)))
    first=check_pose(state,q,scene,bases,commands);previous=first[0]
    for fraction in np.linspace(0,1,count+1)[1:]:
        joints={a:q[a]+fraction*(go[a]-q[a]) for a in q};gap,why=check_pose(state,joints,scene,bases,commands)
        # If the estimate already overlaps, permit only strictly separating escape.
        if gap<0 and not (first[0]<0 and why==first[1] and gap>=previous+1e-7):return 'rack guard: %.1f mm margin at %s'%(gap*1000,why)
        previous=gap
    return None
