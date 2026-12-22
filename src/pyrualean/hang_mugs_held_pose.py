"""Fit a held mug's full TCP-relative pose from CURRENT RGB and known CAD.
Public joint state supplies only the robot occlusion mask. No object state/depth is used.
"""
import math
import numpy as np
import cv2
from scipy.optimize import differential_evolution
from scipy.spatial.transform import Rotation
from .hang_mugs_geometry import model
from .hosts.hang_mugs_collision import robot,bases_from_joints,spheres

def project(p,K,E):
    p=(np.asarray(p)-E[:3,3])@E[:3,:3];d=-p[:,2];z=np.maximum(d,.001)
    return np.c_[K[0,0]*p[:,0]/z+K[0,2],-K[1,1]*p[:,1]/z+K[1,2]],d

def polygon(points,K,E,shape,origin,scale):
    uv,d=project(points,K,E)
    if d.min()<.01:return None
    im=np.zeros(shape,np.uint8);q=(uv-origin)/scale;cv2.fillConvexPoly(im,np.round(cv2.convexHull(q.astype(np.float32))*8).astype(np.int32),1,shift=3)
    return im

def render(cad,R,t,K,E,shape,origin,scale):
    body=polygon(cad['body']@R.T+t,K,E,shape,origin,scale)
    handle=polygon(cad['handle']@R.T+t,K,E,shape,origin,scale)
    if body is None or handle is None:return None
    holes=[]
    for y in [-.003,.003]:
        hp=cad['hole'].copy();hp[:,1]+=y;holes.append(polygon(hp@R.T+t,K,E,shape,origin,scale))
    if any(h is None for h in holes):return None
    return (body|handle)&~((holes[0]&holes[1])&~body)

def robot_occlusion(raw,K,E,shape,origin,scale,depth):
    # Visual geometry rather than inflated collision spheres. The holding fingers
    # use the measured closing calibration; an open-hand calibration shifts them
    # inward by about 11 mm and incorrectly hides the body of a held mug.
    from pathlib import Path
    from functools import lru_cache
    global _ROBOT_VISUAL
    if '_ROBOT_VISUAL' not in globals():
        with np.load(Path(__file__).with_name('hang_mugs_assets')/'robot_visual.npz') as z:
            _ROBOT_VISUAL={k:z[k].copy() for k in z.files}
    out=np.zeros(shape,np.uint8);bases=bases_from_joints(raw)
    for arm in ['left','right']:
        g=float(np.asarray(raw[arm+'_ee_joint_state']).ravel()[0])
        width=.0023+.1091*g if raw.get('_held_arm')==arm else .108*g-.0192
        frames=robot().frames(raw[arm+'_arm_joint_state'],max(0,width/2-.0004))
        base=bases[arm];Rb=Rotation.from_quat(base[3:],scalar_first=True).as_matrix()
        for name,T in frames.items():
            key=name+'_v'
            if key not in _ROBOT_VISUAL:continue
            world=(_ROBOT_VISUAL[key]@T[:3,:3].T+T[:3,3])@Rb.T+base[:3]
            camera=(world-E[:3,3])@E[:3,:3];d=-camera[:,2];near=.025;far=depth+.003
            kept=camera[(d>near)&(d<far)]
            edges=_ROBOT_VISUAL[name+'_e'];a=camera[edges[:,0]];b=camera[edges[:,1]];da=-a[:,2];db=-b[:,2]
            # Clip the convex link hull at the cup depth and camera near plane.
            for plane in (near,far):
                ids=(da-plane)*(db-plane)<0
                if np.any(ids):
                    f=(plane-da[ids])/(db[ids]-da[ids]);kept=np.concatenate([kept,a[ids]+f[:,None]*(b[ids]-a[ids])])
            if len(kept)<3:continue
            z=-kept[:,2];uv=np.c_[K[0,0]*kept[:,0]/z+K[0,2],-K[1,1]*kept[:,1]/z+K[1,2]]
            points=(uv-origin)/scale
            if not np.isfinite(points).all():continue
            hull=cv2.convexHull(points.astype(np.float32));cv2.fillConvexPoly(out,np.round(hull*4).astype(np.int32),1,shift=2)
    return out.astype(bool)

def evidence(image,K,E,cad,R,t,raw,foreground=None,is_head=False):
    pts=cad['outline']@R.T+t;uv,d=project(pts,K,E)
    if d.min()<.04:return None
    lo=np.maximum(np.floor(uv.min(0)-70),[0,0]).astype(int);hi=np.minimum(np.ceil(uv.max(0)+70),[image.shape[1],image.shape[0]]).astype(int)
    if min(hi-lo)<24:return None
    x0,y0=lo;x1,y1=hi;scale=2. if is_head else 3.;shape=(int(np.ceil((y1-y0)/scale)),int(np.ceil((x1-x0)/scale)))
    rgb=cv2.resize(image[y0:y1,x0:x1],(shape[1],shape[0]),interpolation=cv2.INTER_AREA)
    prior=render(cad,R,t,K,E,shape,lo,scale)
    if prior is None or prior.sum()<40:return None
    occ=robot_occlusion(raw,K,E,shape,lo,scale,float(np.median(d)))
    vis_share=float(np.count_nonzero((prior>0)&~occ)/max(1,prior.sum()))
    if vis_share<.48:return None
    support=cv2.dilate(prior,np.ones((7,7),np.uint8)).astype(bool)
    def clean_mask(raw_fg):
        count,labels,_,_=cv2.connectedComponentsWithStats(raw_fg.astype(np.uint8))
        ids=[i for i in range(1,count) if np.count_nonzero((labels==i)&support)>=max(16,.05*prior.sum())]
        if not ids:return None
        m=np.isin(labels,ids)&~occ
        if m.sum()<40 or np.count_nonzero(m&support)<.14*np.count_nonzero((prior>0)&~occ):return None
        return m
    fg=None
    if foreground is not None:
        fg_sam=cv2.resize(np.asarray(foreground,np.uint8)[y0:y1,x0:x1],(shape[1],shape[0]),interpolation=cv2.INTER_NEAREST)
        fg=clean_mask(fg_sam)
    if fg is None:
        reach=cv2.dilate(prior,np.ones((25,25),np.uint8));gc=np.full(shape,cv2.GC_BGD,np.uint8);gc[reach>0]=cv2.GC_PR_BGD;gc[prior>0]=cv2.GC_PR_FGD
        if (gc==cv2.GC_BGD).sum()>=30:
            cv2.setRNGSeed(20261123)
            try:
                cv2.grabCut(np.ascontiguousarray(rgb),gc,None,np.zeros((1,65)),np.zeros((1,65)),4,cv2.GC_INIT_WITH_MASK)
                fg=clean_mask(((gc==cv2.GC_FGD)|(gc==cv2.GC_PR_FGD)).astype(np.uint8))
            except cv2.error:fg=None
    if fg is None:return None
    return dict(mask=fg,valid=~occ,K=K,E=E,shape=shape,origin=lo,scale=scale,visible_share=vis_share,is_head=bool(is_head))

def fit_held(index,images,cameras,raw,tcp,Rg,relative_R,relative_t,maxiter=100,foregrounds=None,is_heads=None,allow_single=False,single_min_iou=.78,single_min_vis=.48):
    cad=model(index);Rg=np.asarray(Rg);tcp=np.asarray(tcp);R0=Rg@np.asarray(relative_R);t0=tcp+Rg@np.asarray(relative_t);all_obs=[]
    for i,(image,(K,E)) in enumerate(zip(images,cameras)):
        viewraw=raw[i] if isinstance(raw,list) else raw
        ih=bool(is_heads[i]) if is_heads is not None and i<len(is_heads) else False
        o=evidence(np.asarray(image),np.asarray(K),np.asarray(E),cad,R0,t0,viewraw,None if foregrounds is None else foregrounds[i],is_head=ih)
        if o is not None and o["visible_share"]>=.48:all_obs.append(o)
    wrist_obs=[o for o in all_obs if not o.get('is_head')]
    def max_base(oset):
        if len(oset)<2:return 0.
        rays=[(t0-o['E'][:3,3])/np.linalg.norm(t0-o['E'][:3,3]) for o in oset]
        return max(math.degrees(math.acos(np.clip(a@b,-1,1))) for a in rays for b in rays)
    obs=wrist_obs if len(wrist_obs)>=2 and max_base(wrist_obs)>=13. else all_obs
    fail=dict(accepted=False,views=len(obs),wrist_views=len(wrist_obs),reason='insufficient visible RGB views')
    if len(obs)>=2:
        baseline=max_base(obs)
        if baseline>=13.:
            def decode(p):return Rotation.from_rotvec(np.radians(p[3:])).as_matrix()@R0,t0+np.asarray(p[:3])/1000
            def overlaps(p):
                R,t=decode(p);scores=[]
                for o in obs:
                    pred=render(cad,R,t,o['K'],o['E'],o['shape'],o['origin'],o['scale'])
                    if pred is None:return [0.]*len(obs)
                    pred=pred.astype(bool);scores.append(float((pred&o['mask']).sum()/max(1,((pred|o['mask'])&o['valid']).sum())))
                return scores
            bounds=[(-42,42)]*3+[(-48,48)]*3
            fits=[differential_evolution(lambda p:1-np.mean(overlaps(p)),bounds,seed=seed,maxiter=maxiter,popsize=7,tol=.0015,polish=False,x0=np.zeros(6)) for seed in (0,1)]
            best=min(fits,key=lambda x:x.fun);R,t=decode(best.x);other=max(fits,key=lambda x:x.fun);R2,t2=decode(other.x);ious=overlaps(best.x);spread=float(np.degrees(Rotation.from_matrix(R.T@R2).magnitude()));mm=float(np.linalg.norm(t-t2)*1000)
            info=dict(accepted=False,views=len(obs),wrist_views=len(wrist_obs),baseline_deg=baseline,iou=ious,spread_mm=mm,spread_deg=spread,params=best.x.tolist(),visible_share=[o['visible_share'] for o in obs])
            ok_iou=all(v>=(.70 if o.get('is_head') else .79) for v,o in zip(ious,obs))
            if ok_iou and mm<=8.5 and spread<=10.5 and not np.any(np.abs(best.x)>=np.array([42]*3+[48]*3)-1):
                fitted_visible=[]
                for o in obs:
                    pred=render(cad,R,t,o['K'],o['E'],o['shape'],o['origin'],o['scale']).astype(bool)
                    fitted_visible.append(float((pred&o['valid']).sum()/max(1,pred.sum())))
                info['fitted_visible_share']=fitted_visible
                if min(fitted_visible)>=.48:
                    return dict(info,accepted=True,reason='two-view CAD fit',R=(Rg.T@R).tolist(),t=(Rg.T@(t-tcp)).tolist(),hole_tcp=(Rg.T@(R@cad['hole_center']+t-tcp)).tolist(),world_R=R.tolist(),world_t=t.tolist())
                fail=dict(info,reason='fit hidden behind robot')
            else:
                fail=dict(info,reason='weak or ambiguous silhouette fit')
        else:
            fail=dict(fail,reason='view rays too similar',baseline_deg=baseline)
    # Constrained single-view camera-plane refinement when requested as final fallback
    if allow_single and wrist_obs:
        o=max(wrist_obs,key=lambda q:q['visible_share'])
        Ec=o['E'][:3,:3]  # columns: cam right, cam up, cam back (-ray)
        def decode1(p):
            dt=Ec[:,0]*(p[0]/1000.)+Ec[:,1]*(p[1]/1000.)+Ec[:,2]*(p[2]/1000.)
            return Rotation.from_rotvec(np.radians(p[3:])).as_matrix()@R0,t0+dt
        def score1(p):
            R,t=decode1(p);pred=render(cad,R,t,o['K'],o['E'],o['shape'],o['origin'],o['scale'])
            if pred is None:return 1.
            pred=pred.astype(bool);iou=float((pred&o['mask']).sum()/max(1,((pred|o['mask'])&o['valid']).sum()))
            reg=1e-4*float(np.sum((p/np.array([22.,22.,5.,24.,24.,24.]))**2))
            return 1.-iou+reg
        b1=[(-22,22),(-22,22),(-5,5),(-24,24),(-24,24),(-24,24)]
        f1=differential_evolution(score1,b1,seed=0,maxiter=70,popsize=6,tol=.002,polish=False,x0=np.zeros(6))
        R,t=decode1(f1.x);pred=render(cad,R,t,o['K'],o['E'],o['shape'],o['origin'],o['scale'])
        if pred is not None:
            pred=pred.astype(bool);iou=float((pred&o['mask']).sum()/max(1,((pred|o['mask'])&o['valid']).sum()))
            fvis=float((pred&o['valid']).sum()/max(1,pred.sum()))
            if iou>=single_min_iou and fvis>=single_min_vis:
                return dict(accepted=True,views=1,wrist_views=1,iou=[iou],visible_share=[o['visible_share']],fitted_visible_share=[fvis],
                            params=f1.x.tolist(),reason='single-view constrained CAD fit',
                            R=(Rg.T@R).tolist(),t=(Rg.T@(t-tcp)).tolist(),hole_tcp=(Rg.T@(R@cad['hole_center']+t-tcp)).tolist(),world_R=R.tolist(),world_t=t.tolist())
    return fail
