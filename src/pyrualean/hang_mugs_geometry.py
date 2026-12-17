"""Known mug CAD in body-bottom coordinates. No episode/layout/simulator access."""
from pathlib import Path
from functools import lru_cache
import numpy as np

@lru_cache(15)
def model(index):
    p=Path(__file__).with_name('hang_mugs_assets')/('mug_%02d.npz'%int(index))
    with np.load(p) as data:out={k:data[k].copy() for k in data.files}
    tri=out['vertices'][out['faces']];out.update(triangles=tri,tri_lo=tri.min(1),tri_hi=tri.max(1),bounds_lo=tri.min((0,1)),bounds_hi=tri.max((0,1)))
    return out

def transform(points,R,t):return np.asarray(points)@np.asarray(R).T+np.asarray(t)

def point_segment(p,a,b):
    d=b-a;t=np.clip(np.sum((p-a)*d,axis=-1)/np.maximum(np.sum(d*d,axis=-1),1e-15),0,1)
    return np.sum((p-a-t[...,None]*d)**2,axis=-1)

def point_triangle(p,tri):
    a,b,c=tri[:,0],tri[:,1],tri[:,2];u=b-a;v=c-a;n=np.cross(u,v);nn=np.sum(n*n,axis=1);w=p-a
    dist=np.sum(w*n,axis=1);proj=w-n*(dist/np.maximum(nn,1e-15))[:,None]
    uu=np.sum(u*u,axis=1);uv=np.sum(u*v,axis=1);vv=np.sum(v*v,axis=1);wu=np.sum(proj*u,axis=1);wv=np.sum(proj*v,axis=1);den=uu*vv-uv*uv
    s=(wu*vv-wv*uv)/np.maximum(den,1e-15);t=(wv*uu-wu*uv)/np.maximum(den,1e-15)
    edge=np.minimum.reduce([point_segment(p,a,b),point_segment(p,b,c),point_segment(p,c,a)])
    return np.where((s>=0)&(t>=0)&(s+t<=1)&(nn>1e-15),dist*dist/np.maximum(nn,1e-15),edge)

def segment_segment(a,b,c,d):
    u=b-a;v=d-c;w=a-c;aa=np.sum(u*u,axis=-1);bb=np.sum(u*v,axis=-1);cc=np.sum(v*v,axis=-1);dd=np.sum(u*w,axis=-1);ee=np.sum(v*w,axis=-1);den=aa*cc-bb*bb
    s=(bb*ee-cc*dd)/np.maximum(den,1e-15);t=(aa*ee-bb*dd)/np.maximum(den,1e-15)
    z=np.sum((w+s[...,None]*u-t[...,None]*v)**2,axis=-1)
    end=np.minimum.reduce([point_segment(a,c,d),point_segment(b,c,d),point_segment(c,a,b),point_segment(d,a,b)])
    return np.minimum(end,np.where((den>1e-15)&(s>=0)&(s<=1)&(t>=0)&(t<=1),z,np.inf))

def segment_mesh_gap(a,b,radius,cad,limit=.015):
    a=np.asarray(a);b=np.asarray(b);pad=radius+limit
    if np.any(cad['bounds_hi']<np.minimum(a,b)-pad) or np.any(cad['bounds_lo']>np.maximum(a,b)+pad):return limit
    ids=np.all(cad['tri_hi']>=np.minimum(a,b)-pad,axis=1)&np.all(cad['tri_lo']<=np.maximum(a,b)+pad,axis=1)
    tri=cad['triangles'][ids]
    if not len(tri):return limit
    gap=np.minimum(point_triangle(a,tri),point_triangle(b,tri))
    for i,j in [(0,1),(1,2),(2,0)]:gap=np.minimum(gap,segment_segment(a,b,tri[:,i],tri[:,j]))
    # A segment can pierce a face with both endpoints outside the triangle.
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);den=n@(b-a);num=np.sum(n*(tri[:,0]-a),axis=1);t=num/np.where(abs(den)>1e-15,den,1.)
    hit=a+t[:,None]*(b-a);inside=point_triangle(hit,tri)<1e-16;gap=np.where((abs(den)>1e-15)&(t>=0)&(t<=1)&inside,0.,gap)
    return float(np.sqrt(max(0,float(gap.min())))-radius-float(cad['surface_error_m']))
