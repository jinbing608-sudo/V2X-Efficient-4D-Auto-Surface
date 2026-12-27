"""Vehicle-local vertical face search and depth/occupancy screening, CPU."""
from isolate import *
import cv2,numpy as np, pickle, math, time, itertools
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from scipy.stats import rankdata
cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
FACES=['front','rear','left','right']
norms=np.array([[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0]])
ez=np.array([0.,0,1.])
import extent
def canvas():
 w,h=extent.size
 return np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],'f')
def tf(U,p):
 a=np.eye(4);a[:3,:3]=U;a[:3,3]=p;return a
def at(T,x):return x@T[:3,:3].T+T[:3,3]
def project(K,p):
 q=p@K.T;return q[:,:2]/np.maximum(.001,q[:,2:])
def pose(a,b,r):
 u=a[:3,:3];z=R.from_matrix(u.T@b[:3,:3]).as_rotvec()
 return tf(u@R.from_rotvec(r*z).as_matrix(),a[:3,3]*(1-r)+b[:3,3]*r)
def interpolate(times,vals,t,fallback=None):
 j=np.searchsorted(times,t)
 if j<len(times) and times[j]==t:return vals[j]
 if j==0 or j==len(times) or times[j]-times[j-1]>500000000:return fallback
 return pose(vals[j-1],vals[j],(t-times[j-1])/(times[j]-times[j-1]))
def corners(w,h):return np.array([[-w,-h,0],[w,-h,0],[w,h,0],[-w,h,0.]])
def proj(K,T,pts):return project(K,at(T,pts))
def poly(mask):
 co,_=cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 if not co:return np.empty((0,2))
 c=max(co,key=cv2.contourArea)
 return c[:,0].astype(float)
def raster(pts,shape=None):
 if shape is None:shape=extent.size[::-1]
 m=np.zeros(shape,'uint8')
 if len(pts)>=3:cv2.fillPoly(m,[np.rint(pts).astype(np.int32)],1)
 return m
def unproject(K,T,uv):
 ray=np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K).T;normal=T[:3,2]
 p=ray*((normal@T[:3,3])/(ray@normal))[:,None]
 return at(np.linalg.inv(T),p)
def unit(x):return x/max(1.e-9,np.linalg.norm(x))
def basis(n,half,abc=(0.,0.,0.)):
 u=np.cross(ez,n);v=-ez
 w,h=abs(u)@half,half[2]
 a,b,d=abc
 z=unit(-n+a*u+b*v);x=unit(u+a*n);y=np.cross(z,x)
 return tf(np.stack([x,y,z],axis=1),n*(abs(n)@half+d)),np.array([w,h])
def intersection(eye,directions,boxes):
 # Directions point all the way to the candidate plane. t<1 means a nearer object.
 near=np.ones(len(directions))*np.inf
 for c,u,h in boxes:
    a=(eye-c)@u
    b=directions@u;b[np.abs(b)<1.e-9]=1.e-9
    m=(-h-a)/b;n=(h-a)/b
    lo=np.maximum(.001,np.minimum(m,n).max(1));hi=np.maximum(m,n).min(1)
    near=np.minimum(near,np.where(hi>=lo,lo,np.inf))
 return near
def occluded(T,uv,K,obs):
 if not len(obs):return np.zeros(len(uv),bool)
 p=at(T,unproject(K,T,uv));z=intersection(np.zeros(3),p,obs)
 return (1.-z)*np.linalg.norm(p,axis=1)>.02
def blockers(P,K,boxes,tid):
 obs=[]
 for b,(c,u,h) in boxes.items():
    if b==tid:continue
    cen=at(P,np.array(c));U=P[:3,:3]@u;rad=np.linalg.norm(h)
    if np.all(abs(cen@U)<np.array(h)+.2) or cen[2]+rad<=.25:continue
    obs.append((cen,U,np.array(h)))
 return obs
def gridshape(wh,short=240):
 # Planar crop with extra margin on each side.
 size=np.rint(np.minimum(wh/wh.min()*short,short*3)).astype(int)
 return size, (size*1.6).astype(int)
def transform(wh,T,K,short=240):
 size,large=gridshape(wh,short)
 local=2*wh/size
 J=np.array([[local[0],0,-large[0]*.5*local[0]],[0,local[1],-large[1]*.5*local[1]],[0,0,1]])
 return K@T[:3,[0,1,3]]@J,tuple(large.tolist()),size
def pointfit(loc,b,n):
 u=np.cross(ez,n);w,h=abs(u)@b,b[2];s=min(w,h);x=loc@u;y=-loc[:,2];z=loc@n-abs(n)@b
 m=(abs(x)<=w*1.04)&(y> -h*1.05)&(y<h*.87)&(abs(z)<.57*s)
 pts=np.c_[x[m],y[m],z[m]]
 if len(pts)<12:return None
 X=np.c_[pts[:,:2],np.ones(len(pts))];q=pts[:,2]
 # Deterministic robust consensus prior, fit shifts and small tilts, no hardwired footprint.
 abc=np.array([0.,0.,np.median(q)])
 for thresh in [.28,.19,.125,.085,.06,.045]:
    y0=q-X@abc
    a=1/(1+(y0/(s*thresh))**2)
    abc=np.linalg.solve(X.T@(X*a[:,None])+np.diag([s*s,s*s,0.])*len(q)*.005,X.T@(a*q))
 err=np.abs(q-X@abc)
 ok=err<.078*s
 scale=np.array([w,h])
 grid=np.floor((pts[ok,:2]/scale+1)*[3,3]).clip(0,5)
 cov=len(np.unique(grid,axis=0))/36
 stats=dict(support=int(ok.sum()),raw=len(q),fraction=float(ok.mean()),coverage=cov,mad=float(np.median(err)),
   p80=float(np.quantile(err,.8)),tilt=float(np.linalg.norm(abc[:2])),depth_bias=float(abc[-1]),extent=float(s))
 return stats,abc,loc[m][ok]
def select(data,tid):
 times=[r['tb']for r in data]
 boxes=[a['boxes'][tid] for a in data]
 btimes=[tf(u,c)for c,u,h in boxes];byface=[[]for _ in FACES];logs=[]
 for d,b,T in zip(data,boxes,btimes):
    P=d['P'];K=d['K'];h=np.array(b[2])
    tc=interpolate(times,btimes,d['t'],T);tl=interpolate(times,btimes,d['tl'],T)
    eye=np.linalg.inv(P@tc)[:3,3];loc=at(np.linalg.inv(tl),d['points'])
    obs=blockers(P,K,d['boxes'],tid)
    for j,n in enumerate(norms):
        F,wh=basis(n,h)
        view=unit(eye-F[:3,3]);cos=n@view
        if cos<2**-.5:continue
        C=P@tc@F
        xyz=at(C,corners(*wh))
        if xyz[:,2].min()<=.25:continue
        uv=project(K,xyz).astype('f')
        ar,clip=cv2.intersectConvexConvex(cv2.convexHull(uv),canvas())
        if ar<=0 or clip is None or np.ptp(clip.reshape(-1,2),axis=0).min()<64:continue
        full=cv2.contourArea(uv);comp=min(1.,ar/max(full,1.))
        q=np.linspace(-.95,.95,20);xy=np.stack(np.meshgrid(q,q),-1).reshape(-1,2)*wh
        pts=proj(K,C,np.c_[xy,np.zeros(len(xy))]);pts=pts[((pts>=0)&(pts<extent.size)).all(1)]
        if not len(pts):continue
        vis=float(1-occluded(C,pts,K,obs).mean())
        base=dict(i=d['i'],face=FACES[j],cos=float(cos),coverage=0.,visible=vis,area=ar,complete=comp,eligible=False)
        logs.append(base)
        fit=pointfit(loc,h,n)
        if fit is None:base['why']='few_laser';continue
        stats,abc,valid=fit;base.update(stats)
        if vis<.5:base['why']='occluded';continue
        if stats['support']<12 or stats['coverage']<.16:base['why']='sparse';continue
        S,wh=basis(n,h,abc)
        plane=P@tc@S
        if at(plane,corners(*wh))[:,2].min()<.25:base['why']='near';continue
        base.update(eligible=True,why='supported')
        byface[j].append(dict(d=d,T=tc,wh=wh,F=S,C=plane,H=C,obs=obs,stats=base,points=at(P@tc,valid),abc=abc))
 win=max(range(4),key=lambda j:(len(byface[j])>=6,sum(x['stats']['area'] for x in byface[j]),len(byface[j])))
 frames=byface[win]
 good=[f for f in frames if f['stats']['coverage']>=.25 and f['stats']['fraction']>=.62 and f['stats']['tilt']<.35 and f['stats']['p80']<.145*f['stats']['extent']]
 reason='ok'
 if len(frames)<6:reason='occluded' if sum(l['visible']<.5 for l in logs)>=6 else 'insufficient_lidar_or_views'
 elif len(good)<max(6,.55*len(frames)):reason='nonplanar_or_poor_spatial_support'
 if len(good)>=2:
    dirs=np.stack([x['T'][:3,0] for x in good])
    if np.min((dirs[:-1]*dirs[1:]).sum(1))<0:reason='heading_flip'
 info=dict(plane=FACES[win] if frames else None,supported=len(frames),reliable=len(good),reason=reason,stats=logs)
 for f in frames:f['reliable']=any(f is x for x in good)
 return info,frames
def load(frames):
 data=[]
 for i,(p,img) in frames.items():
    with open(p,'rb')as fp:z=pickle.load(fp)
    assert z['i']==int(i)
    z.update(K=np.array(z['K']),P=np.array(z['P']),img=img)
    data.append(z)
 return sorted(data,key=lambda r:r['t'])
