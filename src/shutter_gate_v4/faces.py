"""B4 training-side geometry. Query clocks and support decisions in the frozen result only."""
from base4 import *
from fence import fence
import cv2,itertools,zipfile,encodings.cp437,ctypes,mmap
cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
W,HGT=1920,1080
shape=(HGT,W)
vehicle_unit={v['vehicle']:u for u in units for v in u['vehicles']}
active={v:len(u['emission'][v])for v,u in vehicle_unit.items() if u['emission'][v]}
methods=['native','U_zero','U_cache4','SH_zero','SH_cache4']
assert len(vehicle_unit)==23
corners=np.array(list(itertools.product([-1.,1.],repeat=3)))
def path_for(v):return J/'phaseA'/vehicle_unit[v]['unit']/'cases'/v
def area(uv):
 mask=np.zeros(shape,'u1')
 if len(uv)>=3:
  cv2.fillPoly(mask,[np.rint(np.clip(uv,-1.e6,1.e6)*16).astype('i4')],1,shift=4)
 return mask
def polygon(K,T,obj):
 d=surf.at(T,obj);assert d[:,2].min()>.25-1e-7
 return surf.project(K,d)
def projbox(K,c):
 # clip each of the twelve edges at the front plane
 z=c[:,2];p=list(c[z>=.25])
 for x in range(8):
  for bit in [1,2,4]:
   y=x^bit
   if x<y and (z[x]<.25)!=(z[y]<.25):
    p.append(c[x]+(c[y]-c[x])*(.25-z[x])/(z[y]-z[x]))
 return cv2.convexHull(surf.project(K,np.array(p)).astype('f'))[:,0] if len(p)>2 else []
def nearer(K,T,obs,uv):
 if not len(uv):return np.empty(0,bool)
 # Only positive rays inside a blocker's projected AABB can hit the blocker.
 pts=surf.at(T,surf.unproject(K,T,uv));good=pts[:,2]>.25
 result=np.zeros(len(uv),bool);lo=uv.min(0);hi=uv.max(0)
 for c,R,h in obs:
  cor=(corners*h)@R.T+c
  if np.all(cor[:,2]>0):
   u=surf.project(K,cor);a=u.min(0)-1.e-5;b=u.max(0)+1.e-5
   if (a>hi).any()or(b<lo).any():continue
   select=((uv>=a)&(uv<=b)).all(1)&good
  else:select=good
  idx=np.flatnonzero(select&~result)
  if len(idx):
   x=pts[idx];z=surf.intersection(np.zeros(3),x,[(c,R,h)])
   result[idx]=(1-z)*np.linalg.norm(x,axis=1)>.02
 return result
def mask_near(K,T,obs,m):
 y,x=np.nonzero(m)
 out=np.zeros(shape,'u1')
 for j in range(0,len(y),65536):
  v=y[j:j+65536];u=x[j:j+65536]
  out[v,u]=nearer(K,T,obs,np.c_[u,v])
 return out
def masks(K,E,boxes,tid,face,area_of_interest=None):
 empty=np.zeros(shape,'u1')
 if tid not in boxes:return (empty,)*4
 x,U,h=boxes[tid];C=E@surf.tf(U,x)
 if (abs(np.linalg.inv(C)[:3,3])<h).all():return (empty,)*4
 box=area(projbox(K,surf.at(C,corners*h)))
 plane,wh=surf.basis(surf.norms[surf.FACES.index(face)],h)
 T=C@plane;cor=surf.at(T,surf.corners(*wh))
 target=area(surf.project(K,cor)) if cor[:,2].min()>.25 else empty
 origin=np.linalg.inv(T)[:3,3]
 if origin[2]>=0:target=empty
 support=target if area_of_interest is None else (target|area_of_interest)
 other=mask_near(K,T,surf.blockers(E,K,boxes,tid),support)
 return box,target,other,target*(1-other)
def pack(path,**arrays):
 assert all(a.shape==shape for a in arrays.values())
 np.savez_compressed(path,**{k:np.packbits(a)for k,a in arrays.items()})
def unpack(path):
 with np.load(path,allow_pickle=False)as q:return {k:np.unpackbits(q[k]).reshape(shape).astype(bool)for k in q.files}
def camera(K,E,i,t,time0):
 return dict(k=K,r=E[:3,:3].T,t=E[:3,3],group=int(i),capture_time=int(t),unit=float(time0))
def interp_boxes(z0,z1,w):
 b={}
 for tid in sorted(set(z0)&set(z1)):
  c0,R0,h0=z0[tid][:3];c1,R1,h1=z1[tid][:3]
  T=surf.pose(surf.tf(R0,c0),surf.tf(R1,c1),w)
  b[tid]=T[:3,3],T[:3,:3],(h0+h1)*.5
 return b
