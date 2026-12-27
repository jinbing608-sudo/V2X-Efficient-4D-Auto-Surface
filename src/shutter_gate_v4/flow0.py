"""No CUDA. Image motion measured only inside contiguous training blocks."""
import numpy.ma as ma
from isolate import *
import numpy as np,cv2,itertools,pickle,time,collections,math
cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
corners=np.array(list(itertools.product([-1.,1.],repeat=3)))
def projbox(K,c):
 z=c[:,2];p=list(c[z>=.25])
 for x in range(8):
  for bit in [1,2,4]:
   y=x^bit
   if x<y and (z[x]<.25)!=(z[y]<.25):
    p.append(c[x]+(c[y]-c[x])*(.25-z[x])/(z[y]-z[x]))
 if len(p)<=2:return None
 a=np.array(p)@K.T;uv=a[:,:2]/a[:,2:]
 return cv2.convexHull(uv.astype('f'))[:,0]
def polygons(K,E,boxes):
 out={}
 for t,b in boxes.items():
  x,R,h=b[:3];c=(x+(corners*h)@R.T)@E[:3,:3].T+E[:3,3]
  p=projbox(K,c)
  if p is None:continue
  out[t]=(np.clip(np.rint(p),-1e6,1e6).astype('i4'),float(c[:,2].mean()))
 return out
def obs(path,K,E,boxes,ids):
 im=cv2.imdecode(np.frombuffer(Path(path).read_bytes(),'u1'),1);gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
 a=np.zeros(gray.shape,'u1');lab=np.zeros(gray.shape,'i4');ps=polygons(K,E,boxes)
 for k,(p,d) in sorted(ps.items(),key=lambda x:-x[1][1]):
  cv2.fillConvexPoly(a,p,1);cv2.fillConvexPoly(lab,p,ids[k])
 a=cv2.dilate(a,np.ones((31,31),'u1'));a[:24]=1;a[-24:]=1;a[:,:24]=1;a[:,-24:]=1
 return gray,1-a,lab,ps
def progress(a,b,c):
 d=c-a;mag=np.linalg.norm(d,axis=1)
 f=((b-a)*d).sum(1)/np.maximum(.001,mag**2)
 return f,mag
def qstat(vals):
 n=len(vals)
 if n==0:return dict(N=0,f=None,iqr=None)
 l,mid,h=np.quantile(vals,[.25,.5,.75])
 return dict(N=n,f=float(mid),iqr=float(h-l))
def flow(tr,meta=None,ids=None):
 g,h,lab,_=tr[1];hh,ww=g.shape
 def pick(mask,n):return cv2.goodFeaturesToTrack(g,n,.01,10,mask=mask,blockSize=5)
 pts=pick(h,800);v=pick(cv2.erode((lab!=0).astype('u1'),np.ones((7,7),'u1')),500) if ids else None
 if pts is None and v is None:return dict(N=0,iqr=None,f=None,objects=[])
 p=np.concatenate([u.reshape(-1,2)for u in [pts,v]if u is not None]);typ=lab[p[:,1].astype(int),p[:,0].astype(int)]
 use=np.ones(len(p),bool);dst=[]
 def lk(a,b,c):return cv2.calcOpticalFlowPyrLK(a,b,c,None,winSize=(19,19),maxLevel=3)
 for g1,h1,l1,_ in [tr[0],tr[2]]:
  w,sel,e=lk(g,g1,p);back,z,eb=lk(g1,g,w)
  use&=(sel[:,0]==1)&(z[:,0]==1)&(np.linalg.norm(back-p,axis=1)<1)&(e[:,0]<20)&(eb[:,0]<20)
  u=np.rint(w).astype(int);use&=((u>=0)&(u<[ww,hh])).all(1)
  x,y=u[use].T;use[use]&=np.where(typ[use]==0,h1[y,x]>0,l1[y,x]==typ[use]);dst.append(w)
 f,mag=progress(dst[0],p,dst[1])
 res=qstat(f[(typ==0)&use&(mag>=4)]);res['objects']=[];res['static_matches']=int(((typ==0)&use).sum())
 if not ids:return res
 for key,nn in ids.items():
  uk=use&(typ==nn)
  if uk.sum()<4 or key not in meta[0][1] or key not in meta[2][1]:continue
  speed=float(np.linalg.norm(meta[2][1][key][0]-meta[0][1][key][0]))
  x=qstat(f[uk&(mag>=4)]);x.update(tid=key,travel=speed,slow=int((uk&(mag<1.)).sum()),tracked=int(uk.sum()),mag_med=float(np.median(mag[uk])))
  res['objects'].append(x)
 return res
