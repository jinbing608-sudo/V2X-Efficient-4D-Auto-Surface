"""Per-frame foreground visibility and plane-frame directional constraints."""
from surface import *
def nearest(f):
 d=f['d'];q=d['returns'].astype('d');K=d['K'];M=f['C'];n=M[:3,2]
 r=(q@n)/max(.01,n@M[:3,3])
 # Test the ray before the sheet, with allowance for unsynchronised LiDAR and the target thickness.
 gap=(1-r)*np.linalg.norm(q,axis=1)/np.maximum(r,.01)
 sel=(r>.04)&(gap>np.maximum(.50,.04*q[:,2]))
 uv=project(K,q[sel]);z=q[sel,2]
 a=at(np.linalg.inv(M),q[sel]/r[sel,None])
 ok=np.all(np.abs(a[:,:2])<=f['wh']*1.31,1)
 m=np.zeros(extent.size[::-1],'u1');x,y=np.rint(uv[ok]).clip(0,[extent.size[0]-1,extent.size[1]-1]).astype(int).T
 for rad in (6,12,20):
    idx=np.clip(np.rint((K[0,0]*.042/np.maximum(z[ok],1.))/6),1,3)==(1 if rad==6 else 2 if rad==12 else 3)
    tile=np.zeros_like(m);tile[y[idx],x[idx]]=1
    m|=cv2.dilate(tile,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*rad+1,2*rad+1)))
 return m
def direction(f,img,valid,S):
 # Work in metric coordinates after rectification. Use the interior, excluding the silhouette.
 h,w=valid.shape; y,x=np.ogrid[:h,:w]
 roi=valid&(np.abs(x-w/2)<.43*S[0])&(np.abs(y-h/2)<.37*S[1])
 g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
 gx,gy=[cv2.Sobel(g,cv2.CV_32F,*i)[roi]*(s/t) for i,s,t in zip([(1,0),(0,1)],S,f['wh'])]
 if not len(gx):return dict(energy_ratio=0.,flat=1.,condition=1e6)
 j=np.stack([gx,gy]).astype(float)
 e=j@j.T/len(gx)+np.eye(2)
 return dict(energy_ratio=float(e[0,0]/e[1,1]),flat=float(np.mean((np.abs(gx)+np.abs(gy))<(16*S[1]/f['wh'][1]))),condition=float(np.linalg.cond(e)))
def edges(f,img,valid,S):
 """Seek coherent contrast transitions crossing each end, with the LiDAR extent as prior."""
 wh=f['wh'];p=at(np.linalg.inv(f['C']),f['points'])
 out=[]
 for axis in (0,1):
    I=img if axis==0 else img.transpose(1,0,2)
    V=valid if axis==0 else valid.T
    a,b=I.shape[:2]
    indices=np.linspace(-.50,.50,51)
    rows=np.rint(a/2+indices*S[1-axis]/2).astype(int)
    for sign in [-1,1]:
        # A robust center/outer color change over an entire cross-section.
        laser=float(np.quantile(sign*p[:,axis]/wh[axis],.985))
        pos=np.arange(.68 if axis==0 else .42,1.25,2./S[axis])
        col=np.rint(b/2+pos*S[axis]*sign/2).astype(int)
        delta=max(2,int(.025*S[axis]));s=sign
        off=np.array([-delta,-2,-1,1,2,delta])*s
        idx=col[:,None]+off
        pixels=I[rows[:,None,None],idx].astype('f')
        support=V[rows[:,None,None],idx].all(2)
        sharp=np.linalg.norm(pixels[:,:,1:3].mean(2)-pixels[:,:,3:5].mean(2),axis=-1)
        wide=np.linalg.norm(pixels[:,:,0]-pixels[:,:,-1],axis=-1)
        grad=np.minimum(sharp/70,1.)*.65+np.minimum(wide/90,1.)*.35
        count=support.sum(0)
        val=(grad*support).sum(0)/np.maximum(count,1)
        val*=np.clip(count/24,0,1)
        prior=np.clip(laser,.85,1.05) if axis==0 else np.clip(laser,.54,1.)
        sm=cv2.GaussianBlur(val[:,None],(1,9),0)[:,0]
        best=np.argmax(sm-.20*np.abs(pos-prior))
        z=None
        if sm[best]>.13 and count[best]>=10:
            z=float(sign*pos[best])
        out.append(dict(x=z,score=float(sm[best]),laser=sign*laser,n=int(count[best])))
 return out
def combine(fs):
 # A flat, elongated patch can have a high raw corner count on intervening objects.
 longface=np.median([f['wh'][0]/f['wh'][1] for f in fs])>1.65
 weak=np.median([f['signal']['energy_ratio'] for f in fs])<.65 or np.median([f['signal']['flat']for f in fs])>.52
 active=bool(longface and weak)
 med=[]
 for l in range(4):
    vals=[f['ends'][l]['x'] for f in fs if f['ends'][l]['x'] is not None]
    med.append(float(np.median(vals)) if len(vals)>=2 else None)
 for f in fs:
    f['anchor']=active;f['median_ends']=med
    for l,r in enumerate(f['ends']):
        if med[l] is not None and r['x'] is not None and abs(r['x']-med[l])<.13:
            r['offset']=(r['x']-med[l])*f['wh'][l//2]
        else:r['offset']=None
 return active
