from anchor import *
def trans(H,x):
 return cv2.perspectiveTransform(np.asarray(x,'f').reshape(-1,1,2),H).reshape(-1,2)
def warp(im,H,sz,method=1):
 return cv2.warpPerspective(im,H,sz,flags=method|cv2.WARP_INVERSE_MAP)
def rgb(f):return cv2.imdecode(np.frombuffer(Path(f['d']['img']).read_bytes(),'u1'),1)
def shapeof(f):
 return np.ptp(proj(f['d']['K'],f['C'],corners(*f['wh'])),axis=0).min()
def segment(f):
 K=f['d']['K'];C=f['C'];wh=f['wh'];pic=f['pic']
 short=int(np.clip(round(shapeof(f)/3),120,220))
 H,sz,S=transform(wh,C,K,short)
 uv=warp(pic,H,sz)
 y,x=np.indices(uv.shape[:2])
 frame=trans(H,np.stack((x,y),axis=-1))
 inframe=((frame>=0)&(frame<[extent.size[0]-1,extent.size[1]-1])).all(1).reshape(x.shape)
 # Min-depth samples over the expanded plane including objects touching the silhouette
 X,Y=np.meshgrid(np.linspace(0,sz[0]-1,64),np.linspace(0,sz[1]-1,64))
 near=occluded(C,trans(H,np.c_[X.ravel(),Y.ravel()]),K,f['obs']).reshape(64,64)
 occ=cv2.resize(near.astype('uint8'),sz,interpolation=0)>0
 near3=nearest(f)
 occ|=warp(near3,H,sz,0).astype(bool)
 f['near3']=int(near3.sum())
 f['signal']=direction(f,uv,inframe&~occ,S)
 f['ends']=edges(f,uv,inframe&~occ,S)
 norm=np.maximum(abs((x-sz[0]/2)*2/S[0]),abs((y-sz[1]/2)*2/S[1]))
 seed=np.zeros_like(x,'uint8')
 a=trans(np.linalg.inv(H),project(K,f['points']))
 for u,v in np.rint(a).astype(int):
    if 0<=v<sz[1] and 0<=u<sz[0] and norm[v,u]<.91:
        seed[v,u]=1
 seed=cv2.dilate(seed,np.ones((3,3),'u1'))>0
 labels=np.where(norm<=.96,3,2).astype('uint8')
 labels[(norm<.55)|seed]=1
 labels[(norm>1.18)|~inframe]=0
 labels[occ&inframe&(norm<=1.18)]=2
 if (labels==1).sum()>5:
    cv2.setRNGSeed(17)
    cv2.grabCut(uv,labels,None,np.zeros((1,65)),np.zeros((1,65)),3,cv2.GC_INIT_WITH_MASK)
    m=(labels&1).astype('u1');m[occ|~inframe]=0
    # Keep multiple components separated by occlusion as long as they have seeds.
    n,lab,stats,_=cv2.connectedComponentsWithStats(m)
    ok=stats[:,4]>.012*np.prod(S);ok[0]=False;m=ok[lab].astype('u1')
 else:m=np.zeros_like(labels)
 m[occ|~inframe]=0
 mk=cv2.warpPerspective(m,H,extent.size,flags=cv2.INTER_NEAREST)
 block=cv2.warpPerspective(occ.astype('u1'),H,extent.size,flags=0)|near3
 mk[block>0]=0
 f['block']=block;f['seg']=mk.copy()
 f['seg_poly']=poly(f['seg']);f['roi']=mk
 f['frac']=float(m.sum()/np.prod(S))
 f['scale']=float(shapeof(f))
 f['gray']=cv2.cvtColor(pic,cv2.COLOR_BGR2GRAY)
def features(f):
 s=max(64,f['scale'])
 m=cv2.erode(f['roi'],np.ones((7,7),'u1'))
 key=cv2.goodFeaturesToTrack(f['gray'],int(np.clip(m.sum()/(s*.014)**2,60,640)),.001,max(3.,s*.012),mask=m,blockSize=5)
 return key[:,0] if key is not None else np.empty((0,2),'f')
def flow(f,g,src,est):
 if len(src)==0:return src,np.array([],bool)
 src=np.ascontiguousarray(src,dtype='f');est=np.ascontiguousarray(est,dtype='f')
 w=int(np.clip(f['scale']*.034,17,39))|1
 out,status,_=cv2.calcOpticalFlowPyrLK(f['gray'],g['gray'],src,est.copy(),winSize=(w,w),maxLevel=3,criteria=(3,26,.01),flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
 ok=(status.ravel()>0)&((out>=0)&(out<[extent.size[0]-1,extent.size[1]-1])).all(1)
 return out,ok
def control(K,T):return K@T[:3,[0,1,3]]
def prepare(frames):
 for f in frames:
    f['pic']=rgb(f);segment(f);f['key']=features(f)
 combine(frames)
 for i,f in enumerate(frames):
    src=f['key']
    j=i+1 if i+1<len(frames) else i-1
    dest=frames[j]
    guess=trans(control(dest['d']['K'],dest['C'])@np.linalg.inv(control(f['d']['K'],f['C'])),src)if len(src) else src
    nxt,ok=flow(f,dest,src,guess)
    back,v=flow(dest,f,nxt,src)
    valid=ok&v&(np.linalg.norm(back-src,axis=1)<max(1.,.003*f['scale']))
    fixed=static_suspects(src,nxt,guess,valid)&valid
    f['stationary']=int(fixed.sum())
    for u,v in np.rint(src[fixed]).astype(int):cv2.circle(f['block'],(u,v),9,1,-1)
    f['key']=src[~fixed]
    f['seg'][f['block']>0]=0
    f['seg_poly']=poly(f['seg'])
    f['texture']=float((valid[:100]&~fixed[:100]).sum()/max(1,len(src[:100])))
def static_suspects(start,observed,pred,valid=None):
 if len(start)==0:return np.zeros(0,bool)
 m=(np.linalg.norm(observed-start,axis=1)<1.7)&(np.linalg.norm(pred-start,axis=1)>8.)
 if valid is None:valid=np.ones(len(start),bool)
 n_val=int(np.asarray(valid,bool).sum())
 if n_val>0 and int((m&valid).sum())>=0.50*n_val:
    return np.zeros(len(start),bool)
 return m
def rank(frames):
 quality=np.array([[min(1.,round(f['stats']['complete'],3)),f['stats']['coverage'],f['stats']['cos'],f['texture']]for f in frames])
 scores=rankdata(quality,axis=0).mean(axis=1)/len(quality)
 for f,x in zip(frames,scores):f['rank']=float(x)
 ts=np.array([f['d']['t']for f in frames])
 mid=(ts[0]+ts[-1])/2
 good=[j for j,f in enumerate(frames)if f['reliable']and f['stats']['visible']>=.75 and f['stats']['complete']>=.72 and .36<f['frac']<1.31 and len(f['key'])>=12]
 if not good:return None,None
 if frames[0]['anchor']:
    good0=[k for k in good if frames[k]['stats']['complete']>=.97]
    if good0:good=good0
 return min(good,key=lambda j:(-scores[j],abs(ts[j]-mid),ts[j])),min(range(len(frames)),key=lambda j:(abs(ts[j]-mid),ts[j]))
