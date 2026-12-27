from vote import *
from snap import snap,ground_guard
def smooth_path(cost):
 # Cyclic star contour in normalized coordinates, second traversal removes open-seam effect.
 n,bins=cost.shape
 steps=np.arange(-4,5)
 off=(np.arange(bins)[None,:]+steps[:,None]).clip(0,bins-1)
 old=np.zeros(bins);back=np.zeros((n,bins),'i')
 penalty=.097*steps[:,None]**2
 for i in range(n*2):
    q=old[off]+penalty
    k=q.argmin(axis=0)
    old=q.min(axis=0)+cost[i%n]
    back[i%n]=off[k,np.arange(bins)]
 idx=old.argmin();out=np.zeros(n,'i')
 for i in reversed(range(n)):
    out[i]=idx;idx=back[i,idx]
 return out
def vote(fs,j,T,store=None):
 img,m,v,H,M,S=rectified(fs,j,T)
 vis=v.sum(0,dtype='i')
 nvis=np.maximum(vis,1)
 mu=np.einsum('nijk,nij->ijk',img,v,dtype='f')/nvis[:,:,None]
 var=np.zeros_like(mu)
 for a,h in zip(img,v):var+=(a-mu)**2*h[:,:,None]
 dev=(var.mean(2)/nvis)**.5
 votes=(m*v).sum(0)/nvis
 # Trace radial cuts, estimate a stable boundary using color, motion and graph cut support.
 y,x=np.indices(votes.shape);cy,cx=(np.array(votes.shape)-1)/2
 seed=(votes>.8)&(vis>=.4*len(T))
 if seed.sum()>20:
    cx+=np.clip(x[seed].mean()-cx,-.11*S[0],.11*S[0])
    cy+=np.clip(y[seed].mean()-cy,-.11*S[1],.11*S[1])
 a=np.arange(1440)*2*np.pi/1440
 ray=np.c_[np.cos(a),np.sin(a)];ray/=np.max(abs(ray),axis=1,keepdims=True)
 r=np.arange(0.,1.41,1/300)
 xy=(np.array([cx,cy])+ray[:,None,:]*(S/2)*r[None,:,None]).astype('f')
 def sample(x):return cv2.remap(x.astype('f'),xy,None,1,borderMode=cv2.BORDER_REPLICATE)
 def smooth(x,s=.78):return cv2.GaussianBlur(x,(0,0),s,sigmaY=.92)
 def diff(y,g=3):return np.roll(y,-g,axis=1)-np.roll(y,g,axis=1)
 rgb=smooth(sample(mu));std=smooth(sample(dev));frac=smooth(sample(votes),1.1)
 measured=sample(vis)>=max(3,len(T)*.28)
 inside=np.roll(frac,3,axis=1);outside=np.roll(frac,-3,axis=1)
 edge=np.linalg.norm(diff(rgb),axis=2)
 noise=diff(std,3)

 score=1.2*np.tanh(edge/32)+np.clip(noise/18,-.6,1)+1.05*(inside-outside)
 score+=.24*np.clip((r-.65)*4,-1.,1.)
 score[~measured]-=2.
 start,end=round(.5*300),round(1.32*300)
 order=smooth_path(-score[:,start:end])+start
 order=gaussian_filter1d(order.astype(float),.9,mode='wrap')
 q=np.array([cx,cy])+ray*(S/2)*(order[:,None]/300)
 q,measure=snap(q,mu,dev,votes,vis,S,len(T))
 fs[j]['snapped']=measure
 seg=raster(q,vis.shape)
 # Remove never observed parts. Keep a single connected shell.
 safe=seg&(vis>=max(2,len(T)*.2))
 if fs[j]['anchor']:
    # Vote only on known pixels. Recover small internal islands occluded by a pole via the outer contour.
    safe=seg&(vis>=max(2,len(T)*.15))
 bound,quality0=ground_guard(mu,vis,S,len(T))
 measure["ground_guard"]=quality0;measure["trim"]=int((safe&~bound).sum())
 safe=safe&bound
 contour=poly(safe)
 if len(contour)<3:return None
 coords=trans(H,contour)
 quality=float(np.mean(score[np.arange(len(order)),order.round().astype(int)]))
 if store:
    g=mu.clip(0,255).astype('u1')
    cv2.polylines(g,[np.int32(contour)],True,(45,30,255),2)
    cv2.imwrite(str(store/'vote.jpg'),g)
    # Save counts/angle/plane support per texel. Observed support is not a background estimate.
    hit=np.zeros_like(vis,dtype='f');err=hit.copy();angles=hit.copy()
    for k,tt in zip(sorted(T),v):
        f=fs[k];g0=control(f['d']['K'],T[k][0])@M
        mask=warp(np.ones_like(f['block']),g0,vis.shape[::-1],0)
        hit+=mask.astype(float)-tt;angles+=tt*f['stats']['cos'];err+=tt*f['stats']['mad']
    np.savez_compressed(store/'visibility.npz',contour=contour,seen=vis.astype('u1'),occluded=hit.astype('u1'),plane_mad=(err/nvis).astype('f'),cos_view=(angles/nvis).astype('f'),votes=votes.astype('f'),mask=safe,H=H,M=M)
 return unproject(fs[j]['d']['K'],fs[j]['C'],coords),quality
def debug(k):
 items=read('plan/'+k+'_files.json');a=read('plan/'+k+'.json')
 out=Path('sandbox')/('check_'+k)
 allow([s for g in items.values()for s in g],out)
 info,fs=select(load(items),a['track'])
 prepare(fs);pick,mid=rank(fs)
 for j in sorted(set([pick,mid])):
    u=out/str(j);u.mkdir(exist_ok=True)
    T=track(fs,j);print(k,j,len(T),sorted(set(range(len(fs)))-set(T)),flush=True)
    obj,q=vote(fs,j,T,u)
    tiles=[]
    for x in np.linspace(0,len(T)-1,6).astype(int):
        idx=sorted(T)[x]
        f=fs[idx]
        pts=proj(f['d']['K'],T[idx][0],obj)
        im=f['pic'].copy();cv2.polylines(im,[pts.round().astype('i')],True,(45,40,255),3)
        tiles.append(cv2.resize(im,(480,300),interpolation=3))
    cv2.imwrite(str(u/'fit.jpg'),np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,6,2)]))
    print('score',q)
if __name__=='__main__':debug(sys.argv[1])
