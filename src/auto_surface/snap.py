from surface import *
def snap(q,mu,dev,votes,vis,S,n):
 # Unit outward normal in canonical pixel coordinates for the cyclic CCW path.
 def sm(a,s):return gaussian_filter1d(a,s,axis=0,mode='wrap')
 tang=sm(np.roll(q,-6,0)-np.roll(q,6,0),3.)
 normal=np.stack((tang[:,1],-tang[:,0]),1)
 normal/=np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1.e-7)
 step=.5
 d=np.arange(-int(S[1]*.04),int(S[1]*.04)+1)*step
 xy=q[:,None,:]+d[None,:,None]*normal[:,None,:]
 def samp(a,r=0):
    u=(xy+r*normal[:,None,:]).astype('f')
    return cv2.remap(a.astype('f'),u,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
 grad=np.linalg.norm(samp(mu,1.35)-samp(mu,-1.35),axis=2)
 delta=samp(dev,3)-samp(dev,-3);flip=samp(votes,-3)-samp(votes,3)
 evidence=np.maximum(np.clip(delta/10,0,1),np.clip(flip/.4,0,1))
 supported=(samp(vis,3)>=max(2,n*.22))&(samp(vis,-3)>=max(2,n*.22))
 strength=np.tanh(grad/80)*(.2+.8*evidence)*supported
 score=sm(strength,2.0)-.13*(d/max(.1,d.max()))**2
 idx=np.argmax(score,1);rr=np.arange(len(q))
 keep=(score[rr,idx]>.23)&(grad[rr,idx]>17)&(evidence[rr,idx]>.06)
 move=np.where(keep,d[idx],0.)
 # No downward expansion into recesses or shadows, even when high-contrast.
 lower=(normal[:,1]>.40)
 move=sm(move,2.0)
 move[lower]=np.minimum(move[lower],0.)
 return q+move[:,None]*normal,dict(snap_count=int(keep.sum()),top_out_px=float(move[normal[:,1]<-.7].mean()),max_bottom_out=float(np.max(move[lower],initial=0)),max_norm=float(abs(move).max()))
def ground_guard(mu,vis,S,n):
 # A broad, persistent transition from painted material to the dark undercarriage
 # defines a conservative upper bound on the mask. This operation can only remove pixels.
 h,w=vis.shape;cx=w/2;cy=h/2
 xx=np.rint(cx+np.linspace(-.63,.63,121)*S[0]/2).astype(int)
 bright=mu.max(2).astype('f')
 k=max(2,int(np.rint(S[1]*.009)))
 small=cv2.blur(bright,(3,k))
 outer=cv2.blur(bright,(3,k*3))
 rows=np.arange(int(cy+.12*S[1]),int(cy+.55*S[1]))
 slopes=np.arange(-.16,.161,.005)
 y=rows[None,:,None]+np.rint(slopes[:,None,None]*(xx-cx)).astype(int)
 y=np.clip(y,k*3,h-3*k-1)
 a=small[y-k,xx];b=outer[y+2*k,xx];support=(vis[y,xx]>=n*.25)
 ratio=((a-b)/(a+12)).clip(0,1)
 value=np.where(support,ratio,0.)
 score=np.mean(value,axis=2)
 si,ri=np.unravel_index(np.argmax(score),score.shape)
 strength=score[si,ri];fraction=np.mean(value[si,ri]>.20)
 slope=slopes[si];intercept=rows[ri]
 valid=bool(strength>.235 and fraction>.45)
 # Localise the darkening transition symmetrically. Only trim at the first supported ridge.
 if valid:
    shifts=np.arange(-k,k+1)
    probe=intercept+shifts[:,None]+np.rint(slope*(xx-cx)).astype(int)
    r=np.clip(k//2,1,4)
    edge=np.median(small[probe-r,xx]-small[probe+r,xx],axis=1)
    if edge.max()>8:intercept+=shifts[np.argmax(edge)]
 upper=np.ones((h,w),bool)
 if valid:upper=np.arange(h)[:,None]<=intercept+(np.arange(w)-cx)*slope
 return upper,dict(active=valid,slope=slope,intercept=intercept,contrast=strength,fraction=fraction)
