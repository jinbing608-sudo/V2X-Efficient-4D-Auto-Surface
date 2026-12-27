from segment import *
def refine(src,f,p0,key,matrix,prior=None):
 K=f['d']['K'];scale=f['scale'];n=len(key)
 seed=proj(K,matrix,p0)
 # Match in a common frame to remove scale and perspective before the forward/backward check.
 J=control(K,matrix)@np.linalg.inv(control(src['d']['K'],src['C']))
 rect=dict(gray=warp(f['gray'],J,extent.size),scale=src['scale'])
 aligned,v=flow(src,rect,key,key);back,w=flow(rect,src,aligned,key)
 nxt=trans(J,aligned);v&=((nxt>=0)&(nxt<[extent.size[0]-1,extent.size[1]-1])).all(1)
 u=np.rint(nxt).astype(int);valid=v&w&(np.linalg.norm(back-key,axis=1)<max(1.,scale*.003))&(np.linalg.norm(seed-nxt,axis=1)<.07*scale)
 valid[valid] &= f['block'][u[valid,1],u[valid,0]]==0
 valid &= ~static_suspects(key,nxt,seed,valid)
 f['fb']=int(valid.sum())
 if valid.sum()<10:return None
 H,inl=cv2.findHomography(key[valid],nxt[valid],cv2.RANSAC,max(2.2,.006*scale),maxIters=2000,confidence=.999)
 if H is None:return None
 valid[valid]=inl[:,0].astype(bool)
 if valid.sum()<max(.065*n,10):return None
 f['inliers']=int(valid.sum())
 pt=p0[valid];dst=nxt[valid];orig=f['C'];cv=np.linalg.inv(orig)
 boundary=cv2.morphologyEx(f['seg'],cv2.MORPH_GRADIENT,np.ones((3,3),'u1'))
 # Distance field is only used around inlying silhouette points.
 if len(src['seg_poly'])>5:
    sc=src['seg_poly'];sc=sc[::max(1,len(sc)//64)]
    edge=unproject(src['d']['K'],src['C'],sc)
    mask=cv2.resize(boundary,(boundary.shape[1]//2,boundary.shape[0]//2),interpolation=3)
    dist=cv2.distanceTransform((mask==0).astype('u1'),cv2.DIST_L2,3)*2.
 else:edge=None
 def residual(p):
    u=R.from_rotvec(p[:3]).as_matrix();t=p[3:]
    repro=(proj(K,tf(u,t),pt)-dst).ravel()
    plane=at(cv,pt@u.T+t)[:,2] /min(f['wh'])
    poseprior=np.r_[(t-orig[:3,3])/min(f['wh']),((u-orig[:3,:3])*2).ravel()]
    p0=[repro,plane*.8,poseprior*.55]
    if edge is not None:
        uv=proj(K,tf(u,t),edge).astype('f')*.5
        err=cv2.remap(dist,uv.reshape(-1,1,2),None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        p0.append(np.minimum(err.ravel()*.08,2.5))
    return np.concatenate(p0)
 q=np.r_[R.from_matrix(matrix[:3,:3]).as_rotvec(),matrix[:3,3]]
 ls=least_squares(residual,q,loss='soft_l1',f_scale=max(.7,.0018*scale),max_nfev=22,diff_step=2e-5)
 T=tf(R.from_rotvec(ls.x[:3]).as_matrix(),ls.x[3:])
 err=np.linalg.norm(proj(K,T,pt)-dst,axis=1)
 if np.median(err)>max(3.,scale*.009) or np.linalg.norm(T[:3,3]-orig[:3,3])>.90*min(f['wh']):return None
 return T,int(len(pt)),float(np.median(err)),float(np.median(abs(at(cv,at(T,pt))[:,2])))
def end_constraints(f):
 # Projected end-line maxima form the minima of 1-D edge distance fields.
 rows=[]
 for k,e in enumerate(f['ends']):
    delta=e['offset'];i=k//2
    if delta is None or abs(delta)>.06*f['wh'][i]:continue
    rows.append((i,delta,min(1.,e['score']*2),k))
 return rows
def anchor_refine(src,f,p0,key,pred,history):
 K=f['d']['K'];M=f['C'];L=np.linalg.inv(M)
 g=at(L,f['points']);scale=min(f['wh'])
 if not f['reliable'] or f['stats']['visible']<.5:return None
 # Warp reference into current plane coordinates. Reject any near returns in both directions.
 J=control(K,pred)@np.linalg.inv(control(src['d']['K'],src['C']))
 rect=dict(gray=warp(f['gray'],J,extent.size),scale=src['scale'])
 al,v=flow(src,rect,key,key);back,w=flow(rect,src,al,key)
 nxt=trans(J,al);est=proj(K,pred,p0);ix=np.rint(nxt).astype(int)
 valid=v&w&((ix>=0)&(ix<extent.size)).all(1)&(np.linalg.norm(back-key,axis=1)<max(1.,f['scale']*.003))
 valid&=~static_suspects(key,nxt,est,valid)
 valid[valid]&=f['block'][ix[valid,1],ix[valid,0]]==0
 valid&=np.linalg.norm(nxt-est,axis=1)<.065*f['scale']
 f['fb']=int(valid.sum());ok=np.zeros(len(key),bool)
 if valid.sum()>=10:
    H,good=cv2.findHomography(key[valid],nxt[valid],cv2.RANSAC,max(2.2,.006*f['scale']))
    if H is not None:ok[valid]=good.ravel().astype(bool)
 f['inliers']=int(ok.sum())
 z0=np.array(src.get('shift',[0.,0.]))
 desired=end_constraints(f)
 laser=[]
 for k,e in enumerate(f['ends'][:2]):
    delta=e['laser']-f['laser_median'][k]
    if abs(delta)<.08:laser.append(delta*f['wh'][0])
 have_visual=ok.sum()>=max(15,.08*len(key))
 if not desired and not laser and not have_visual:return None
 # Hold the LiDAR plane normal and depth. Fit only the animated in-plane displacement.
 def terms(d):
    eq=[(d-history)/[.145,.085],d/[.31,.14]]
    if have_visual:
        eq.append((duv-d)/[.21,.078]*np.sqrt(18./len(duv)))
    if laser:eq.append((d[0]-np.array(laser))/.18)
    for ax,delta,w,k in desired:
        eq.append(np.atleast_1d((d[ax]-delta)*w/(.022 if ax==0 else .040)))
    return np.concatenate([x.ravel()for x in eq])
 if have_visual:duv=unproject(K,M,nxt[ok])[:,:2]-p0[ok,:2]+z0
 estd=least_squares(terms,np.zeros(2),loss='soft_l1',max_nfev=18).x
 d=estd-z0
 T=M@tf(np.eye(3),np.r_[d,0.])
 reliable_u=[abs(d[0]+z0[0]-a)for axis,a,w,idx in desired if axis==0]
 # Reject unsafe shifts, including a large unresolved mismatch at both ends.
 if np.linalg.norm(d)>.27*scale or (reliable_u and min(reliable_u)>.18*scale):return None
 f['shift']=estd.tolist()
 f['algorithm']='anisotropic_anchored' if have_visual and desired else 'lidar_anchor_fallback'
 f['anchored_by']=dict(line_terms=len(desired),end_ranges=len(laser),visible_flow=bool(have_visual))
 err=np.linalg.norm(proj(K,T,p0[ok])-nxt[ok],axis=1)
 return T,int(ok.sum()),float(np.median(err)) if len(err)else 0.,float(np.median(abs(g[:,2])))
def full_prediction(prev,f,M):
 return f['C']@np.linalg.inv(prev['C'])@M
def track(fs,j):
 src=fs[j];key=src['key'][:380]
 if len(key)<12:return {}
 for f in fs:
    f.update(algorithm='safety_reject',fb=0,inliers=0,shift=[0.,0.],anchored_by={},veto=0)
 p0=unproject(src['d']['K'],src['C'],key)
 T={j:(src['C'],len(key),0.,0.)}
 src['algorithm']='reference'
 if src['anchor']:
    med=[np.median([g['ends'][l]['laser']for g in fs])for l in range(2)]
    for f in fs:f['laser_median']=med
    for a in (0,1):
        evidence=[x for ax,x,w,k in end_constraints(src)if ax==a]
        src['shift'][a]=float(np.median(evidence))if evidence else 0.
 for direction in (-1,1):
    last=j;older=None
    for k in range(j+direction,len(fs) if direction==1 else -1,direction):
        f=fs[k];prev=fs[last]
        gap=abs(f['d']['t']-prev['d']['t'])*1.e-9
        M=T[last][0];pred=full_prediction(prev,f,M);cv2.setRNGSeed(31)
        if gap>.65:pred=f['C']
        if f['anchor']:
            history=np.array(prev['shift'])
            if older is not None and gap<.50:
                dt=abs(prev['d']['t']-fs[older]['d']['t'])*1e-9
                history+=np.clip((history-fs[older]['shift'])*gap/dt,-.05,.05)
            if gap>.65:history*=0
            q=anchor_refine(src,f,p0,key,pred,history)
        else:
            old=proj(prev['d']['K'],M,p0);est=proj(f['d']['K'],pred,p0)
            candidates=[]
            if gap<=.65:
                y,v=flow(prev,f,old,est)
                u=np.rint(y).astype(int);v&=((u>=0)&(u<extent.size)).all(1)
                static=static_suspects(old,y,est,v)&v;v&=~static
                f['veto']=int(static.sum())
                v[v]&=f['block'][u[v,1],u[v,0]]==0
                if v.sum()>=10:
                    H,inl=cv2.findHomography(old[v],y[v],cv2.RANSAC,max(2.,.005*f['scale']))
                    if H is not None and inl.sum()>=10:
                        ok,rv,p=cv2.solvePnP(p0,trans(H,old),f['d']['K'],None,R.from_matrix(pred[:3,:3]).as_rotvec(),pred[:3,3].copy(),True)
                        if ok:candidates.append(tf(R.from_rotvec(rv.ravel()).as_matrix(),p.ravel()))
            candidates.append(pred)
            q=None
            for candidate in candidates:
                q=refine(src,f,p0,key,candidate)
                if q is not None:break
            if q is not None:f['algorithm']='visual_full'
            elif f['reliable'] and len(end_constraints(f))>=2:
                f['laser_median']=[np.median([g['ends'][l]['laser']for g in fs])for l in range(2)]
                q=anchor_refine(src,f,p0,key,pred,np.zeros(2))
                if q:f['algorithm']='lidar_anchor_fallback'
        if q is not None:T[k]=q;older,last=last,k
 for k in sorted(T):
    if k-1 in T and k+1 in T and k!=j and all(fs[x]['algorithm']!='lidar_anchor_fallback' for x in (k-1,k,k+1)):
        a,b,c=[fs[x]['d']['t']for x in (k-1,k,k+1)]
        if c-a<=500000000:
            T[k]=(pose(T[k][0],pose(T[k-1][0],T[k+1][0],(b-a)/(c-a)),.018),*T[k][1:])
 return T
