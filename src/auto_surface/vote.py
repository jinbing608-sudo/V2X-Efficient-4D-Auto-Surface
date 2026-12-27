from motion import *
def rectified(fs,j,T):
 H,sz,S=transform(fs[j]['wh'],fs[j]['C'],fs[j]['d']['K'],short=int(np.clip(fs[j]['scale']*.65,240,512)))
 plane=np.linalg.inv(control(fs[j]['d']['K'],fs[j]['C']))@H
 crops=[];masks=[];vis=[];grad=[];matrices=[]
 for k in sorted(T):
    f=fs[k];g=control(f['d']['K'],T[k][0])@plane
    a=warp(f['pic'],g,sz)
    m=warp(f['seg'],g,sz,0)
    b=warp((1-f['block']).astype('u1'),g,sz,0)
    crops.append(a);masks.append(m);vis.append(b)
    matrices.append(g)
 return np.stack(crops),np.stack(masks),np.stack(vis),H,plane,S
def preview(fs,j,T,out):
 pic,m,v,H,plane,S=rectified(fs,j,T)
 print(len(T),sorted(set(range(len(fs)))-set(T)),S,flush=True)
 s=np.maximum(1,v.sum(0));frac=m.sum(0)/s
 a=((pic*v[:,:,:,None]).sum(0)/s[:,:,None]).astype('u1')
 std=np.sqrt(np.maximum(0,((pic.astype('f')**2)*v[:,:,:,None]).sum(0)/s[:,:,None]-a.astype('f')**2))
 q=a.copy()
 for b in [.5,.8]:
    cv2.polylines(q,[np.rint(poly(frac>b)).astype('i')],True,(165,45,255) if b==.5 else (0,255,255),2)
 cv2.imwrite(out,cv2.resize(np.hstack([a,q,(np.clip(std*4,0,255)).astype('u1')]),(1260,460)))
if __name__=='__main__':
 name=sys.argv[1];items=read('plan/'+name+'_files.json');args=read('plan/'+name+'.json')
 allow([p for v in items.values()for p in v],f'sandbox/m_{name}')
 z=time.monotonic();info,fs=select(load(items),args['track'])
 prepare(fs);j,mid=rank(fs);print(name,j,mid,time.monotonic()-z,flush=True)
 if j is not None:
    for r in sorted({j,mid}):
        T=track(fs,r);print(r,len(T),time.monotonic()-z)
        preview(fs,r,T,f'sandbox/m_{name}/{r}.jpg')
