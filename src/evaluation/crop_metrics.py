import os,itertools,math,cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
assert Path('before_score.json').stat().st_mode&511==292
weights=[Path(os.environ.get('TORCH_HOME', Path.home()/'.cache/torch'))/'hub/checkpoints/alexnet-owt-7be5be79.pth']
scores=['A_psnr','A_mae','A_F1','B_psnr','B_mae','B_F1','ring_mae','global_psnr','ssim','lpips']
import types,ast,warnings,concurrent.futures as cf
assert os.environ['CUDA_VISIBLE_DEVICES']==''
import torch,lpips
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.hub.set_dir(str(Path(os.environ.get('TORCH_HOME', Path.home()/'.cache/torch'))/'hub'))
assert all(p.exists()for p in weights)
with warnings.catch_warnings():
 warnings.simplefilter('ignore')
 net=lpips.LPIPS(net='alex',verbose=False).eval().cpu()
assert next(net.parameters()).device.type=='cpu'
def getfuncs(p,names,g):
 nodes=[x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef)and x.name in names.split()]
 assert len(nodes)==len(names.split())
 exec(compile(ast.Module(nodes,type_ignores=[]),str(p),'exec'),g)
surf=types.SimpleNamespace()
g=dict(cv2=cv2,np=np,itertools=itertools,shape=(1080,1920),corners=np.array(list(itertools.product([-1.,1.],repeat=3))),surf=surf)
s=vars(surf);s.update(g);s.update(norms=np.array([[1.,0,0],[-1.,0,0],[0,1.,0],[0,-1.,0]]),FACES=['front','rear','left','right'],ez=np.array([0.,0,1.]))
getfuncs(Path('score_src/surface.py'),'tf at project unproject basis unit blockers corners intersection',s)
getfuncs(Path('score_src/faces.py'),'area projbox nearer mask_near masks',g)
metric=Path('score_src/metric4.py')
exec(compile(metric.read_text(),str(metric),'exec'),g)
calc,ring,masks,psnr=[g[k]for k in ('calc','ring','masks','psnr')]
def ss(a,b):
 filt=lambda x:cv2.GaussianBlur(x,(11,11),1.5)
 a=a.astype('f');b=b.astype('f')
 x=filt(a);y=filt(b);vx=filt(a*a)-x*x;vy=filt(b*b)-y*y;c=filt(a*b)-x*y
 z=((2*x*y+6.5025)*(2*c+58.5225))/((x*x+y*y+6.5025)*(vx+vy+58.5225))
 return float(z[5:-5,5:-5].mean(dtype='f8'))
def lim(coords,maxsize):
 half=max(32,(int(np.ptp(coords))+1)//2+13);mid=(int(coords.min())+int(coords.max()))//2
 lo=max(0,min(mid-half,maxsize-2*half));return slice(lo,min(lo+2*half,maxsize))
def evaluate(r,gt,y,images,arms):
 K,E=np.array(y['K']),np.array(y['E'])
 boxes={k:tuple(np.array(a)for a in f)for k,f in y['boxes'].items()}
 box,plane,near,face=masks(K,E,boxes,r['id'],r['face'],None)
 band=ring(box);nr=int(band.sum());near=(near>0)&(plane>0)
 gtedge=(cv2.Canny(gt,25,65)>0).astype('u1')
 yy,xx=np.nonzero(face);box_y,box_x=np.nonzero(box)
 status='B' if len(xx)else ('no_box' if r['id']not in boxes else 'invisible_box' if not len(box_x)else 'occluded' if plane.any()else 'no_visible_face')
 if len(xx):
  crop=np.s_[lim(yy,1080),lim(xx,1920)]
  target=gt[crop];h,w=target.shape[:2];ratio=min(1.,384/max(h,w));size=(max(64,round(w*ratio)),max(64,round(h*ratio)))
  arr=lambda x:cv2.resize(x,size,interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
  batch=[arr(target)]
 cache={};ans=[];t=images['T2']
 roi=[int(box_x.min()),int(box_y.min()),int(box_x.max())+1,int(box_y.max())+1]if len(box_x)else []
 for arm in arms:
  im=images[arm]
  assert im.shape==gt.shape==(1080,1920,3)
  key=r['paths'][arm][1]
  if key in cache:continue
  d=np.subtract(im,gt,dtype='i2');ab=np.abs(d).sum(2,dtype='i2');sse=np.einsum('ijk,ijk->ij',d,d,dtype='i4')
  edge=(cv2.Canny(im,25,65)>0).astype('u1')
  changes=np.any(im!=t,2)
  a=dict(global_psnr=psnr(int(sse.sum()),im.size//3),changed_px=int(changes.sum()),gt_near=int((changes&near).sum()),gt_near_px=int(near.sum()),ring_px=nr,ring_mae=int(ab[band].sum())/(3*nr)if nr else None,ssim=None,lpips=None)
  for region,mask in [('A',box),('B',face)]:a.update({region+'_'+k:v for k,v in calc(mask,gtedge,edge,ab,sse).items()})
  if len(xx):
   a['ssim']=ss(im[crop],target);batch.append(arr(im[crop]))
  cache[key]=a
 if len(xx):
  with torch.no_grad():
   pairs=torch.from_numpy(np.stack(batch)).permute(0,3,1,2).float()/127.5-1.
   ds=net(pairs[1:],pairs[:1].expand(len(pairs)-1,-1,-1,-1)).view(-1).tolist()
  assert len(ds)==len(cache)and np.isfinite(ds).all()
  for u,b in zip(ds,cache.values()):b['lpips']=u
 for arm in arms:
  rec={k:r[k]for k in ('scene','vehicle','id','cam','i','key','on','face','kind','move')}
  hh=r['paths'][arm][1]
  rec.update(arm=arm,status=status,roi=roi,sha=hh,**cache[hh])
  if arm in ('2D-SH3-int8','v4-strict')and not r['on']:assert not rec['changed_px']
  if arm=='v4-strict'and r['on']:assert rec['changed_px']>0
  for k in scores:rec['delta_'+k]=rec[k]-ans[0][k]if ans and rec[k]!=None and ans[0][k]!=None else (None if rec[k]==None else 0.0)
  ans.append(rec)
 return ans
