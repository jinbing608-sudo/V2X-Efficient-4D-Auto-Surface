from base import *
guard('bg','bg')
from engine import *
def train(arm,seed_id,m,ego,data):
 t0=time.monotonic()
 d=Path(f'trainbg/{arm}_{seed_id}');d.mkdir()
 delta=torch.nn.Parameter(torch.zeros((len(m.owners),4),device='cuda'))
 opt=torch.optim.Adam([delta],lr=.02,eps=1e-9)
 colorcap,minop=(.8,-10.)if arm=='new'else(.30,-2.)
 log=[];order=[];seed=np.random.default_rng(seed_id)
 for epoch in range(20):
  loss_sum=0.
  opt.param_groups[0]['lr']=.018*(.15**(epoch/19))
  for g in seed.permutation(list(ego)):
   order.append(int(g));obs,y,roi,n=data[g]
   opt.zero_grad(set_to_none=True)
   pred=back(obs,delta)
   diff=pred-y
   obj=((diff.square()+.000016).sqrt()*roi).sum()/(3*n)
   reg=.020*delta[:,:3].square().mean()+.0004*delta[:,3].square().mean()
   (obj+reg).backward()
   if delta.grad is None:raise RuntimeError()
   delta.grad[:,3]*=4.
   opt.step()
   with torch.no_grad():
    delta[:,:3].clamp_(-colorcap,colorcap)
    delta[:,3].clamp_(minop,2.)
   loss_sum+=float(obj.detach())
  log.append(loss_sum/len(data));print(epoch+1,log[-1],round(time.monotonic()-t0,1),flush=True)
 assert not delta[m.owners!=0].count_nonzero() and torch.isfinite(delta).all()

 with torch.no_grad():
  if arm in ['new','old']:
   for g,(obs,y,roi,n) in data.items():
    np.save(d/f'{g}.npy',back(obs,delta).half().cpu().numpy())
 torch.save(delta.detach().cpu(),d/'adapter.pt')
 put(d/'log.json',dict(arm=arm,seed=seed_id,steps=560,loss=log,order=order,dc_limit=colorcap,opacity_min=minop,opacity_lower_hits=int((delta[:,3]<=minop).sum()),weights=sha(d/'adapter.pt'),changed=int(delta.abs().sum(1).count_nonzero()),seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated()))

def run():
 from itertools import product
 ego,_,M,_,obj,_=geo()
 m=load_checkpoint('T2')
 remove=np.load('trainbg/prune.npy');assert len(remove)==487
 boxes={x['group']:x for x in read('inputs/sweep.json')}
 stats={}
 print('T2',len(m.owners),'removed',len(remove),flush=True)
 valid=torch.ones_like(m.owners,dtype=torch.bool);valid[remove]=False
 assert (m.owners[~valid]==0).all()
 for arm in ['new']:
  data={};span=23 if arm=='old'else 5
  for g,c in ego.items():
   p=mask(proj(c,M[g],obj))
   inner=cv2.dilate(p,np.ones((span,span),'u1')).astype(bool)
   b=boxes[g];corners=np.array(list(product([-.5,.5],repeat=3)))*b['size']@np.array(b['rotation']).T+b['center']
   box=mask(cv2.convexHull(proj(c,camera(c),corners).astype('f'))[:,0]).astype(bool)
   stats[g]=dict(plane=int(inner.sum()),extra=int((box&~inner).sum()),obb=int(box.sum()))
   inner|=box
   roi=(cv2.distanceTransform(1-p,cv2.DIST_L2,5)<=128)&~inner
   assert roi.any()
   row=state(m,c,M[g])
   if arm=='new':
    keep=valid[row[6]]
    row=(row[0],)+tuple(z[keep]for z in row[1:])
   data[g]=(row,gt(g),gpu(roi),float(roi.sum()))
  put('trainbg/exclude.json',stats)
  print(arm,'prepared',len(data),torch.cuda.max_memory_allocated(),flush=True)
  for i in range(3):train(arm,i,m,ego,data)
  del data
run()
