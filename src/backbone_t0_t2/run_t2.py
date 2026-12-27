"""T2 on training-only staged inputs. Same optimizer, rendering, densification and physical guard for probe and run."""
from adapter import *
from actors import _place,_to_reference
import torch._dynamo,gc,statistics
from smoke import finite
from collections import Counter
from itertools import combinations
torch.set_num_threads(1)

class Beam:
 def __init__(self,c,is_origin):
  self.c=c;self.org=is_origin;self.T=np.linalg.inv(c['E'])
 def __getitem__(self,ix):
  _,_,y,x=ix
  if self.org:return torch.tensor(self.T[:3,3],dtype=torch.float32)
  v=self.T[:3,:3]@np.linalg.solve(self.c['K'],[x,y,1])
  return torch.tensor(v/np.linalg.norm(v),dtype=torch.float32)

def lineage(d,m):
 assert m.src.shape==(len(m._xyz),) and m.src.min()>=0 and m.src.max()<len(d.groups)
 assert m.bg_xyz_anchor.shape==m._xyz.shape and not m.bg_xyz_anchor.requires_grad
 assert m.bg_dc_anchor.shape==m._features_dc.shape and not m.bg_dc_anchor.requires_grad
 assert not hasattr(m,'bank') or (torch.equal(m.bank.owners,m.owners) and not (m.transient & (m.owners>0)).any())
 return dict(points=len(m._xyz),sources=torch.bincount(m.src.long(),minlength=len(d.groups)).tolist())

@torch.no_grad()
def attach(m,d,cams,fresh):
 m.bank=Bank(d,cams)
 for c in cams:
  t=c['capture'];assert t in m.bank.tables and float(t) in m.bank.tables and m.bank.tables[t] is m.bank.tables[float(t)]
 source=m.src.cpu().numpy();orig=np.load(d.root/'xyz.npy');seed=np.load(d.root/'binding/seed.npy')
 if fresh:
  assert np.array_equal(m.bg_xyz_anchor.cpu().numpy(),orig)
  owner=seed.copy()
 else:
  from lineage16 import lookup
  index=lookup(orig,np.load(d.root/'origin_index.npy'),m.bg_xyz_anchor.cpu().numpy(),source)
  assert np.array_equal(orig[index].view('i4'),m.bg_xyz_anchor.cpu().numpy().view('i4'))
  put(J/'phaseA'/label/'handover.json',dict(matched=len(index),unique_parents=len(np.unique(index)),scan_exact=bool(np.array_equal(source,np.load(d.root/'origin_index.npy')[index])),ns=time.time_ns()))
  assert np.array_equal(np.load(d.root/'origin_index.npy')[index],source)
  owner=seed[index].copy();pts=m._xyz.detach().cpu().numpy()
  for j,g in d.groups.items():
   ii=np.flatnonzero(source==j)
   if not len(ii) or not owner[ii].any():continue
   after=own(pts[ii].astype('d'),g,d.refs)
   owner[ii[owner[ii]!=after]]=0
 ix=np.flatnonzero(owner)
 pairs=source[ix].astype('i8')*100+owner[ix];ids,inv=np.unique(pairs,return_inverse=True)
 transforms=[]
 for pair in ids:
  j,w=divmod(int(pair),100);tid,r=d.refs[w-1];transforms.append(_to_reference(w,r,d.groups[j]['boxes'][tid]))
 assert len(ix)>0
 sel=torch.as_tensor(ix,device='cuda');tr=m._xyz.new_tensor(np.asarray(transforms))[torch.as_tensor(inv,device='cuda')]
 m._xyz[sel],m._rotation[sel]=_place(m._xyz[sel],m._rotation[sel],tr)
 m.owners=torch.as_tensor(owner.astype('i8'),device='cuda');m.bank.bind(m.owners)
 route(d,m);g=Routed(m,d);removed=g.enforce(True)
 return g,removed

def routes(m,g,d):
 g._sync()
 off=g.bg&~g.support
 assert not g.penalty[off].any() and torch.isneginf(g.lower[off]).all() and torch.isposinf(g.upper[off]).all()
 assert torch.equal(g.sensors,m.source_sensor[m.src.long()])
 routing={}
 for j,k in enumerate(d.info['ks']):
  here=g.bg&(g.sensors==j);routing[k]=[int(here.sum()),int((here&g.support).sum()),int((here&off).sum())]
  assert routing[k][0]>0 and routing[k][1]+routing[k][2]==routing[k][0]
 return dict(routing=routing,owners=torch.bincount(m.owners,minlength=len(d.refs)+1).tolist(),zero_weight=True)

@torch.no_grad()
def growth(d,m,it,stage,pack,gt,c,bytime):
 opt=d.args
 if it>=opt.densify_until_iter:return
 rad=pack['radii'];v=pack['visibility_filter'];grad=pack['viewspace_points'].grad
 m.max_radii2D[v]=torch.maximum(m.max_radii2D[v],rad[v]);m.add_densification_stats(grad,v)
 if it<=opt.densify_from_iter or it%opt.densification_interval:return
 a=opt.densify_grad_threshold_coarse if stage=='coarse' else opt.densify_grad_threshold_fine_init-it*(opt.densify_grad_threshold_fine_init-opt.densify_grad_threshold_after)/opt.densify_until_iter
 b=opt.opacity_threshold_coarse if stage=='coarse' else opt.opacity_threshold_fine_init-it*(opt.opacity_threshold_fine_init-opt.opacity_threshold_fine_after)/opt.densify_until_iter
 size=20 if it>opt.opacity_reset_interval else None
 # As in t012, partner cameras receive the worst 20x40 tile of the sampled training view.
 other=[z for z in bytime[c['i']] if z['name']!=c['name']]
 peers=[];boxes=[]
 if len(other)>=2:
  err=(pack['render']-gt).abs()
  tiles=err.unfold(1,20,20).unfold(2,40,40)[:,:-1,:-1].mean((0,3,4))
  y,x=divmod(int(tiles.flatten().argmax()),tiles.shape[1]);y*=20;x*=40
  for z in other:
   peers.append(NS(rayo=Beam(z,True),rayd=Beam(z,False)));boxes.append([y,x,y+20,x+40])
 if len(m._xyz)<20000000:m.densify(a,b,d.info['extent'],size,5,5,None,it,stage,peers,boxes)
 if it>opt.pruning_from_iter and it%opt.pruning_interval==0 and len(m._xyz)>2000000:m.prune(a,b,d.info['extent'],size)
 if it%opt.opacity_reset_interval==0:m.reset_opacity()

def init_fine(d,cams,coarse):
 config=d.config
 if coarse is None:
  random.seed(0);np.random.seed(0);torch.manual_seed(0)
 m=Model(3,d.args,config)
 if coarse is not None:
  m.import_coarse(coarse);m.src=coarse['src'];assert m.active_sh_degree==3
 else:
  x=np.load(d.root/'xyz.npy');colors=.5+.28209479177387814*(np.random.random(x.shape)/255.)
  m.create_from_pcd(NS(points=x,colors=colors),d.info['extent'],1)
  m.src=torch.tensor(np.load(d.root/'origin_index.npy'),device='cuda')
  m.active_sh_degree=3
 m.training_setup(d.args)
 m.stage='fine';g,removed=attach(m,d,cams,coarse is None)
 return m,g,removed

def run(d,cams,folder,stage,steps,smoke,coarse=None):
 fine=stage=='fine';torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 if fine:m,g,removed=init_fine(d,cams,coarse)
 else:m=setup(d);g=None;removed=0
 assert m.stage==stage
 prefix=folder/stage;m.audit_path=str(prefix)+'.growth.jsonl'
 trace=dict(initial=lineage(d,m),removed_initial=removed)
 if fine:trace['start_route']=routes(m,g,d);m.bank.probe=smoke
 bg=torch.ones(3,device='cuda');bytime={}
 for c in cams:bytime.setdefault(c['i'],[]).append(c)
 assert d.args.lambda_dssim==0 and d.args.batch_size==1 and d.args.densify_from_iter==500
 print(stage,'init',len(m._xyz),'cabin removed',removed,flush=True)
 torch.cuda.synchronize();origin=time.perf_counter()
 rates=[];absent=0;max_hidden=0.;visible_nonzero=0;first=[];last=deque(maxlen=10);nviews=Counter();observed_checks=[]
 with open(str(prefix)+'.steps.jsonl','x',buffering=1)as out:
  tic=time.perf_counter()
  for it,(c,cpu)in enumerate(stream(sequence(cams,steps)),1):
   m.iteration=it;m.update_learning_rate(it);m.sample_time=c['time'];nviews[c['name']]+=1
   if it%1000==0:m.oneupSHdegree()
   gt=cpu.cuda().float().div_(255.)
   pack=render(makecam(c),m,pipe,bg,stage=stage)
   l1=(pack['render']-gt).abs().mean()
   loss=l1
   if fine:loss=loss+pack['dx'].abs().mean()*.001+pack['dshs'].abs().mean()*.001+m.compute_regulation()+g.loss()
   loss.backward()
   with torch.no_grad():
    assert torch.isfinite(loss)
    if it==1 or it%100==0 or it==steps or (smoke and fine):finite(m)
    hidden=None
    if fine and (smoke or it%500==0 or it==1):
     observed_checks.append(c);mask=~m.bank.visible(c['capture'])
     if mask.any():
      hidden=float(m._opacity.grad[mask].abs().max());absent+=1;max_hidden=max(max_hidden,hidden)
      assert hidden==0.
     visible_nonzero+=int(m._opacity.grad.abs().max()>0)
    growth(d,m,it,stage,pack,gt,c,bytime)
    if it<d.args.iterations:m.optimizer.step();m.optimizer.zero_grad(set_to_none=True)
    if fine and it%d.args.pruning_interval==0:m.retire_negligible(d.args.opacity_threshold_fine_after)
    if fine:g.enforce(it%100==0 or it==steps)
    if it%100==0 and it>500 and it<10000:lineage(d,m)
    if smoke or it%100==0 or it==steps:torch.cuda.synchronize()
    l=float(loss);v=float(l1)
    if it<=10:first.append(v)
    last.append(v)
    del gt,pack,l1,loss
    t=time.perf_counter()
    sec=t-tic;rates.append(sec)
    record=dict(it=it,i=c['i'],camera=c['name'],loss=l,l1=v,n=len(m._xyz),sec=sec,hidden=hidden,peak_mib=torch.cuda.max_memory_allocated()/2**20)
    out.write(json.dumps(record,allow_nan=False)+'\n')
    if it==1 or it%100==0 or it==steps:print(stage,it,'s',round(t-origin,2),record,flush=True)
    tic=time.perf_counter()
  assert it==steps
 elapsed=time.perf_counter()-origin
 for group in m.optimizer.param_groups:
  for param in group['params']:
   for chunk in param.detach().reshape(-1).split(2**23):assert torch.isfinite(chunk).all()
 trace['final']=lineage(d,m)
 if fine:
  trace['end_route']=routes(m,g,d)
  assert max_hidden==0 and visible_nonzero>0
  if not absent:assert not any((~m.bank.visible(c['capture'])).any() for c in observed_checks)
  assert not (m.transient & m.owners.ne(0)).any()
 else:
  assert any(x['kind']=='clone' and x['step']==600 for x in map(json.loads,Path(m.audit_path).read_text().splitlines()))
 output=dict(n=d.n,stage=stage,steps=steps,elapsed=elapsed,avg=elapsed/steps,median=np.median(rates),p90=np.percentile(rates,90),start10_L1=np.mean(first),end10_L1=np.mean(last),peak_GiB=torch.cuda.max_memory_allocated()/2**30,reserved_GiB=torch.cuda.max_memory_reserved()/2**30,absent=absent,max_hidden=max_hidden,views=nviews,finite=True,lineage=trace)
 put(str(prefix)+'.json',output)
 print('stats',stage,{k:v for k,v in output.items()if k!='lineage'})
 if smoke:return
 state=dict(format='local-v2x-v1',model=m.capture(),step=it,stage=stage,src=m.src,ns=time.time_ns(),seed=0,config=d.config,scene=d.n)
 if not fine:return state
 path=folder/'T2.pt';tmp=path.with_suffix('.part')
 torch.save(state,tmp);tmp.replace(path)
 put(folder/'weight.json',dict(path=str(path),sha=sha(path),bytes=path.stat().st_size,step=steps,points=len(m._xyz)))

def main(n,mode):
 smoke=mode=='gate'
 assert mode=='formal' and n==unit_cfg(n)['n']
 if not smoke:assert get('p0/pass.json')['ok'] and not Path('before_score.json').exists()
 else:assert get('p0/centroid.json')['ok']
 d=initialize(n,mode);cams=camlist(d);folder=J/'phaseA'/label;folder.mkdir(exist_ok=True);assert not (folder/'coarse.steps.jsonl').exists()
 assert d.info['points']<=1500000
 coarse=run(d,cams,folder,'coarse',600 if smoke else 5000,smoke)
 gc.collect()
 run(d,cams,folder,'fine',50 if smoke else 50000,smoke,coarse)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2])
