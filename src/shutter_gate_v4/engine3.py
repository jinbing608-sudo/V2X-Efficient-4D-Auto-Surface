import numpy.ma,zipfile,encodings.cp437
"""No query labels or RGB accessible. Downstream fitting and paired inference only."""
from locked_ops import *
import gc,shutil
from collections import OrderedDict

def model(n,mode):
 assert n==unit_cfg(n)['n'] and mode in ['train','zero','cache4'] and not (J/'before_score.json').exists()
 root=J/'phaseA'/label
 assert get('p0/pass.json')['ok'] and all(get(root/f/'built.json')['ok']for f in ('v2','v3','v4'))
 d=adapter.initialize(n,'post_'+mode)
 record=get(root/'weight.json');p=root/'T2.pt';assert record['sha']==sha(p)and record['step']==50000
 names=[v['vehicle']for v in d.vs];exposures=adapter.camlist(d)
 for name in names:
  rig=get(path_for(name)/'inputs/rig.json')
  exposures.extend(dict(capture=q['capture_time'])for q in rig['query'])
 cp=torch.load(p,map_location='cpu',weights_only=False)
 assert cp['step']==50000 and cp['stage']=='fine' and cp['scene']==n and cp['seed']==0
 s=cp['model'];assert s['config']==d.config and s['base'][0]==3 and d.args.white_background
 m=adapter.Model(3,d.args,s['config']);m.stage='fine';m.time_start,m.time_end=s['time_domain'];m.active_sh_degree=3
 # Read-only inference subset. No optimizer or optimizer state on the GPU.
 for key,index in zip(('_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity'),[1,4,5,6,7,8]):
  setattr(m,key,torch.nn.Parameter(s['base'][index].detach().cuda(),requires_grad=False))
 m.extra={k:z.detach().cuda()for k,z in s['extra'].items()}
 for k in ('owners','transient','bg_xyz_anchor','bg_dc_anchor'):setattr(m,k,s[k].cuda())
 m._deformation_table=s['base'][3].cuda();m.src=cp['src'].cuda();m.bank=adapter.Bank(d,exposures);m.bank.bind(m.owners)
 adapter.route(d,m)
 assert len(m.owners)==record['points'] and len(m.src)==len(m.owners)
 del cp,s
 return m,names

def init(m,name,mode):
 r=select(name,mode);m.bus=next(j for j,(k,_) in enumerate(m.bank.refs,1) if k==name)
 print(mode,name,'owner',m.bus,'points',int((m.owners==m.bus).sum()),'views',len(r['train']),flush=True)
 return r

class Rows:
 # Training observations can exceed the GPU memory cap for a 71-view fit. Store
 # in host memory, copy without quantization for each gradient step.
 def __init__(self,ego,M,m,valid):
  self.rows=OrderedDict()
  for g,c in ego.items():
   roi=unpack(f'inputs/w{g}.npz')['background'];assert roi.any()
   row=state(m,c,M[g]);keep=valid[row[6]]
   self.rows[g]=(row[0],tuple(f[keep].cpu()for f in row[1:]),photo(g),roi,float(roi.sum()))
 def __getitem__(self,g):
  cf,row,img,roi,n=self.rows[g]
  return (cf,)+tuple(f.cuda() for f in row),gpu(img).permute(2,0,1).contiguous()/255,gpu(roi),n
 def items(self):
  for k in self.rows:yield k,self[k]

def optimize(m,name):
 a=time.monotonic()
 r=init(m,name,'train')
 if not r['good']:return
 torch.cuda.reset_peak_memory_stats()
 c,_,M,ref,obj,_=geo()
 pruned=export(m);valid=torch.ones_like(m.owners,dtype=torch.bool);valid[pruned]=False
 assert not (m.owners[~valid]!=0).any()
 print('pruned',len(pruned),flush=True)
 data=Rows(c,M,m,valid)
 train('new',0,m,c,data)
 del data;gc.collect();torch.cuda.empty_cache()
 with np.load('inputs/U240.npz')as z:
  xyz=z['xyz'];pitch=np.full(len(xyz),float(z['pitch']));col=z['color']
 fit('U240',0,(xyz,pitch,col))
 encode(0);gc.collect();torch.cuda.empty_cache()
 f=get('models/U240_0.json');a0=get('trainbg/new_0/log.json')
 assert len(f['order'])==420 and len(a0['order'])==560 and f['count']<=240000
 assert set(f['order'])==set(c)==set(a0['order']) and get('models/I8_0.json')['geometry_exact']
 put('models/done.json',dict(fit_frames=sorted(c),peak=torch.cuda.max_memory_allocated(),sec=time.monotonic()-a,removed=len(pruned)))
 print(name,'fit done',flush=True)

def png(name,i):
 p=Path('pred')/name/f'{i}.png';p.parent.mkdir(exist_ok=True);return p
def save(p,a):
 assert not p.exists() and a.shape==(*shape,3)and a.dtype==np.uint8
 ok,z=cv2.imencode('.png',a[:,:,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2]);assert ok
 p.write_bytes(z.tobytes())
def pix(im):
 assert torch.isfinite(im).all()
 return (im.permute(1,2,0).clamp(0,1)*255+.5).byte().contiguous().cpu().numpy()
def params(m):
 c,q,M,r,obj,_=geo()
 keep=torch.ones_like(m.owners,dtype=torch.bool)
 assert sha('trainbg/prune.npy')==read('trainbg/sweep.json')['indices_sha']
 keep[np.load('trainbg/prune.npy')]=False
 assert not (m.owners[~keep]!=0).any()
 par=load('trainbg/new_0/adapter.pt')
 u=load('models/I8_0.npz')
 rd=refdirs(u,c,M,r);u['method']='I8'
 return par,keep,rd,u
