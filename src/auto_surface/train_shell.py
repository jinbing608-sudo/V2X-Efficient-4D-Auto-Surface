from base import *
guard('A_train','shell_A')
from engine import *
from scipy.special import spence
def create(init):
 xyz,pitch,col=init
 t=np.full(len(col),.001)
 a=np.linspace(0,.99,1024);alpha=np.interp(-np.log(t),2*np.pi*.93**2*spence(1.-a),a)
 def rep(v):return gpu(v).expand(len(xyz),-1).contiguous()
 return dict(xyz=gpu(xyz),s=gpu(np.c_[pitch*.93,pitch*.93,np.full(len(pitch),.0006)]),q=rep([1,0,0,0]),alpha=gpu(alpha[:,None]),dc=gpu(col.clip(0,1)))
def fit(key,i,init):
 v='SH3';bg='old' if key=='old' else 'new'
 name=stamp(key,i);t0=time.monotonic()
 c,_,M,r,o,_=geo()
 s=create(init);rd=refdirs(s,c,M,r)
 data={}
 for g,cam in c.items():
  cf=config(cam,M[g]);b=gpu(np.load(f'trainbg/{bg}_{i}/{g}.npy')).clamp(0,1)
  interior=cv2.erode(mask(proj(cam,M[g],o)),np.ones((15,15),'u1'))
  tar=gt(g)-(1.-raster(s,cf,torch.ones_like(s['dc']))[:1])*b
  data[g]=(cf,tar,gpu(interior)[None],3.*float(interior.sum()),angular(s['xyz'],cf,rd)if v!='DC'else None)
 dc=torch.nn.Parameter(s['dc'].clone());H=None
 lr=[.006,.012];params=[dict(params=[dc],lr=lr[0])]
 if v!='DC':
  H=torch.nn.Parameter(torch.zeros((len(dc),15,3),device='cuda'))
  params.append(dict(params=[H],lr=lr[1]))
 opt=torch.optim.Adam(params,eps=1e-9)
 rng=np.random.default_rng(i)
 order=np.concatenate([rng.permutation(list(c)) for _ in range(15)])
 losses=[]
 for j,g in enumerate(order):
  cf,target,w,den,V=data[g];opt.zero_grad(set_to_none=True)
  err=raster(s,cf,rgb(dc,H,V))-target
  loss=(((err.square()+.000016).sqrt()-.004)*w).sum()/den
  reg=.006*(dc-s['dc']).square().mean()
  if H is not None:reg=reg+.002*H.square().mean()
  (loss+reg).backward()
  for z,p in enumerate(opt.param_groups):p['lr']=lr[z]*.12**(j/419)
  opt.step()
  with torch.no_grad():
   dc.clamp_(0.,1.)
   if H is not None:H.clamp_(-.35,.35)
  losses.append(float(loss.detach()))
 s.update(dc=dc,H=H)
 assert len(order)==420 and all(torch.isfinite(z).all() for z in s.values()if z is not None)
 path=Path(f'models/{name}.pt');assert not path.exists()
 torch.save({k:None if z is None else z.detach().cpu()for k,z in s.items()},path)
 info=dict(name=name,count=len(dc),seed=i,steps=len(order),loss=np.mean(np.reshape(losses,(15,28)),1),sha=sha(path),seconds=time.monotonic()-t0,order=order.tolist(),bytes=path.stat().st_size,payload=sum(z.numel()*4 for z in s.values()if z is not None))
 put(path.with_suffix('.json'),info);print(name,info['seconds'],losses[-1])

for k in ['U240']:
 if k=='swap':continue
 source='U240'if k=='old' else k
 p=Path('inputs/grids')/(source+'.npz')
 assert sha(p)==read(p.with_suffix('.json'))['sha']
 with np.load(p)as f:init=tuple(f[t] for t in ('xyz','pitch','color'))
 for i in range(3):fit(k,i,init)
