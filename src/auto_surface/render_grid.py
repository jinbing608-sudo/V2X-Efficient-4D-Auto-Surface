from base import *
kind,mode=sys.argv[1:]
guard(kind+'_'+mode,kind+'_'+mode)
from engine import *
from utils.graphics_utils import getWorld2View2,getProjectionMatrix2
if mode=='cache4':from reprojection import frames,update
def native_config(c):
 k=np.array(c['k'],dtype=np.float32);k[:2,2]+=.5
 w=torch.tensor(getWorld2View2(np.asarray(c['r']),np.asarray(c['t']))).T
 p=getProjectionMatrix2(.01,100.,torch.from_numpy(k),1920,1200).T
 return GaussianRasterizationSettings(image_height=1200,image_width=1920,tanfovx=1920/(2*float(k[0,0])),tanfovy=1200/(2*float(k[1,1])),bg=gpu([1,1,1]),scale_modifier=1.,viewmatrix=w.cuda(),projmatrix=(w[None].bmm(p[None]))[0].cuda(),sh_degree=3,campos=w.inverse()[3,:3].cuda(),prefiltered=False,debug=False)
def render(m,c,A=None):
 cf=native_config(c);t=min(m.time_end,max(m.time_start,c['group']/50))
 x,l,r,o,h,_,_=m.query(m.get_xyz,m._scaling,m._rotation,m._opacity,m.get_features,t,capture_time=c['capture_time'])
 a=m.temporal_opacity(o.sigmoid(),t)
 s=l.exp();rot=F.normalize(r,dim=1)
 def base_view(sel=None,black=False):
  def take(v):return v if sel is None else v[sel].contiguous()
  return GaussianRasterizer(cf._replace(bg=torch.zeros_like(cf.bg))if black else cf)(means3D=take(x),means2D=torch.zeros_like(take(x)),shs=take(h),scales=take(s),rotations=take(rot),opacities=take(a))[0]
 im=base_view()
 if A is None:return im
 par,shell,rd,M,obj,cache,keep=A
 z=x@gpu(c['r'])+gpu(c['t'])
 other=(m.owners>0)&(m.owners!=m.bus)
 before=((z-gpu(M[:3,3]))@gpu(M[:3,2]))<0
 front=other&before
 ids=torch.where(keep&(m.owners!=m.bus)&~front&(a[:,0]>0)&(z[:,2]>.2))[0]
 def mixclass():return torch.stack([m.owners==m.bus,m.owners==0,other],1).float()
 black=cf._replace(bg=torch.zeros_like(cf.bg))
 if front.any():
  fore=base_view(front,True)
  af=draw(black,x[front],s[front],rot[front],a[front],torch.ones_like(x[front]))[:1].clamp(0.,1.)
 else:fore,af=0.,torch.zeros_like(im[:1])
 vec=F.normalize(x[ids]-cf.campos,dim=1)
 colors=eval_sh(3,h[ids].transpose(1,2),vec)+.5
 row=cf,x[ids],s[ids],rot[ids],a[ids],colors,ids,(m.owners[ids]==0)[:,None].float()
 backdrop=back(row,par)
 loc=config(c,M)
 V=angular(shell['xyz'],loc,rd) if shell['H'] is not None else None
 fg=raster(shell,loc,rgb(shell['dc'],shell['H'],V))
 alpha=raster(shell,loc,torch.ones_like(shell['dc']))[:1]
 dist=gpu(cv2.distanceTransform(1-mask(proj(c,M,obj)),cv2.DIST_L2,5))
 gate=((128-dist)/64.).clamp(0.,1.)[None]
 merged=fore+(1.-af)*(fg+(1.-alpha)*backdrop)
 out=im+gate*(merged-im)
 if cache is not None:
  mi=draw(black,x,s,rot,a,mixclass())
  core=(1.-af)*alpha
  occ=af+(1.-af)*(1.-alpha)*back(row,par,True)[2:3]
  combined=mi+gate*(torch.cat((core,1.-core-occ,occ),0)-mi)
  out=update(out,dist,gate,combined,cache)
 return out
def load(p):
 p=Path(p);d=read(p.with_suffix('.json')if p.parent.name=='models'else p.parent/'log.json')
 assert sha(p)==d.get('sha',d.get('weights'))
 if p.suffix=='.npz':
  from compact import unpack
  return unpack(p,'cuda')
 return torch.load(p,map_location='cuda',weights_only=True)
def evaluate(m,arm,task=None):
 A=None;cache=None;info=[]
 c,queries,M,r,obj,_=geo()
 outname=arm
 if task is not None:
  k,i=task
  name=stamp(*task);outname=arm+'_'+name+'_'+mode
  bg='old'if k in ['old','swap']else 'new'
  keep=torch.ones_like(m.owners,dtype=torch.bool)
  if bg=='new':
   assert sha('trainbg/prune.npy')==read('trainbg/sweep.json')['indices_sha']
   keep[np.load('trainbg/prune.npy')]=False
   assert not (m.owners[~keep]!=0).any()
  if k=='swap':name=stamp('U240',i)
  shell=load(f'models/{name}.'+('npz' if k in ('F16','I8')else 'pt'));rd=refdirs(shell,c,M,r)
  par=load(f'trainbg/{bg}_{i}/adapter.pt')
 dest=Path('pred')/outname;dest.mkdir()
 for g in [min(queries)]+sorted(queries):
  q=queries[g]
  torch.cuda.synchronize()
  torch.cuda.reset_peak_memory_stats()
  start=time.perf_counter()
  if task is not None:
   if mode=='cache4':cache=frames(c,q,M,obj)
   A=(par,shell,rd,M[g],obj,cache,keep)
  torch.cuda.synchronize();prepared=time.perf_counter()
  img=render(m,q,A)
  pix=(img.permute(1,2,0).clamp(0,1)*255.+.5).byte().contiguous()
  torch.cuda.synchronize();end=time.perf_counter()
  peak=torch.cuda.max_memory_allocated()
  assert torch.isfinite(img).all()
  info.append(dict(g=g,warm=len(info)==0,keys=[] if cache is None else cache[0],
    payload=0 if cache is None else cache[1].numel(),ms=(end-start)*1000,ready_ms=(end-prepared)*1000,peak=peak))
  if len(info)>1:np.save(dest/f'{g}.npy',pix.cpu().numpy())
  del img,pix
  A=None;cache=None
 put(Path('runtime')/(outname+'.json'),info)
 print(outname,'P50',round(np.median([e['ms']for e in info[1:]]),2),'ms',peak//1048576,'MiB')
@torch.no_grad()
def run(arm):
 m=load_checkpoint(arm,list(geo()[1].values()))
 if kind=='A'and mode=='zero':evaluate(m,arm)
 for k in ['U240','F16','I8']:
  for i in range(3):evaluate(m,arm,(k,i))
run('T2')
