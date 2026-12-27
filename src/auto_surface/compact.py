from base import *
def geom(z):
 p=float(z['pitch']);lo=z['poly'][:,:2].min(0)
 y,x=np.nonzero(np.unpackbits(z['bitmap'])[:np.prod(z['shape'])].reshape(z['shape']))
 xyz=np.c_[lo+(np.c_[x,y]+.5)*p,np.zeros(len(x))].astype('f')
 return dict(xyz=xyz,**{k:np.tile(z[k],(len(x),1))for k in ('s','alpha','q')})
def unpack(path,device):
 import torch
 with np.load(path,allow_pickle=False)as z:
  d=geom(z);q='scale' in z
  d.update(dc=z['dc'].astype('f')/(255. if q else 1.),H=z['H'].astype('f')*(z['scale'].astype('f')if q else 1.))
 return {k:torch.as_tensor(t,device=device)for k,t in d.items()}
def encode(i):
 path=Path(f'models/U240_{i}.pt');assert sha(path)==read(path.with_suffix('.json'))['sha']
 s={k:v.numpy()for k,v in torch.load(path,map_location='cpu',weights_only=True).items()}
 pitch=read('inputs/grids/U240.json')['pitch_min'];o=geo()[4];lo=o[:,:2].min(0)
 x,y=np.rint((s['xyz'][:,:2]-lo)/pitch-.5).astype(int).T
 bitmap=np.zeros((y.max()+1,x.max()+1),'u1');bitmap[y,x]=1
 z=dict(bitmap=np.packbits(bitmap),shape=bitmap.shape,poly=o,pitch=pitch,**{k:s[k][0]for k in ('alpha','s','q')})
 for k in ['F16','I8']:
  t=time.perf_counter();file=Path(f'models/{k}_{i}.npz')
  if k=='F16':data=dict(dc=s['dc'].astype('f2'),H=s['H'].astype('f2'))
  else:
   scale=np.maximum(abs(s['H']).max(0)/127,2**-14).astype('f2')
   data=dict(dc=np.rint(s['dc'].clip(0,1)*255).astype('u1'),scale=scale,H=np.rint(s['H']/scale).clip(-127,127).astype('i1'))
  np.savez(file,**z,**data);elapsed=time.perf_counter()-t;t=time.perf_counter()
  u=unpack(file,'cpu');loadtime=time.perf_counter()-t
  assert all(u[a].numpy().tobytes()==s[a].tobytes()for a in ['xyz','alpha','s','q'])
  put(file.with_suffix('.json'),dict(sha=sha(file),source=sha(path),geometry_exact=True,bytes=file.stat().st_size,bitmap_bytes=z['bitmap'].nbytes,encode_s=elapsed,decode_cpu_s=loadtime,ratio=path.stat().st_size/file.stat().st_size,max_abs={a:float(np.abs(u[a].numpy()-s[a]).max())for a in ('dc','H')}))
  print(file,file.stat().st_size,loadtime)
if __name__=='__main__':
 guard('encode','compact')
 import torch
 for i in range(3):encode(i)
