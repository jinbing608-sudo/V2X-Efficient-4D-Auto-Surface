"""Factor the delivered projective camera without discarding its intrinsic correction."""
from extract import *
from scipy.linalg import rq
def main(n):
 a,vs,hist=plan(n);assert a['ds']=='SPD'
 d=Path('data')/str(n);hist=read(d/'source.json')['sha'];old=d/'frames.pkl';meta=pickle.loads(old.read_bytes())
 frames={f['i']:f for f in a['frames'] if f['role']=='fit'};assert frames.keys()==meta.keys()
 paths={}
 for i,b in meta.items():
  for k,r in b.items():
   if not r['views']:continue
   p=frames[i][k]['paths']
   paths[i,k]=[p['calib_camera_intrinsic_path'],p['calib_'+('virtuallidar'if k=='r'else 'lidar')+'_to_camera_path']]
 out=J/'data'/str(n)/'rq';events=allow([p for pair in paths.values()for p in pair],out)
 def get(p):
  raw=Path(p).read_bytes();assert hashlib.sha256(raw).hexdigest()==hist[p]
  return json.loads(raw)
 rows=[]
 for (i,k),(ki,li) in paths.items():
  K=np.array(get(ki)['cam_K'],float).reshape(3,3);L=tr(get(li))
  P=K@L[:3];T,U=rq(P[:,:3]);S=np.diag(np.sign(T.diagonal()));T=T@S;U=S@U
  newK=T/T[2,2];newL=tf(U,np.linalg.solve(T,P[:,3]))
  error=np.max(abs(newK@newL[:3]*T[2,2]-P))
  assert error<1e-7 and np.linalg.det(U)>.9999999 and np.isfinite(newK).all()
  for c,(_,z,size)in meta[i][k]['views'].items():
   meta[i][k]['views'][c]=(newK,newL,size)
   rows.append(dict(i=i,c=c,det=np.linalg.det(L[:3,:3]),K=newK,delta=error,det_out=np.linalg.det(U)))
  if i==0:print(n,k,L,newK)
 (out/'frames.pkl').write_bytes(pickle.dumps(meta,protocol=5));put(out/'read.json',dict(events=events,rows=rows,ns=time.time_ns()))
for n in [int(sys.argv[1])]:main(n)
