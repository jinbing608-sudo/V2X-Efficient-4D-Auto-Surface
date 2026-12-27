from base4 import *
from fence import fence
import ast
def audit():
 ns=[0,1,2,3]
 fence('B01_'+str(os.getpid()),[meta(n) for n in ns]+[P/f'data/{n}/source.json' for n in ns]+[P/'b4_phase3_roster_lock.json'])
 tr=ast.parse(Path('code/adapter.py').read_text());tr.body=[a for a in tr.body if getattr(a,'name','')=='_ExposureTable']
 exec(compile(tr,'adapter.py','exec'),globals())
 rows=[];logs=[]
 for n in ns:
  m=pickle.loads(meta(n).read_bytes());check(n,m)
  t=_ExposureTable();alltimes=[]
  expected=get(P/f'data/{n}/source.json')['frames']
  for i,g in m.items():
   for k,b in g.items():
    for cam in b['views']:
     a=b['t'];t[a]=a
     alltimes.append((i,k,cam,a))
  assert sorted((a,c)for a,b,c,d in alltimes)==sorted((e['i'],e['cam'])for e in expected)
  for i,k,cam,a in alltimes:
   assert a in t and float(a)in t and t[a]==t[float(a)]==a
   rows.append(dict(n=n,i=i,k=k,cam=cam,ns=a,fp64=float(a).hex(),hit=True))
  assert len(set(d for a,b,c,d in alltimes))==len(t.exact)
  logs.append(dict(n=n,total=len(alltimes),unique_ns=len(t),keys=len(t.exact),hit=len(alltimes),collisions=0))
 assert len(rows)==842
 tab('p0/exposures.csv',rows);put('p0/B01.json',dict(rows=logs,total=len(rows),ok=True,ns=time.time_ns()))
 print(logs)
if __name__=='__main__':audit()
