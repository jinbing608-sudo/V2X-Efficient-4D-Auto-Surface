"""Phase-0 decision: same-stream consensus, fall back to nominal time for flips."""
import numpy as np
UNRESOLVED=frozenset(('flip','flank_unstable','one_conflict','one_unconfirmed','actor_flip','weak'))
def finite(x):
 return x is not None and bool(np.isfinite(x))
def unstable(row):
 return row is not None and row['N']>=15 and (not finite(row['iqr']) or row['iqr']>=.12 or not finite(row['f']))
def good(row):
 return row is not None and row['N']>=15 and not unstable(row)
def is_bimodal(background):
 if not background:return False
 strong=[row['f'] for row in background.values() if good(row)]
 if len(strong)<10:return False
 counts=[sum(c-.06<=v<=c+.06 for v in strong)for c in (1/3,2/3)]
 return bool(min(counts)>=3 and min(counts)*100>=15*len(strong))
def shutter_error(i,K,poses,obj):
 from surface import at,project
 assert i%5==2 and all(k%5!=2 for k in poses)
 if i-1 not in poses or i+1 not in poses:return None
 xyz=[at(poses[k],obj)for k in (i-1,i+1)]
 if not len(obj) or any(not np.isfinite(q).all() or q[:,2].min()<=.25 for q in xyz):return None
 a,b=[project(K,q) for q in xyz]
 e=np.median(np.linalg.norm(a-b,axis=1))/6.
 return float(e) if finite(e) else None
def abstentions(bimodal,reason,e):
 uncertain=bool(bimodal and reason in UNRESOLVED)
 return (uncertain and (not finite(e) or e>2.0),uncertain)
def actions(active,bimodal,reason,e,old_alpha,alpha):
 if not active:return 'native','native'
 return tuple('abstain' if drop else 'render' if alpha!=old_alpha else 'reuse' for drop in abstentions(bimodal,reason,e))
def finish(value,reason):
 return (.5,'deadband') if abs(value-.5)<.04 else (float(np.clip(value,.15,.85)),reason)
def component(i,background,actor,adjacent=True):
 if not adjacent:return .5,'gap'
 def f(k):
  r=background.get(k);return r['f'] if good(r) else None
 a,b=f(i-2),f(i+2)
 if a is not None and b is not None:
  return finish((a+b)/2,'background_pair') if abs(a-b)<=.12 else (.5,'flip')
 if a is not None or b is not None:
  d=-1 if a is not None else 1;j=i+2*d
  if unstable(background.get(i-2*d)):return .5,'flank_unstable'
  for k in [j+2*d,j+4*d,j+6*d]:
   if f(k) is not None:
    return finish(f(j),'background_confirmed') if abs(f(j)-f(k))<=.12 else (.5,'one_conflict')
  return .5,'one_unconfirmed'
 a,b=actor.get(i-2),actor.get(i+2)
 if good(a)and good(b):
  return finish((a['f']+b['f'])/2,'actor_pair') if abs(a['f']-b['f'])<=.12 else (.5,'actor_flip')
 return .5,'weak'
def visual_progress(track,k):
 ids=(k-1,k,k+1)
 assert all(g%5!=2 for g in ids)
 if not all(g in track for g in ids):return None
 a,b,c=[track[g]for g in ids]
 d=c-a;mag=np.linalg.norm(d,axis=1);v=mag>=4.
 if not v.any():return None
 f=(((b-a)[v]*d[v]).sum(1)/mag[v]**2)
 l,m,h=np.quantile(f,[.25,.5,.75])
 return dict(N=len(f),f=float(m),iqr=float(h-l))
def compute(background,fs,T,obj,queries):
 from surface import proj,at
 if background is None:return {}
 track={};keep=set()
 for j,M in T.items():
  f=fs[j];g=f['d']['i'];assert g%5!=2;keep.add(g)
  if f['algorithm']=='visual_full' and at(M[0],obj)[:,2].min()>.25:
   track[g]=proj(f['d']['K'],M[0],obj)
 result={}
 for q in queries:
  i=q['i'];assert i%5==2
  act={k:visual_progress(track,k) for k in (i-2,i+2)}
  adjacent=i-1 in keep and i+1 in keep
  w,reason=component(i,background,act,adjacent)
  result[i]=dict(alpha=w,reason=reason,consecutive=adjacent,actor=act,left=background.get(i-2),right=background.get(i+2))
 return result
def weight(t,left,right,rec):
 if rec and rec['consecutive'] and (t-left,right-t)==(100000000,100000000):
  return rec['alpha']
 return (t-left)/(right-left)
