from prepanel import *
import numpy as np,math,statistics
fields='B_psnr B_mae B_F1 A_psnr ring_mae global_psnr ssim lpips'.split()
groups=['Dev-2','Val-6','Phase 3']
def by(rows,key):
 d=collections.defaultdict(list)
 for r in rows:d[r[key]].append(r)
 return d
def mean(v):
 a=[x for x in v if x is not None]
 return float(np.mean(a))if a else None
def samples(rows,scope):
 return [r for r in rows if scope=='all' or r[scope]]
def load_results():
 s=read('audit/scored.json');assert sha('tables/per_query.csv')==s['paired_sha']and s['max_abs']<=1e-12
 data=csvload('tables/per_query.csv')
 for x in data:
  for k in fields+['delta_'+f for f in fields]:x[k]=float(x[k]) if x[k] else None
  for k in ('i','B_px','A_px','gt_near','changed_px'):x[k]=int(x[k])
  for k in ('on','fixed','flip'):x[k]=x[k]=='True'
  x['view']=x['scene']+'/'+x['key']
 return data
def stats(rows,weight,scope,level='split',name='all'):
 assert rows
 x=rows[0]
 g=by(rows,'vehicle');car=weight=='vehicle'
 out=dict(split=x['suite'],cohort={'all':'registered','fixed':'fixed_v2','on':'actual_strict','flip':'flip'}[scope],group=level,group_id=name,weight=weight,arm=x['arm'],cars=len(g),queries=len(rows),changed_queries=sum(t['changed_px']>0 for t in rows),near_pixels=sum(t['gt_near']for t in rows))
 for k in fields:
  out['n_'+k]=sum(t[k]is not None for t in rows)
  out['cars_'+k]=sum(any(t[k]is not None for t in v)for v in g.values())
  for j in [k,'delta_'+k]:
   out[j]=mean(mean(t[j]for t in z)for z in g.values())if car else mean(t[j]for t in rows)
 d=[a for a in rows if a['delta_B_psnr']is not None and a['delta_B_F1']is not None]
 p=[int(a['delta_B_psnr']<0 and a['delta_B_F1']>0)for a in d]
 out.update(proxy_hits=sum(p),proxy_eligible=len(p),proxy_rate_frame=mean(p))
 return out
def significance(data):
 for split,group in by(data,'suite').items():
  for scope in ['all','fixed','on']:
   g=by(samples(group,scope),'arm')
   for arm in ['SG','T2','v2','v3-final','2D-SH3-int8']:
    if arm not in g:continue
    lookup={(r['vehicle'],r['i']):r for r in g[arm]}
    for k in fields:
     d=collections.defaultdict(list)
     for q in g['v4-strict']:
      b=lookup[q['vehicle'],q['i']]
      if b[k]!=None and q[k]!=None:d[q['vehicle']].append(q[k]-b[k])
     if not d:continue
     diff={v:mean(z)for v,z in d.items()};z=list(diff.values())
     sign=-1 if k in ['B_mae','lpips','ring_mae']else 1
     w=sum(t*sign>0 for t in z);l=sum(t*sign<0 for t in z)
     n=w+l;pv=min(1.,2.*sum(math.comb(n,i)for i in range(min(w,l)+1))/(2**n)) if n else 1.
     loo={v:mean(t for a,t in diff.items()if a!=v)for v in d} if len(d)>1 else {}
     yield dict(split=split,scope=scope,contrast='v4-strict minus '+arm,metric=k,better='higher' if sign==1 else 'lower',cars=len(d),frame_pairs=sum(map(len,d.values())),win=w,tie=len(z)-n,loss=l,vehicle_mean=mean(z),vehicle_median=float(np.median(z)),frame_mean=mean(t for a in d.values()for t in a),drop_one_min=min(loo.values(),default=None),drop_one_max=max(loo.values(),default=None),two_sided_sign_p=pv,car_deltas=json.dumps(diff,sort_keys=True),drop_one=json.dumps(loo,sort_keys=True))
def efficiency(data):
 for n,s in [('4','0037'),('0','8_0')]+[(i,i)for i in units]:
  prior=n in ['4','0'];w=SG if prior else J;cache=P(os.environ['B']+'_pilot_20261221/retry02') if prior else F
  root=cache/'phaseA'/n;t=read(root/'weight.json')
  co,fi=[read(root/(k+'.json'))for k in ('coarse','fine')]
  r=w/'results'/('sg'+n+'_full');sg=read(r/'completed.json');pr=read(r/'prediction.json')
  scene=read(w/'input'/n/'scene.json');meta=read(cache/'cache'/n/'input.json')
  assert len(scene['train'])==len(meta['rgb']) and scene['points']==meta['points']
  assert sorted((x['i'],x['cam']) for x in scene['train'])==sorted(map(tuple,meta['rgb']))
  assert t['sha']==sha(root/'T2.pt') and pr['weight']==sg['sha']
  assert co['steps']==5000 and fi['steps']==sg['steps']==50000
  lines=[json.loads(x) for x in (r/'progress.jsonl').read_text().splitlines()]
  assert lines[-1]['iter']==50000
  rr=[x for x in data if x['scene']==s]
  models=[z for z in by([a for a in rr if a['arm']=='v4-strict'and a['on']],'vehicle')]
  costs=[];sizes=[];adapters=[];peaks=[]
  for v in models:
   d=(P(os.environ['Z'])/'phaseA'/n if prior else root/'v3')/'cases'/v
   a=read(d/'models/U240_0.json');b=read(d/'trainbg/new_0/log.json');i8=read(d/'models/I8_0.json')
   assert a['steps']==420 and b['steps']==560 and sha(d/'models/I8_0.npz')==i8['sha']
   costs.append(a['seconds']+b['seconds']);sizes.append((d/'models/I8_0.npz').stat().st_size)
   adapters.append((d/'trainbg/new_0/adapter.pt').stat().st_size+(d/'trainbg/prune.npy').stat().st_size)
   peaks.append(b['peak']/2**30)
  for arm in ['T2','v4-strict','SG']:
   m=[a for a in rr if a['arm']==arm];g=by(m,'view')
   if arm!='v4-strict':assert all(len({a['sha'] for a in p})==1 for p in g.values())
   isSG=arm=='SG';extra=arm=='v4-strict'
   baseh=(sg['seconds'] if isSG else co['elapsed']+fi['elapsed'])/3600.
   addons=sum(costs)/3600 if extra else 0.
   mem=sg['peak_mib']/1024 if isSG else max(co['peak_GiB'],fi['peak_GiB'])
   checkpoint=(r/'trained_model'/sg['file']).stat().st_size if isSG else t['bytes']
   assert len(g)==len(pr['images'])
   yield dict(split=m[0]['suite'],scene=s,method=arm,registered_cars=len(by(m,'vehicle')),train_views=len(scene['train']),input_lidar_count=meta['points'],initial_gaussians=sum(lines[0]['points'].values())if isSG else meta['points'],final_gaussians=sum(lines[-1]['points'].values())if isSG else t['points'],base_steps=50000 if isSG else 55000,base_h=baseh,local_train_h=addons,total_train_h=baseh+addons,peak_GiB=max([mem]+(peaks if extra else [])),base_checkpoint_bytes=checkpoint,local_models=len(models)if extra else 0,mean_shell_bytes=mean(sizes)if extra else None,mean_bg_plus_prune_bytes=mean(adapters)if extra else None,render_ms=mean(pr.get('render_ms',{}).values())if isSG else None,unique_views=len(g),global_psnr_unique_view=mean(mean(q['global_psnr']for q in p)for p in g.values()),b_psnr_vehicle=stats(m,'vehicle','all')['B_psnr'],projection_error_px=read(r/'adapter.json')['px'] if isSG else None)
def main():
 signed();data=load_results();t1=[];t2=[];t3=[];flips=[]
 for split,g in by(data,'suite').items():
  for scope in ['all','fixed','on']:
   p=samples(g,scope)
   for k,rr in by(p,'arm').items():
    for weight in ['vehicle','frame']:
     row=stats(rr,weight,scope)
     if k in arms4:t1.append(row)
     if split=='Phase 3':
      (t2 if scope=='all'else t3).append(row)
      if scope=='all':
       for lev in ['ds','scene','vehicle']:
        if lev=='vehicle' and weight=='frame':continue
        for tag,x in by(rr,lev).items():t2.append(stats(x,weight,scope,lev,tag))
 if not P('tables/paired_arms.json').exists():save('tables/paired_arms.json',dict(methods=arms6,sign='v4 minus comparator',primary='B_psnr',proxy='B_psnr < T2 & B_F1 > T2'))
 for r in data:
  if r['flip']:
   t3.append(stats([r],'frame','flip','query',r['vehicle']+'_'+str(r['i'])))
   if r['arm']=='v4-strict':
    one={a['arm']:a for a in data if a['vehicle']==r['vehicle']and a['i']==r['i']}
    assert one['v4-strict']['sha']==one['T2']['sha']
    flips.append(dict(vehicle=r['vehicle'],i=r['i'],scene=r['scene'],equal_T2=True,**{k:a['B_psnr']for k,a in one.items()},gain_vs_v3=r['B_psnr']-one['v3-final']['B_psnr'] if r['B_psnr']!=None else None))
 assert len(flips)==4
 csvwrite('tables/flip.csv',flips)
 csvwrite('tables/table1_three_splits_full.csv',t1);csvwrite('tables/table2_phase3_six_arms_full.csv',t2);csvwrite('tables/table3_phase3_written_subset.csv',t3)
 csvwrite('tables/table4_efficiency_6scenes.csv',efficiency(data))
 csvwrite('tables/table5_paired_significance.csv',significance(data))
 csvwrite('tables/byte_parity.csv',[x for rec in read('atlas/work/fits.json')for x in read(atlasdir(dict(scene=rec['unit'],vehicle=rec['vehicle']))/'report.json')['sizes']])
 print('tables OK',len(t1),len(t2),len(t3))
if __name__=='__main__':main()
