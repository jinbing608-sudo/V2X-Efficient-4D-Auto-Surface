from frozen import *
assert not (J/'before_score.json').exists()
def get(name):return (SG/'code'/name).read_text()
def put(name,s):(J/'code'/name).write_text(s)
s=get('common.py').split('def archive(n):')[0]
s=s[:s.index('W,P,R,')]+"W=Path(os.environ['J']);F=Path(os.environ['F'])\nUNITS=['50_0','30_1','0023','0084']\n"+s[s.index('cv2.setNumThreads'):]
s=s.replace("any(p.startswith(str(r)+'/') for r in (P,R,Z,L,U,V))","p.startswith(str(F)+'/')").replace(",'phase3'",'')
s+="""
def archive(n):
 assert n in UNITS
 return F/'phaseA'/n/'v4',F/'cache'/n,F/'data'/str(UNITS.index(n))
"""
put('common.py',s)
s=get('prepare.py').replace('assert len(sn)==(3 if n==4 else 8)',"""qset=[a for a in j('audit/frozen.json')['rows'] if a['scene']==n]
 assert set(sn)=={r['vehicle'] for r in qset} and info['n']==UNITS.index(n)""").replace("n==4","n in ('0023','0084')").replace("binding/lineage.json","binding/v16.json").replace('(72 if n in (\'0023\',\'0084\') else 352)','len(qset)').replace('prep(int(sys.argv[1]))','prep(sys.argv[1])')
s=s.replace(' assert len({x[\'frame\']',""" assert sorted((x['vehicle'],x['i'],x['cam'])for x in test)==sorted((x['vehicle'],x['i'],x['cam'])for x in qset)
 assert np.bincount(owners).tolist()==j(ca/'binding/v16.json')['owners'] and sha(ca/'xyz.npy')==j(ca/'binding/v16.json')['xyz']
 assert len({x['frame']""")
put('prepare.py',s)
s=get('run_sg.py').replace('n=int(sys.argv[1])','n=sys.argv[1]').replace('n in (4,0)','n in UNITS').replace("('smoke','train','predict')","('train','predict')").replace('err<.01','err<.001').replace('all_hash={};cache={}', 'all_hash={};cache={};durations={}').replace('  result=renderer.render(cam,model)','  torch.cuda.synchronize();t0=time.perf_counter()\n  result=renderer.render(cam,model)\n  torch.cuda.synchronize();durations[key]=1000*(time.perf_counter()-t0)').replace("images=all_hash,weight=", "images=all_hash,render_ms=durations,weight=")
put('run_sg.py',s)
