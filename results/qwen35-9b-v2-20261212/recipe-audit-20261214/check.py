"""Read-only paired diagnostics for pre-existing v1 and v2 policies, no policy or score edits."""
import json,hashlib,importlib.util
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
D=Path(__file__).resolve().parent
V=D.parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
spec=importlib.util.spec_from_file_location('depth_tools',V/'compare-depth.py')
tools=importlib.util.module_from_spec(spec)
spec.loader.exec_module(tools)
schema=read(V/'depth-comparison.json')['groups']['math-primary']
ref=read(V/'depth-observed-paired-4337.json')
registry=schema['registry']
assert registry['registry_sha256']==ref['panel_sha256'] and registry['cap']==ref['cap']==512
sweep=V/'eval-9b/25.2'
plan1=tools.V1/'arms'/tools.ONLINE/'evaluation-plan.json'
plan2=tools.V2/'arms'/tools.ONLINE/'evaluation-plan.json'
assert sha(sweep/'plan.json')==ref['v1_plan_sha256'] and sha(plan2)==ref['v2_plan_sha256']
raw1=tools.read_sweep('25.2',registry,read(plan1)['arms'][tools.ONLINE]['checkpoint_sha256'])
raw2=tools.read_arm(tools.V2,tools.ONLINE,'math-primary',registry)
locked=tools.read_arm(tools.V1,tools.ONLINE,'math-primary',registry)
def labels(p,h):
    assert sha(p)==h
    rows=[json.loads(l) for l in p.open()]
    out={x['id']:x for x in rows}
    assert len(rows)==len(out)==4337 and out.keys()==raw1.keys()==raw2.keys()
    return out
def audit(v,a):return v/'arms'/a/'decode/math-primary'/a/'audit.jsonl'
on1=labels(sweep/'audit.jsonl',ref['v1_audit_sha256'])
on2=labels(audit(tools.V2,tools.ONLINE),ref['v2_audit_sha256'])
full1=labels(audit(tools.V1,tools.FULL),schema['audit_sha256']['v1_full'])
full2=labels(audit(tools.V2,tools.FULL),schema['audit_sha256']['v2_full'])
roster=sorted(on1)
assert all(on1[i]['panel']==on2[i]['panel']==full1[i]['panel']==full2[i]['panel'] for i in roster)
def correct(x,k):return int(x[k]['status']=='correct')
def trunc(x,k):return int(x[k]['status']=='truncated')
def plain(d):
    v,c=np.unique(d,return_counts=True)
    boot=np.random.default_rng(3417).multinomial(len(d),c/len(d),size=30000) @ v
    return dict(delta=int(sum(d)),pp=float(100*np.mean(d)),ci95_pp=np.percentile(100*boot/len(d),[2.5,97.5]).tolist())
def comp(x,y,ids):
    d=[correct(y,i)-correct(x,i) for i in ids]
    g,l=d.count(1),d.count(-1)
    return dict(n=len(ids),correct1=sum(correct(x,i) for i in ids),correct2=sum(correct(y,i) for i in ids),
                v1_wins=l,v2_wins=g,p=binomtest(g,g+l).pvalue if g+l else 1.,**plain(d))
def profile(raw,ids):
    n=sum(raw[i][2] for i in ids)
    return dict(layers=sum(raw[i][3] for i in ids)/n,steps=n/len(ids),layers_per_question=sum(raw[i][3] for i in ids)/len(ids))
def slice_report(ids):
    o=comp(on1,on2,ids);f=comp(full1,full2,ids)
    complete=[i for i in ids if not trunc(on1,i) and not trunc(on2,i)]
    pair=[i for i in ids if correct(full1,i) and correct(full2,i)]
    d=[correct(on2,i)-correct(on1,i)-correct(full2,i)+correct(full1,i) for i in ids]
    return dict(online=o,full=f,online_change_minus_full_change=plain(d),v1=profile(raw1,ids),v2=profile(raw2,ids),
                both_online_nontruncated=comp(on1,on2,complete),online_if_both_full_correct=comp(on1,on2,pair),
                net_associated_with_one_truncation=o['delta']-comp(on1,on2,complete)['delta'])
cuts={'all':roster}
for p in sorted(set(x['panel'] for x in on2.values())):
    cuts[p]=[i for i in roster if on2[i]['panel']==p]
for p in sorted({x['olympiad_config'] for x in on2.values() if x.get('olympiad_config')}):
    cuts[p]=[i for i in roster if on2[i].get('olympiad_config')==p]
cuts['olympiad_math_zh']=[i for i in roster if on2[i].get('olympiad_config','').startswith('OE_TO_maths_zh_')]
slices={k:slice_report(v) for k,v in cuts.items() if len(v)>0}
for k,info in ref['slices'].items():
    z=slices[k]
    assert z['online']['v1_wins']==info['v1_wins'] and z['online']['v2_wins']==info['v2_wins']
    assert abs(z['v1']['layers']-info['v1_25.2']['mean_layers'])<1.e-8
    assert abs(z['v2']['layers']-info['v2_online']['mean_layers'])<1.e-8
    assert np.isclose(z['online']['p'],info['mcnemar_two_sided_p'])
hist={}
for k,files,raw in [('v1',sorted(sweep.glob('shard-*.jsonl')),raw1),('v2',sorted(audit(tools.V2,tools.ONLINE).parent.glob('shard-*/raw.jsonl')),raw2),
                    ('v1_locked',sorted(audit(tools.V1,tools.ONLINE).parent.glob('shard-*/raw.jsonl')),locked)]:
    counts={}
    for p in files:
        for line in p.open():
            q=json.loads(line)
            counts[q['id']]=Counter(q['decode_depths'])
    assert set(counts)==set(roster)
    for name,ids in cuts.items():
        c=Counter()
        for i in ids:
            c.update(counts[i])
        assert sum(c.values())==sum(raw[i][2] for i in ids)
        assert sum(j*n for j,n in c.items())==sum(raw[i][3] for i in ids)
        h={j:c[j]/sum(c.values()) for j in [20,24,28,32]}
        slices[name].setdefault('shares',{})[k]=h
        if name=='all':hist[k]=h
log=read(D/'logs.json')['dynamic']
ema=read(V/'depth-training-ema.json')
assert log['curve_sha']==ema['source_sha256'] and np.allclose(np.mean([t['tau'] for t in log['ema']],axis=0),[a['mean'] for a in ema['last_100_recorded_router_bounds']])
out=dict(caution='Post hoc. BF16 v1 full and v2 full were on different devices. Completion and Full success are output-selected slices. Comparisons are paired by ID with unadjusted two-sided exact McNemar and 30000 paired question bootstraps, seed 3417.',
         paired_file_sha=sha(V/'depth-observed-paired-4337.json'),depth_comparison_sha=sha(V/'depth-comparison.json'),online_depth_share=hist,slices=slices)
(D/'paired.json').write_text(json.dumps(out,indent=2)+'\n')
print(hist)
for k,z in slices.items():
 print(k,z['online']['n'],z['online']['delta'],z['full']['delta'],z['both_online_nontruncated']['delta'],z['online_if_both_full_correct']['delta'],z['online_change_minus_full_change'])
