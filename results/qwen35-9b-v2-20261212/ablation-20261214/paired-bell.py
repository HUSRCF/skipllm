"""Compare post-hoc bell quota to the existing terminal v2 and v1 policies."""
import sys
from pathlib import Path
from collections import Counter
import hashlib,json
import numpy as np
from scipy.stats import binomtest
D=Path(__file__).resolve().parent
P=D/'bell-quota'
V=D.parent
old=V/'evaluation-v2/arms/four-gear-online/decode/math-primary/four-gear-online'
earlier=V/'eval-9b/25.2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def check(ok,msg):
    if not ok:raise ValueError(msg)
def labels(folder):
    rows=[json.loads(l) for l in (folder/'audit.jsonl').open()]
    idx={z['id']:z for z in rows}
    check(len(rows)==len(idx)==4337,'coverage')
    return idx
def details(folder):
    if folder==old:
        files=sorted(folder.glob('shard-*/raw.jsonl'))
    else:
        files=[folder/f'shard-{j:02}.jsonl' for j in range(24)]
    check(len(files)==24,'shard count')
    idx={}
    for f in files:
        if folder!=old:
            m=read(f.with_suffix('.done.json'))
            check(m['spec_sha256']==sha(folder/'plan.json') and m['sha256']==sha(f),'receipt')
        for line in f.open():
            x=json.loads(line);depths=x['decode_depths']
            check(len(depths)+1==x['completion_tokens']<=512 and x['id'] not in idx and set(depths)<={20,24,28,32},'steps')
            idx[x['id']]=(Counter(depths),x['finish_reason']=='length')
    return idx
def estimate(rows,decoded,ids):
    depth=Counter()
    for i in ids:depth.update(decoded[i][0])
    ticks=sum(depth.values());layers=sum(k*v for k,v in depth.items());n=len(ids)
    ok=sum(rows[i]['status']=='correct' for i in ids)
    return dict(correct=ok,n=n,accuracy=ok/n,truncated=sum(decoded[i][1] for i in ids),
                mean_layers=layers/ticks,layers_per_question=layers/n,tokens_per_question=ticks/n+1,
                depth_mix={k:depth[k]/ticks for k in (20,24,28,32)})
def delta(base,proposed,ids):
    v=[int(proposed[i]['status']=='correct')-int(base[i]['status']=='correct') for i in ids]
    g=v.count(1);l=v.count(-1)
    rng=np.random.default_rng(3417)
    boot=rng.multinomial(len(v),np.array([g,l,len(v)-g-l])/len(v),size=50000)
    return dict(wins=g,losses=l,delta=g-l,pp=100*(g-l)/len(v),ci95_pp=np.percentile((boot[:,0]-boot[:,1])*100/len(v),[2.5,97.5]).tolist(),
                mcnemar_exact=binomtest(g,g+l).pvalue if g+l else 1.)
if __name__=='__main__':
    spec=read(P/'plan.json');reg=read(V/'depth-observed-paired-4337.json')
    check(sha(P/'plan.json')==read(P/'summary.json')['spec_sha256'],'summary')
    check(spec['panel_sha256']==reg['panel_sha256'] and spec['cap']==reg['cap'],'panel')
    check(spec['baseline_plan']==sha(old.parents[2]/'evaluation-plan.json')==reg['v2_plan_sha256'],'locked weights')
    check(sha(old/'audit.jsonl')==reg['v2_audit_sha256'] and sha(earlier/'audit.jsonl')==reg['v1_audit_sha256'],'baselines')
    datasets={'v2_new':P,'v2_locked':old,'v1_25.2':earlier,'v2_middle':D/'middle-quota'}
    check(sha(D/'middle-quota/audit.jsonl')==read(D/'middle-quota/paired.json')['audit_sha']['v2_new'],'middle')
    scored={k:labels(f) for k,f in datasets.items()}
    output={k:details(f) for k,f in datasets.items()}
    labels2=scored['v2_locked'];ids=sorted(labels2)
    for k,z in scored.items():
        check(z.keys()==labels2.keys()==output[k].keys() and all(z[i]['panel']==labels2[i]['panel'] for i in ids),'panel mismatch')
    cohorts={'all':ids}
    for k in ['panel','olympiad_config']:
        for v in sorted({r[k] for r in labels2.values() if r.get(k)}):
            cohorts[v]=[i for i in ids if labels2[i].get(k)==v]
    cohorts['olympiad_math_zh']=[i for i in ids if labels2[i].get('olympiad_config','').startswith('OE_TO_maths_zh_')]
    report={}
    for name,group in cohorts.items():
        r={k:estimate(scored[k],output[k],group) for k in datasets}
        for k in ('v2_locked','v1_25.2','v2_middle'):
            r['new_minus_'+k]=delta(scored[k],scored['v2_new'],group)
        report[name]=r
    check(report['all']['v2_new']['correct']==read(P/'summary.json')['slices']['all']['correct'],'score mismatch')
    doc=dict(analysis='Post hoc, observed budgets. Primary contrast: same v2 weights vs the locked v2. Paired bootstrap B=50000; two-sided exact McNemar; exploratory slices unadjusted.',slices=report,
             audit_sha={k:sha(f/'audit.jsonl') for k,f in datasets.items()},plan_sha=sha(P/'plan.json'),analysis_sha=sha(Path(__file__)))
    t=P/'paired.tmp';t.write_text(json.dumps(doc,indent=2)+'\n');t.replace(P/'paired.json')
    t=P/'complete.tmp';t.write_text(json.dumps(dict(questions=len(ids),paired_sha=sha(P/'paired.json'),primary=report['all']),indent=2)+'\n');t.replace(P/'complete.json')
    print(json.dumps(report['all']),flush=True)
