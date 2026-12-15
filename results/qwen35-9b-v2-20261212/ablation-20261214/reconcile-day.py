"""Materialize paired results after grading, without reading unfinished decodes."""
from pathlib import Path
import hashlib,json,time,sys,fcntl
import numpy as np
from scipy.stats import binomtest
D=Path(__file__).resolve().parent
V=D.parent;R=V.parent
C=V/'evaluation-v2-controls/arms/native32'
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(b,msg):
    if not b:raise ValueError(msg)
def save(name,data):
    path=D/name
    tmp=path.with_suffix('.tmp')
    tmp.write_text(data);tmp.replace(path)
def table(p,n):
    rows=[json.loads(s) for s in p.open()]
    out={r['id']:r for r in rows}
    check(len(rows)==len(out)==n,str(p))
    return out
def contrast(candidate,ref,ids):
    changes=[int(candidate[i]['status']=='correct')-int(ref[i]['status']=='correct') for i in ids]
    g,l,n=changes.count(1),changes.count(-1),len(ids)
    draw=np.random.default_rng(3417).multinomial(n,np.array([g,l,n-g-l])/n,50000)
    return dict(wins=g,losses=l,delta=g-l,pp=100*(g-l)/n,
                interval95_pp=np.percentile((draw[:,0]-draw[:,1])*100/n,[2.5,97.5]).tolist(),
                p=binomtest(g,g+l).pvalue if g+l else 1.)
def panel(g):
    n={'math-primary':4337,'evalplus':542}[g]
    sources={
        'native_v1':R/'qwen35-9b-stage2-eval-20261209/arms/native32/decode'/g/'native32/audit.jsonl',
        'native_v2':C/'decode'/g/'native32/audit.jsonl',
        'four_full_v1':R/'qwen35-9b-multiskip-20261210/evaluation/arms/four-gear-full/decode'/g/'four-gear-full/audit.jsonl',
        'four_full_v2':V/'evaluation-v2/arms/four-gear-full/decode'/g/'four-gear-full/audit.jsonl'}
    summary=read(C/'decode'/g/'summary.json')
    check(summary['audit_sha256']==sha(sources['native_v2']) and summary['plan_sha256']==sha(C/'evaluation-plan.json'),'control digest')
    data={k:table(p,n) for k,p in sources.items()}
    current=data['native_v2']
    check(all(r.keys()==current.keys() and all(r[i]['panel']==current[i]['panel'] for i in current) for r in data.values()),'roster')
    subsets={'all':sorted(current)}
    for tag in ('panel','olympiad_config'):
        for name in sorted({r[tag] for r in current.values() if r.get(tag)}):
            subsets[name]=sorted(i for i,r in current.items() if r.get(tag)==name)
    result={}
    for name,ids in subsets.items():
        result[name]=dict(n=len(ids),correct={k:sum(t[i]['status']=='correct' for i in ids) for k,t in data.items()},
          truncated={k:sum(t[i]['truncated'] for i in ids) for k,t in data.items()},
          native_change=contrast(current,data['native_v1'],ids),
          full_change=contrast(data['four_full_v2'],data['four_full_v1'],ids),
          v2_full_minus_native=contrast(data['four_full_v2'],current,ids))
    check(result['all']['correct']['native_v2']==summary['panels']['all']['correct'],'native totals')
    return {'sha256':{k:sha(p) for k,p in sources.items()},'groups':result}
def bell():
    b=D/'bell-quota'
    c=read(b/'complete.json');r=read(b/'paired.json')
    check(sha(b/'paired.json')==c['paired_sha'] and r['plan_sha']==sha(b/'plan.json') and c['questions']==4337,'bell digest')
    s=r['slices'];en='OE_TO_maths_en_COMP'
    check(s['all']['v2_middle']['correct']==1443 and s[en]['v2_middle']['correct']==194 and s[en]['v2_locked']['correct']==209,'reference')
    old=table(V/'evaluation-v2/arms/four-gear-online/decode/math-primary/four-gear-online/audit.jsonl',4337)
    mid=table(D/'middle-quota/audit.jsonl',4337)
    new=table(b/'audit.jsonl',4337)
    check(old.keys()==mid.keys()==new.keys(),'bell IDs')
    ids=[i for i in old if old[i].get('olympiad_config')==en]
    check(len(ids)==674,'English OE')
    dropped=[i for i in ids if old[i]['status']=='correct' and mid[i]['status']!='correct']
    check(len(dropped)==51,'English loss roster')
    return {'paired_sha256':c['paired_sha'],'observed_layers_minus_v1_high':s['all']['v2_new']['mean_layers']-s['all']['v1_25.2']['mean_layers'],
            'en_comp':{'p0_lost_items':len(dropped),'of_those_recovered':sum(new[i]['status']=='correct' for i in dropped),
            'net_vs_p0':s[en]['new_minus_v2_middle']['delta'],'net_vs_locked':s[en]['new_minus_v2_locked']['delta']},'groups':s}
def generate():
    doc={};text=['# 9B 白天配對核對','', '只讀取判分完成的面板。p 值均為配對雙側精確 McNemar，分項比較未校正。','']
    for g in ('math-primary','evalplus'):
        if not (C/'decode'/g/'summary.json').exists():
            text.extend([g+' 等待判分。','']);continue
        doc[g]=panel(g)
        text.extend(['## '+g,'','| 分項 | N | Native v1 → v2 | 淨變化 | 四檔全深 v1 → v2 | 淨變化 | v2 全深減 Native |','|---|---:|---:|---:|---:|---:|---:|'])
        for name,r in doc[g]['groups'].items():
            t=r['correct'];q=r['v2_full_minus_native']
            text.append(f"| {name} | {r['n']} | {t['native_v1']} → {t['native_v2']} | {r['native_change']['delta']:+} | {t['four_full_v1']} → {t['four_full_v2']} | {r['full_change']['delta']:+} | {q['pp']:+.2f} pp，p={q['p']:.3g} |")
        text.extend(['','同題對照仍可能受硬體與配方差異影響。',''])
    if (D/'bell-quota/complete.json').is_file():
        doc['bell']=bell()
        t=doc['bell'];e=t['en_comp']
        text.extend(['## 新配額','',f"相對 v1 高算力點實測均深差 {t['observed_layers_minus_v1_high']:+.3f} 層。英文數學奧賽原先由對變錯的 51 題中，這次答對 {e['of_those_recovered']} 題。全 674 題相對 P0 淨變化 {e['net_vs_p0']:+} 題，相對原鎖點 {e['net_vs_locked']:+} 題。",'','| 分項 | 正確數 | 均深 | 32L 占比 | 相對 P0 | 相對原鎖點 | 相對 v1 高算力 |','|---|---:|---:|---:|---:|---:|---:|'])
        for name,r in t['groups'].items():
            a=r['v2_new'];diffs=[r['new_minus_'+k] for k in ('v2_middle','v2_locked','v1_25.2')]
            text.append(f"| {name} | {a['correct']}/{a['n']} | {a['mean_layers']:.3f} | {a['depth_mix']['32']:.2%} | "+' | '.join(f"{c['delta']:+}，p={c['mcnemar_exact']:.3g}" for c in diffs)+' |')
    else:text.append('新配額等待判分。')
    save('day-paired.json',json.dumps(doc,ensure_ascii=False,indent=2)+'\n')
    save('DAY-RESULTS.md','\n'.join(text)+'\n')
    return len(doc)
if __name__=='__main__':
    with (D/'reconcile.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        wait='--watch' in sys.argv
        last=None
        for j in range(720 if wait else 1):
            state=tuple(p.is_file() for p in [C/'decode/math-primary/summary.json',C/'decode/evalplus/summary.json',D/'bell-quota/complete.json'])
            if last!=state:
                count=generate();last=state
                print(time.ctime(),count,flush=True)
                if count==3 or not wait:break
            time.sleep(60)
