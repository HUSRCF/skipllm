"""Offline only. Wait for paired Online reports, then check actual budgets and outcomes."""
from pathlib import Path
from collections import Counter
from hashlib import sha256
from math import comb, isclose
import json,sys,time

O=Path(__file__).resolve().parent
A=O.parent
ARM='four-gear-online'
BRANCHES=['short','tail1']
def read(p):
    return json.loads(p.read_bytes())
def rows(p):
    with p.open() as f:
        for line in f:
            yield json.loads(line)
def digest(p):
    return sha256(p.read_bytes()).hexdigest()
def write(p,text):
    if p.exists():
        assert p.read_text()==text, p
        return
    t=p.with_suffix('.tmp')
    t.write_text(text)
    t.replace(p)
def view(ids,data):
    counts=Counter()
    for i in ids:
        counts.update(data[i]['hist'])
    steps=counts.total()
    return dict(correct=sum(data[i]['status']=='correct' for i in ids),
                truncated=sum(data[i]['truncated'] for i in ids),depth_counts=dict(sorted(counts.items())),
                layers=sum(k*v for k,v in counts.items())/steps, steps=steps,
                decode_layers_per_question=sum(k*v for k,v in counts.items())/len(ids))
def pair(e,step):
    p=A/e
    reg=p/'preregistered.json'
    dev=A/'development/p1-prompts.jsonl'
    assert read(reg)['step']==step and read(reg)['targets']==[.48,.30,.12]
    assert Counter(r['domain'] for r in rows(dev))==dict.fromkeys(['en_math','zh_math','science','code'],64)
    src=p/(ARM+'-paired.json')
    pairs=read(src)
    result={'step':step,'paired_file_sha256':digest(src),'dev_sha256':digest(dev),'p1':{},'panels':{}}
    for k in BRANCHES:
        lock=p/k/'locked-tau-star-9b-four-gear.json'
        a=read(lock)
        assert a['checkpoint_step']==step and a['prereg_sha256']==digest(reg) and a['dev_sha256']==digest(dev)
        assert a['joint_targets']==read(reg)['targets']
        cfg=read(p/k/'arms'/ARM/'evaluation-plan.json')
        assert cfg['routing_lock_sha256']==digest(lock)
        for field in ['thresholds','checkpoint_sha256','checkpoint_step']:
            assert cfg['arms'][ARM][field]==a[field]
        result['p1'][k]={key:a[key] for key in ['thresholds','weighted_layers','checkpoint_sha256']}
    title='第 1 輪，僅改 Tail 學習率' if step==1958 else '第 2 輪，Tail 學習率與軌跡選擇同時改動'
    lines=[f'# 9B 四檔 Online 配對核對，步數 {step}', '', title,'',
           'P1 四域等權校準，開發集共 256 題。表中均深按實測解碼步加權，未計入提示詞。淨勝為 Tail1 減 Short，p 為雙側精確 McNemar 值，未校正多重比較。子集行包含在各自的整體行內。','',
           '| 面板 | 題數 | Short 答對 | 均深 | Tail1 答對 | 均深 | 淨勝 | p |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for group,expected in [('math-primary',4337),('evalplus',542),('science',778)]:
        info=pairs[group]
        data={}
        for k in BRANCHES:
            root=p/k/'arms'/ARM/'decode'/group
            out=root/ARM
            audit=out/'audit.jsonl'
            assert digest(audit)==info['audit_sha256'][k]
            assert read(root/'summary.json')['max_new_tokens']==(1024 if group=='evalplus' else 512)
            data[k]={r['id']:r for r in rows(audit)}
            assert len(data[k])==expected
            for f in sorted(out.glob('shard-*-of-*/raw.jsonl')):
                for row in rows(f):
                    r=data[k][row['id']]
                    hist=Counter(row['decode_depths'])
                    assert not hist.keys()-{20,24,28,32}
                    assert 'hist' not in r and r['completion_tokens']==row['completion_tokens']==hist.total()+1
                    r['hist']=hist
            depth=info['depth'][k]
            agg=view(data[k],data[k])
            assert {str(a):b for a,b in agg['depth_counts'].items()}==depth['depth_counts']
            assert isclose(agg['layers'],depth['mean_decoding_layers'])
        x,y=(data[k] for k in BRANCHES)
        assert x.keys()==y.keys() and all(r['panel']==y[i]['panel'] for i,r in x.items())
        for sub in ['all']+sorted({r['panel'] for r in x.values()}):
            ids=[i for i,r in x.items() if sub=='all' or r['panel']==sub]
            a,b=view(ids,x),view(ids,y)
            pair=info['tail1_minus_short'][sub]
            w=sum(y[i]['status']=='correct' and x[i]['status']!='correct' for i in ids)
            l=sum(x[i]['status']=='correct' and y[i]['status']!='correct' for i in ids)
            assert (len(ids),w,l)==(pair['count'],pair['b_only_wins'],pair['a_only_wins'])
            prob=min(1,2*sum(comb(w+l,t) for t in range(min(w,l)+1))/2**(w+l))
            assert isclose(prob,pair['mcnemar_exact_p'],rel_tol=1e-6,abs_tol=1e-12)
            label=group if sub=='all' else sub
            result['panels'][label]=dict(n=len(ids),short=a,tail1=b,tail1_only=w,short_only=l,
                delta_depth=b['layers']-a['layers'],mcnemar_p=prob,pp=100*(w-l)/len(ids))
            lines.append(f"| {label} | {len(ids)} | {a['correct']} | {a['layers']:.3f} | {b['correct']} | {b['layers']:.3f} | {w-l:+d} | {prob:.4g} |")
    ref=read(A.parent/'depth-observed-paired-4337.json')['slices']['all']
    v=ref['v2_online']
    lines+=['',f"原版 v2 採數學單域校準，在競賽集答對 {v['correct']}/{ref['n']}，實測 {v['mean_layers']:.3f}L。此點僅作背景參照。相同 P1 配額也可能有不同的實測均深。"]
    write(O/f'paired-{step}.json',json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    write(O/f'paired-{step}.md','\n'.join(lines)+'\n')
    print(step,'verified',flush=True)

if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    pair('epoch-one',1958)
    if '--watch-final' in sys.argv:
        for attempt in range(720):
            if (A/'epoch-final'/(ARM+'-paired.json')).is_file():
                pair('epoch-final',3916)
                break
            time.sleep(60)
        else:
            raise SystemExit('Waiting period ended before final paired report was available')
