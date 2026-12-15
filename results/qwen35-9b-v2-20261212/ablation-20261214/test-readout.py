"""Run control and quota reconciliation on temporary, already scored stand-ins."""
from pathlib import Path
import runpy,json,tempfile
loc=Path(__file__).resolve().parent
r=runpy.run_path(str(loc/'reconcile-day.py'))
def dump(p,x):p.write_text(json.dumps(x))
with tempfile.TemporaryDirectory() as base:
    d=Path(base)
    c=d/'native';c.mkdir();dump(c/'evaluation-plan.json',{})
    for g in ['math-primary','evalplus']:
        p=c/'decode'/g
        p.mkdir(parents=True)
        real=r['R']/'qwen35-9b-stage2-eval-20261209/arms/native32/decode'/g/'native32'
        (p/'native32').symlink_to(real)
        a=real/'audit.jsonl'
        dump(p/'summary.json',{'audit_sha256':r['sha'](a),'plan_sha256':r['sha'](c/'evaluation-plan.json'),'panels':{'all':{'correct':sum(json.loads(s)['status']=='correct' for s in a.open())}}})
    (d/'middle-quota').symlink_to(loc/'middle-quota')
    b=d/'bell-quota';b.mkdir()
    for f in ['plan.json','audit.jsonl']:(b/f).symlink_to(loc/'middle-quota'/f)
    pair=r['read'](d/'middle-quota/paired.json')
    for info in pair['slices'].values():info['v2_middle']=info['v2_new'];info['new_minus_v2_middle']={'delta':0,'mcnemar_exact':1}
    dump(b/'paired.json',pair);dump(b/'complete.json',{'paired_sha':r['sha'](b/'paired.json'),'questions':4337})
    r['generate'].__globals__.update(D=d,C=c)
    assert r['generate']()==3
    data=r['read'](d/'day-paired.json')
    assert data['bell']['en_comp']['of_those_recovered']==0
    assert data['math-primary']['groups']['all']['native_change']['delta']==0
    print('PASS, fixture references',data['math-primary']['groups']['all']['correct'])
