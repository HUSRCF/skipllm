"""Compare already completed, paired P1 evaluations. No evaluation prompts or held-out data are loaded."""
from pathlib import Path
import json,hashlib,math,collections
H=Path(__file__).resolve().parent
A=H.parents[1]
def get(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with p.open() as f:
        for s in f:yield json.loads(s)
def match(a,b):
    assert a.keys()==b.keys()
    def val(x):
        return dict(n=len(x),correct=sum(v[0] for v in x.values()),truncated=sum(v[1] for v in x.values()),layers=sum(v[3] for v in x.values())/sum(v[2] for v in x.values()))
    w=sum(1 for k in a if b[k][0] and not a[k][0])
    l=sum(1 for k in a if a[k][0] and not b[k][0])
    p=min(1.,2*sum(math.comb(w+l,i) for i in range(min(w,l)+1))/2**(w+l))
    return dict(old=val(a),new=val(b),diff_pp=100*(w-l)/len(a),wins=w,losses=l,p=p)
data={};sig={}
for ep,step in [('epoch-one',1958),('epoch-final',3916)]:
 e=A/ep
 for run in ('short','tail1'):
    lock=e/run/'locked-tau-star-9b-four-gear.json'
    reg=e/'preregistered.json'
    c=get(lock)
    assert c['checkpoint_step']==step and c['dev_sha256']==sha(A/'development/p1-prompts.jsonl') and c['joint_targets']==[.48,.30,.12]
    assert c['prereg_sha256']==sha(reg)
    for m in ('online','full'):
        mode='four-gear-'+m
        signed=e/(mode+'-paired.json')
        assert sha(signed)==get(e/'complete.json')[mode]
        dest=e/run/'arms'/mode
        if m=='online':assert get(dest/'evaluation-plan.json')['routing_lock_sha256']==sha(lock)
        by={}
        for domain,n in [('math-primary',4337),('evalplus',542),('science',778)]:
            d=dest/'decode'/domain
            assert get(d/'summary.json')['max_new_tokens']==(1024 if domain=='evalplus' else 512)
            source=d/mode/'audit.jsonl'
            assert sha(source)==get(signed)[domain]['audit_sha256'][run]
            sig[str(source.relative_to(A))]=sha(source)
            r={x['id']:x for x in rows(source)}
            assert len(r)==n
            seen=set()
            for file in (d/mode).glob('shard-*-of-*/raw.jsonl'):
                for x in rows(file):
                    k=x['id'];z=r[k]
                    assert k not in seen and len(x['decode_depths'])==z['completion_tokens']-1
                    seen.add(k)
                    cfg=z.get('olympiad_config','')
                    labels=[domain,z['panel']]
                    if cfg:labels.append(cfg)
                    if cfg.startswith('OE_TO_maths_zh_'):labels.append('zh_math')
                    for label in labels:
                        by.setdefault(label,{})[k]=(z['status']=='correct',bool(z['truncated']),len(x['decode_depths']),sum(x['decode_depths']))
            assert seen==set(r)
        data[step,run,m]=by
panels=['math-primary','zh_math','OE_TO_maths_zh_COMP','OE_TO_maths_zh_CEE','OE_TO_maths_en_COMP','minerva_math','evalplus','humanevalplus','mbppplus','science','GPQA-Diamond','SciBench']
out={}
for m in ('online','full'):
 for old,new in [((1958,'tail1'),(3916,'tail1')),((1958,'short'),(3916,'short')),((1958,'short'),(1958,'tail1')),((3916,'short'),(3916,'tail1'))]:
    k=f'{m} {old[1]}-{old[0]} to {new[1]}-{new[0]}'
    out[k]={p:match(data[*old,m][p],data[*new,m][p]) for p in panels}
    if new[0]==3916 and new[1]=='tail1':
        print(k)
        for p in panels:
            z=out[k][p];v=z['old'];w=z['new']
            print(p,v['correct'],w['correct'],'delta %.2f p %.4g'%(z['diff_pp'],z['p']),'depth %.2f->%.2f'%(v['layers'],w['layers']),'trunc',v['truncated'],w['truncated'])
(H/'paired.json').write_text(json.dumps(dict(method='Exploratory, two-sided exact McNemar, unadjusted. P1 equal domain weights, relocked at each checkpoint. Depth is weighted by decoded tokens.',audit_sha256=sig,contrasts=out),indent=2)+'\n')
