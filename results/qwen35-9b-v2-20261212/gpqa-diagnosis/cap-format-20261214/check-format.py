from inputs import *
from collections import Counter
keys={x['id']:x['answer'] for x in rows(BASE/'panels/science/test-key.jsonl') if x['panel']=='GPQA-Diamond'}
ps={x['id']:x for x in roster()}
for k in arms:
    src=raw(k)
    ids=[i for i,r in src.items() if not legal(r) and r['finish_reason']=='stop']
    allrows={r['id']:r for j in [0,1] for r in rows(P/k/str(j)/'progress.jsonl')}
    if not set(ids)<=allrows.keys():
        print(k,'waiting',len(set(ids)-allrows.keys()));continue
    counts=Counter()
    for i in ids:
        x=allrows[i];q=x['marker_decisions']
        check(len(q)==1 and not x['greedy_mismatch_positions'],'marker')
        pred=list(q.values())[0]['letter']
        text=ps[i]['messages'][0]['content'].removesuffix('\nSolution:')
        fields=re.split(r'^([A-D])\) ',text,flags=re.M)
        last=src[i]['text'].strip().splitlines()[-1].strip()
        ans=last.split('####',1)[-1].strip()
        hits=[c for c,s in zip(fields[1::2],fields[2::2],strict=True) if s.strip()==ans]
        label='unique_correct_text' if hits==[keys[i]] else 'other'
        counts[label+'_'+str(pred==keys[i])]+=1
    print(k,len(ids),dict(counts))
