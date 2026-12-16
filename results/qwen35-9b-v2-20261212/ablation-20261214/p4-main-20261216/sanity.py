import json,sys,hashlib
from pathlib import Path
from collections import Counter
def check(x,label):
    if not x:raise SystemExit(label)
def get(f):return json.loads(Path(f).read_text())
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
plan=get('schedule.json');m=get('data/sft-data-manifest.json')
check(digest('schedule.json')==m['p4_schedule_sha256']==get('schedule-check.json')['schedule_sha256'],'schedule')
check(m['train_questions']==130290 and m['train_traces_total']==202421 and m['sha256']['math-train-grouped.pt']==plan['supervision_sha256'],'corpus')
sft=plan['sft']['supervision']
check(len(sft)==4070 and all(len(b)==64 for b in sft),'size')
pairs=Counter((i,j) for row in sft for i,j in row)
q=Counter(i for row in sft for i,j in row)
check(set(q)==set(range(130290)) and len(pairs)==202421 and Counter(q.values())=={1:100,2:130190},'coverage')
check(all(pairs[i,0]==2 for i in range(125369,130290)),'P4 exposure')
check(all(j==0 for b in sft[:2035] for _,j in b),'first epoch trace 0')
for e in (0,1):
    ids={i for b in sft[e*2035:(e+1)*2035] for i,j in b}
    check(len(ids)==130240 and set(range(130290))-ids==set(plan['coverage']['omissions'][e]),'epoch')
warm={i for b in plan['seam']['supervision'] for i,j in b}
check(len(warm)==38400 and warm.isdisjoint(i for b in sft[:800] for i,j in b),'seam')
bank=[i for p in ('seam','sft') for b in plan[p]['replay'] for i in b]
check(len(bank)==len(set(bank))==18680 and 0<=min(bank)<=max(bank)<20000,'replay')
print('Checked 4070 x 64, 202421 distinct traces, 9842 P4 presentations and 18680 unique replay windows.')
