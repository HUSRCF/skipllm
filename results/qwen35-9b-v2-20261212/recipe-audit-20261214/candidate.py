"""Make a separate g[0] schedule. Only replace the second epoch's trajectory index."""
from pathlib import Path
from collections import Counter
import json,hashlib,os,sys
D=Path(__file__).resolve().parent
V=D.parent
sys.path[:0]=[str(V/'ops-probes/code-formal'),str(V.parents[1])]
from qwen_9b_v2_schedule import load
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(p,x):
    data=(json.dumps(x,ensure_ascii=True,separators=(',',':'))+'\n').encode()
    if p.exists():
        assert p.read_bytes()==data
    else:
        tmp=p.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(p)
src=V/'schedule-staged/schedule.json'
manifest=read(V/'evaluation-v2/checkpoint/sft-data-manifest.json')
assert sha(src)==read(V/'evaluation-v2/checkpoint/design.json')['frozen_schedule_sha256']
orig=read(src)
new=read(src)
s=new['sft']['supervision']
assert len(s)==3916 and all(len(b)==64 for b in s)
assert all(j==0 for b in s[:1958] for i,j in b)
count=0
for b in s[1958:]:
    for x in b:
        assert x[1] in [0,1]
        count+=x[1]
        x[1]=0
assert count==72131
new['coverage']['distinct_trajectories']=len({tuple(x) for b in s for x in b})
assert new['coverage']['distinct_trajectories']==125369
new['variant']={'intention':'untrained shortest-only ablation; matches v2 question order, not the v1 sampler','base_schedule_sha256':sha(src),'second_epoch_replacements':count}
dst=D/'candidate-shortest-only.json'
save(dst,new)
for phase in ('seam','sft'):
    x=load(dst,phase,manifest,seed=3417,world=4,batch_math=1,math_micros=16,replay_micros=1,batch_fineweb=1)
    assert x==new[phase]
assert new['seam']==orig['seam'] and new['sft']['replay']==orig['sft']['replay']
assert s[:1958]==orig['sft']['supervision'][:1958]
assert all(a[0]==b[0] for p,q in zip(orig['sft']['supervision'],s,strict=True) for a,b in zip(p,q,strict=True))
print(sha(dst),new['coverage']['distinct_trajectories'],count)
