"""CPU-only check of both schedules on the registered tokenized supervision. No writes on the training host."""
import sys,torch,hashlib,json,statistics
from pathlib import Path
v=Path('/media/P4501/skipllm-runs/qwen35-9b-v2-20261212')
p=v/'data/math-train-grouped.pt'
q=v/'registered-optimized/schedule.json'
with p.open('rb') as f:
    h=hashlib.sha256()
    for part in iter(lambda:f.read(8388608),b''):h.update(part)
s=json.loads(q.read_bytes());assert h.hexdigest()==s['supervision_sha256']
assert hashlib.sha256(q.read_bytes()).hexdigest()=='9a1f11db44f95d7a170bbe9bb187dcbc0835bf1be69fa8be028ab0cdb04ad398'
g=torch.load(p,map_location='cpu',mmap=True,weights_only=True)
assert all(len(x)<=2 and x[0]['resp_len']<=x[-1]['resp_len'] for x in g)
def calc(updates,shortest):
    total=eff=changed=ties=0
    longest=[]
    for batch in updates:
        x=[g[i][0 if shortest else j] for i,j in batch]
        changed+=sum(1 for i,j in batch if shortest and j and g[i][0]['resp_len']<g[i][j]['resp_len'])
        ties+=sum(1 for i,j in batch if shortest and j and g[i][0]['resp_len']==g[i][j]['resp_len'])
        total+=sum(int(r['resp_len']) for r in x)
        eff+=sum(min(int(r['resp_len']),220) for r in x)
        longest.extend(max(int(r['full_ids'].numel()) for r in x[k:k+4]) for k in range(0,len(x),4))
    return dict(labels=total,capped_labels=eff,strictly_shorter=changed,length_ties=ties,
                max_input_tokens=max(longest),mean_max_per_rank_group=statistics.mean(longest))
u=s['sft']['supervision']
o=dict(source=h.hexdigest(),e1=calc(u[:1958],False),original_e2=calc(u[1958:],False),candidate_e2=calc(u[1958:],True))
assert o['original_e2']['labels']+o['e1']['labels']==50882250
print(json.dumps(o,indent=2))
