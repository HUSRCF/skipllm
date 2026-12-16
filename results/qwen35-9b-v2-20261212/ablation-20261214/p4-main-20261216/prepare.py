"""Build the additive P4 train stream on NUMA1. Keep the old data and old warmup immutable."""
from pathlib import Path
import os,sys,hashlib,json,torch,numpy as np,statistics
from collections import Counter
J=Path(__file__).resolve().parent
os.chdir(J)
sys.path.insert(0,str(J/'code'))
from qwen_9b_v2_schedule import BANK,load
from qwen_math_cot_sft import build_replay_schedule
from teacher_rollouts import digest
B=J.parent/'branch-l13-20-20261215'
S=J.parents[1]/'registered-optimized/data'
D=J/'data'
D.mkdir(exist_ok=True)
seed=3417
def check(x,t):
    if not x:raise ValueError(t)
def get(f):return json.loads(f.read_bytes())
def output(f,x):
    data=(json.dumps(x,separators=(',',':')) if f.name=='schedule.json' else json.dumps(x,indent=2))+'\n'
    if f.exists():check(f.read_text()==data,'changed '+str(f))
    else:
        tmp=f.with_suffix('.tmp')
        with tmp.open('w') as w:w.write(data);w.flush();os.fsync(w.fileno())
        tmp.replace(f)
def summarize(v):
    v=sorted(v)
    return dict(n=len(v),sum=sum(v),**{'p'+str(q):v[round(q*(len(v)-1)/100)] for q in (50,90,99)},max=v[-1])
def lengths(items):
    d={name:summarize([fn(x) for x in items]) for name,fn in [('prompt_tokens',lambda x:x['prompt_len']),('resp_tokens',lambda x:x['resp_len']),('seq_tokens',lambda x:x['full_ids'].numel()-1)]}
    d['resp_tokens']['mean']=round(d['resp_tokens']['sum']/len(items),2)
    return d
check(not (J/'train/design.json').exists(),'live run')
check(digest(B/'schedule.json')=='95a5c316893e6c3ba2f3f2c39d4bad3ee5595ac016dfcf0354b9359f55ba15e9','parent schedule')
parent=get(B/'schedule.json')
seam=parent['seam']
warm={i for update in seam['supervision'] for i,j in update}
check(len(warm)==38400 and seam['supervision']==parent['sft']['supervision'][1358:1958],'warmup exposure')
m=get(S/'sft-data-manifest.json')
check(m['sha256']['math-train-grouped.pt']==parent['supervision_sha256'],'source')
p=get(J/'patch.json')
for f,h in p['sha256'].items():check(digest(J/f)==h,f)
for name,h in m['sha256'].items():
    check(digest(S/name)==h,name)
    if name=='math-train-grouped.pt':continue
    if not (D/name).is_symlink():(D/name).symlink_to((S/name).resolve())
    check((D/name).resolve()==(S/name).resolve(),name)
print('Opening checked training pool',flush=True)
groups=torch.load(S/'math-train-grouped.pt',map_location='cpu',weights_only=False)
check(len(groups)==125369 and sum(map(len,groups))==197500,'original pool')
patch=torch.load(J/'patch.pt',map_location='cpu',weights_only=False)
ledger=[json.loads(x) for x in (J/'patch-ledger.jsonl').read_text().splitlines()]
check([x['id'] for x in patch]==[x['id'] for x in ledger] and len(patch)==4921 and all('Qwen' in x['teacher'] for x in ledger),'patch')
groups.extend([x] for x in patch)
n=len(groups)
check(len(set(g[0]['id'] for g in groups))==n==130290,'IDs')
check(all(len(g) in (1,2) and g[0]['resp_len']<=g[-1]['resp_len'] and g[0]['id']==g[-1]['id'] for g in groups),'sort')
items=[x for g in groups for x in g]
check(all(x['full_ids'].numel()==x['prompt_len']+x['resp_len']<=4097 and x['resp_len']>=2 for x in items),'length')
check(len(items)==202421,'coverage')
m.update(train_questions=n,train_traces_total=len(items),train_token_stats=lengths(items),p4_patch_sha256=digest(J/'patch.json'),base_manifest_sha256=digest(S/'sft-data-manifest.json'))
check(m['train_token_stats']['resp_tokens']['sum']==36826933+519433,'tokens')
steps,remainder=divmod(n,64)
check((steps,remainder)==(2035,50),'step horizon')
rosters=[];omit=[];counts=[];updates=[];seen=set()
singles={i for i,g in enumerate(groups[:125369]) if len(g)==1 and g[0]['dataset']!='webinstruct_science' and i not in warm}
for epoch in range(2):
    rng=np.random.default_rng([seed,101,epoch])
    perm=rng.permutation(n).tolist()
    prev=omit[0] if epoch else []
    omitted=[i for i in reversed(perm) if i in singles and i not in prev][:remainder]
    omit.append(omitted)
    blocked=set(omitted+prev)
    roster=prev+[i for i in perm if i not in blocked]
    if epoch==0:
        prefix=[i for i in roster if i not in warm][:800*64]
        used=set(prefix)
        # Uniformly mix the seam subset back into the rest, instead of a block of warmup-only rows.
        tail=[i for i in roster if i not in used]
        rng.shuffle(tail)
        roster=prefix+tail
    check(len(set(roster))==len(roster)==steps*64,'roster')
    rosters.append(set(roster))
    counts.append(dict(Counter(groups[i][0]['dataset'] for i in roster)))
    micro_rng=np.random.default_rng([seed,211,epoch])
    for start in range(0,len(roster),64):
        batch=[(i,len(groups[i])-1 if epoch else 0) for i in roster[start:start+64]]
        batch.sort(key=lambda x:groups[x[0]][x[1]]['full_ids'].numel(),reverse=True)
        order=micro_rng.permutation(16).tolist()
        updates.append([pair for j in order for pair in batch[j*4:j*4+4]])
        seen.update(batch)
check(not warm.intersection(i for row in updates[:800] for i,j in row),'repeated seam')
check(len(rosters[0]|rosters[1])==n and len(seen)==len(items) and set(omit[0])<={i for i,j in updates[steps]},'trajectories')
check(all(c['webinstruct_science']==8950 and c['zh_math']==2598 and c['science_mcq']==2323 for c in counts),'patch frequency')
replay=build_replay_schedule(BANK,600+2*steps,4,seed)
check(len(set(replay.ravel().tolist()))==replay.size==18680 and all(sum(x<10000 for x in row)==2 for row in replay),'replay')
check(replay[:600].tolist()==seam['replay'] and replay[600:4516].tolist()==parent['sft']['replay'],'replay prefix')
def seq(i,j):return groups[i][j]['full_ids'].numel()-1
def pos(row):return sum((seq(i,j)+15)//16*16 for i,j in row)+4*4096
tokens=[sum(groups[i][j]['resp_len'] for i,j in row) for row in updates]
positions=[pos(row) for row in updates]
shapes=[(sum(seq(i,j)>512 for i,j in row),idx+1) for idx,row in enumerate(updates)]
print('Schedule and coverage validated. Writing grouped data.',flush=True)
target=D/'math-train-grouped.pt'
tmp=D/'math-train-grouped.build.pt'
with tmp.open('wb') as w:torch.save(groups,w);w.flush();os.fsync(w.fileno())
if target.exists():
    check(digest(tmp)==digest(target),'existing train mismatch')
    tmp.unlink()
else:tmp.replace(target)
m['sha256'][target.name]=digest(target)
coverage=dict(unique_questions=n,distinct_trajectories=len(seen),sft_exposures=len(updates)*64,omissions=omit,epoch_dataset_counts=counts,sft_replay_positions=2*steps*4*4096)
plan=dict(seed=seed,context=4096,supervision_sha256=m['sha256'][target.name],replay_bank_shape=BANK,
    sft=dict(supervision=updates,replay=replay[600:].tolist()),seam=seam,coverage=coverage)
output(J/'schedule.json',plan)
m['p4_schedule_sha256']=digest(J/'schedule.json')
output(D/'sft-data-manifest.json',m)
stage=load(J/'schedule.json','sft',m,seed=seed,world=4,batch_math=1,math_micros=16,replay_micros=1,batch_fineweb=1)
check(stage['replay']==plan['sft']['replay'] and [[tuple(x) for x in row] for row in stage['supervision']]==updates,'reload')
audit={k:v for k,v in coverage.items() if k!='omissions'}
audit.update(steps=len(updates),epoch_steps=steps,singletons_once=len(omit[0]+omit[1]),p4_exposures=2*len(patch),supervised_tokens=sum(tokens),input_positions=sum(positions),
    mean_input_positions=round(statistics.mean(positions),3),first_10_positions=positions[:10],first_10_response_tokens=tokens[:10],
    highest_position_step=int(np.argmax(positions))+1,peak_positions=max(positions),max_long_rows=max(shapes)[0],seam_overlap_first_800=0,
    unique_replay_including_seam=int(replay.size),stage2_replay_windows=steps*8,schedule_sha256=m['p4_schedule_sha256'],seam_schedule_sha256=digest(B/'schedule.json'),
    hardware='DP8 with four logical lanes and three supervised microbatches per replay rank',init='L13-20 warmup at step 600. No step-800 weights or optimizer state used.')
output(J/'schedule-check.json',audit)
print(json.dumps(audit),flush=True)
