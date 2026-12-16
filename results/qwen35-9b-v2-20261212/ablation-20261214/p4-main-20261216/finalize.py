import json,hashlib,os
from pathlib import Path
from collections import Counter
import torch
J=Path(__file__).resolve().parent
os.chdir(J)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(f):return json.loads(Path(f).read_text())
def lines(f):return [json.loads(l) for l in Path(f).open()]
def save(f,s):
    if Path(f).exists() and Path(f).read_text()!=s:raise ValueError(f)
    Path(f).write_text(s)
def check(t,n):
    if not t:raise ValueError(n)
for f in ['audit.json','second/audit.json']:
    r=read(f)
    for rel,h in r['sha256'].items():check(sha(J.parent/rel)==h,rel)
check(r['quarantine_count']==0 and r['rows']==4923,'recheck')
src={x['id']:x for p in r['sha256'] if p.endswith('.jsonl') and 'holds' not in p and 'flags' not in p for x in lines(J.parent/p)}
manual=read('manual-holds.json')
excl=set(manual)|{x['source_id'] for x in lines('dedup-holds.jsonl')}
selected=[];log=[]
for x in torch.load('second/patch-candidates.pt',map_location='cpu',weights_only=False):
    t=src[x['id']]
    if t['source_id'] in excl:continue
    check(t['teacher'] in ('amd/Qwen3.8-Flash-Next','Qwen3.8-Flash-Next','/data/zhuoxu/hipfire/skipllm/models/Qwen3.5-9B'),'teacher')
    check(x['id']==t['id'] and x['dataset']==t['dataset'] and x['resp_len']==t['completion_tokens'] and x['prompt_len']==t['prompt_tokens'] and len(x['full_ids'])==x['resp_len']+x['prompt_len'],'lengths')
    selected.append(x)
    log.append({k:t[k] for k in ('id','source_id','teacher','category','dataset','prompt_tokens','completion_tokens')})
check(len(selected)==len({x['source_id'] for x in log})==4921,'unique IDs')
check(Counter(x['dataset'] for x in log)=={'zh_math':2598,'science_mcq':2323},'domains')
check(all(x['source'] in {v['source_id'] for v in log} for x in read('replacements.json')),'reserve')
check(not Path('patch.pt').exists(),'already issued')
torch.save(selected,'patch.pt')
save('patch-ledger.jsonl',''.join(json.dumps(t)+'\n' for t in log))
summary=dict(parent_pool_questions=125369,added=len(selected),final_questions=125369+len(selected),new_singletons_only=True,
    by_dataset=dict(Counter(x['dataset'] for x in log)),by_category=dict(Counter(x['category'] for x in log)),
    by_teacher=dict(Counter(x['teacher'] for x in log)),added_response_tokens=sum(x['resp_len'] for x in selected),
    review='All Qwen sources rechecked for identity, final answer and leakage. MCQs passed both answer orders. Targeted human-readable review of flags and selected rows, not exhaustive reasoning verification.',
    excluded=sorted(excl),replacements=read('replacements.json'),glm_training_rows=0,
    sha256={f:sha(f) for f in ('audit.json','second/audit.json','manual-holds.json','replacements.json','replace.py','finalize.py','patch-ledger.jsonl','patch.pt')})
save('patch.json',json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:v for k,v in summary.items() if k not in ('replacements','sha256')}))
