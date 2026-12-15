from pathlib import Path
import json,hashlib,os,sys,re
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parent
D=P.parent
V=D.parent
R=V.parent
ROOT=R.parent
BASE=R/'qwen35-9b-baseline-eval-20261208'
FLA=R/'qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0'
arms={'four-v1':D/'replica-4090-v1/arms/four-gear-full','four-v2':V/'evaluation-v2/arms/four-gear-full',
      'native-v1':R/'qwen35-9b-stage2-eval-20261209/arms/native32','native-v2':D/'replica-4090-native-gpqa/arms/native32'}
def check(test,msg):
    if not test:raise ValueError(msg)
def read(p):return json.loads(p.read_bytes())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(8<<20),b''):h.update(x)
    return h.hexdigest()
def rows(p):
    with p.open() as f:yield from map(json.loads,f)
def write(p,obj):
    temp=p.with_suffix('.tmp.'+str(os.getpid()))
    temp.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    temp.replace(p)
def pin(p,obj):
    if p.exists():check(read(p)==obj,f'changed {p}')
    else:write(p,obj)
def roster():
    return [r for r in rows(BASE/'panels/science/test-prompts.jsonl') if r['dataset']=='GPQA-Diamond']
def rawfiles(k):
    d=arms[k];return sorted((d/'decode/science'/d.name).glob('shard-*/raw.jsonl'))
def raw(k):
    l=[x for f in rawfiles(k) for x in rows(f) if x['id'].startswith('gpqa-diamond:')]
    z={x['id']:x for x in l}
    check(len(l)==198 and z.keys()=={r['id'] for r in roster()},k)
    return z
def legal(x):
    return x['finish_reason']=='stop' and re.fullmatch(r'#### [A-D]',x['text'].strip().splitlines()[-1].strip()) is not None
def arm_data(k):
    d=arms[k];pl=read(d/'evaluation-plan.json');w=pl['arms'][d.name];ck=Path(w['checkpoint'])
    check(sha(ck)==w['checkpoint_sha256'],k+' checkpoint')
    panel=d/'panels/science'
    check(sha(panel/'plan.json')==pl['groups']['science']['registry_sha256'],k+' registry')
    check(sha(panel/'test-prompts.jsonl')==read(panel/'plan.json')['sha256']['test-prompts.jsonl'],'prompts')
    check([x for x in rows(panel/'test-prompts.jsonl') if x['dataset']=='GPQA-Diamond']==roster(),k+' prompt drift')
    check(pl['groups']['science']['cap']==512 and not pl['enable_thinking'] and pl['sampling']=='greedy' and pl['dtype']=='bfloat16',k)
    for f,key in [('tokenizer.json','tokenizer'),('chat_template.jinja','chat_template'),('config.json','model_config')]:
        check(sha(Path(pl['model'])/f)==pl[key+'_sha256'],key)
    if k.startswith('four'):
        check(w['thresholds'] is None and pl['four_gear_evaluator_sha256']==sha(ROOT/'qwen_9b_multiskip_eval.py'),k)
        check(sha(Path(pl['four_gear_executor']['path']))==pl['four_gear_executor']['sha256'],k)
    r=raw(k)
    by=[[],[]]
    totals=[0,0]
    ids=sorted(r,key=lambda i:(-r[i]['completion_tokens'],i))
    for i in ids:
        if legal(r[i]):continue
        a=0 if totals[0]<=totals[1] else 1
        by[a].append(i)
        totals[a]+=1024 if r[i]['finish_reason']=='length' else r[i]['completion_tokens']
    for block in by:
        block.sort(key=lambda i:(r[i]['finish_reason']=='length',i))
    return dict(plan_sha=sha(d/'evaluation-plan.json'),checkpoint_sha=w['checkpoint_sha256'],raw_sha=[sha(f) for f in rawfiles(k)],
                audit_sha=sha(d/'decode/science'/d.name/'audit.jsonl'),shards=by,original_legal=sum(legal(x) for x in r.values()),
                truncated=sum(x['finish_reason']=='length' for x in r.values()),stats=[ck.stat().st_mtime_ns,ck.stat().st_size])
if __name__=='__main__':
    with ThreadPoolExecutor(4) as pool:
        meta=dict(zip(arms,pool.map(arm_data,arms)))
    pin(P/'inventory.json',dict(arms=meta,inputs_sha=sha(P/'inputs.py'),source=sha(BASE/'panels/science/plan.json'),
        scorer=sha(BASE/'score.py'),decoder={f:sha(ROOT/f) for f in ['qwen_native_skip.py','qwen_native_skip_eval.py','qwen_9b_multiskip_eval.py']}))
    for k,b in meta.items(): print(k,b['truncated'],b['original_legal'],list(map(len,b['shards'])))
