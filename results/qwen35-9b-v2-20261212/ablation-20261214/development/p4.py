"""Stage training-only data. No edits to any SFT split or key-bearing evaluation registry."""
import os,sys,subprocess,collections,hashlib,json,re,time,fcntl,random
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parents[3]
sys.path.insert(0,str(ROOT))
from qwen_9b_multiskip_eval import read,seal
from teacher_rollouts import digest,read_jsonl,write_jsonl
from native_reader_gpu_availability import reserve_idle,gpu_uuids
from qwen_math_cot_v2 import INSTRUCTION
from chinese import trace
from fractions import Fraction
MODEL=ROOT/'models/Qwen3.5-9B'
F=D/'p4';N=8
def check(x,msg):
    if not x:raise ValueError(msg)
def commit(path,rows):
    tmp=path.with_suffix('.tmp')
    if path.exists():
        check(read_jsonl(path)==rows,'changed '+path.name);return
    write_jsonl(tmp,rows);tmp.replace(path)
def rank(x):return hashlib.sha256(('3417|patch|'+x).encode()).hexdigest()
def load_tokens():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
def training(tok,row,q,body):
    n=len(tok.encode(body,add_special_tokens=False))+1
    msgs=[{'role':'user','content':q}]
    m=len(tok.apply_chat_template(msgs,tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False))
    check(m+n<=4096 and n<512,'length')
    return dict(id=row['id'],dataset=row['domain'],partition='train',source_split='train',source_id=row['origin'],
        category=row['subject'],stem=row['question'],messages=msgs,completion=body,completion_tokens=n,prompt_tokens=m,
        question_weight=1.,kept_for_question=1,sample=0,sft_domain='math' if row['domain']=='zh_math' else 'science')
def setup():
    F.mkdir(exist_ok=True)
    tok=load_tokens()
    initial=read(D/'plan.json');extra=read(D/'arc-registry.json')
    for n,h in initial['sha256'].items():check(digest(D/n)==h,n)
    check(digest(D/'plan.json')==extra['original_manifest'] and digest(D/'arc-candidates.jsonl')==extra['pool_sha256'],'source')
    targets=initial['p4_additive_target']
    zh=[]
    for x in read_jsonl(D/'zh-candidates.jsonl'):
        val,steps=trace(x['equation'])
        check(Fraction(x['answer'])==val and x['completion']=='\n'.join(steps)+f'\n#### {val}','bad equation')
        if any(w in x['question'] for w in ('错','取近似','商店卖出多少套','填空','\ufffd','☆','□','（）','( )','米/','\t','_','列式不','如何','写出','可能','估计','问题是','正确吗','选出','选择','对不对','%','％')):continue
        if re.search(r'(?<![.\d])0\d|[a-zA-Z]{5,}|[?？].{10,}[?？]|[()（）]{3}|[^，。？]多少[=+÷×]',x['question']):continue
        prompt=INSTRUCTION+'\n\nQuestion: '+x['question']
        zh.append({**training(tok,x,prompt,x['completion']),'verification':'source equation and exact rational recomputation','source_equation':x['equation']})
        if len(zh)==targets['zh_math']:break
    commit(F/'zh-math.verified.jsonl',zh)
    bank=[];prompts=[]
    for file in ('mcq-candidates.jsonl','arc-candidates.jsonl'):
        for x in read_jsonl(D/file):
            if x['subject']=='Mathematics':continue
            if re.search(r'\b(?:above|below|all of these|none of these|both [A-D]|choices? [A-D]|option [A-D]|statements? [A-D]|answers? [A-D]|neither [A-D]|[A-D] (?:and|or) [A-D]|[A-D] only|first two|last two)\b|\b[A-D][.)]\s',x['stem']+' '+' '.join(x['options']),re.I):continue
            if not all(1<=len(p)<=450 for p in x['options']):continue
            bank.append(x)
    bank.sort(key=lambda x:rank(x['id']))
    for x in bank:
        orig=list(range(4))
        off=1+int(rank(x['id'])[:6],16)%3
        for j,order in enumerate((orig,orig[off:]+orig[:off])):
            text=x['stem']+'\n'+'\n'.join(f"{letter}) {x['options'][i]}" for letter,i in zip('ABCD',order))
            instruction='Solve the problem with a short derivation. End with one line that starts with ####, followed only by the choice letter A through D.'
            content=instruction+'\n\nQuestion: '+text+'\nSolution:'
            prompts.append(dict(id=x['id']+'/'+str(j),messages=[dict(role='user',content=content)],partition='train'))
        x['rotated']='ABCD'[('ABCD'.index(x['answer'])-off)%4]
    check(len(set(r['id'] for r in prompts))==2*len(bank),'unique ids')
    commit(F/'questions.jsonl',bank);commit(F/'prompts.jsonl',prompts)
    lock=dict(train_questions=125369,targets=targets,merged=False,
        zh_checked=len(zh),mcq_candidates=len(bank),subjects=dict(collections.Counter(r['subject'] for r in bank)),
        criterion='Both original and rotated keys must match. Keep original short answer only. No gold in model input.',
        status='Staging only, requires review before SFT',shards=N,model=str(MODEL),cap=384,greedy=True,
        sha256={str(p.relative_to(ROOT)):digest(p) for p in [D/'plan.json',D/'arc-registry.json',F/'zh-math.verified.jsonl',F/'questions.jsonl',F/'prompts.jsonl',
          MODEL/'config.json',MODEL/'tokenizer.json',MODEL/'chat_template.jinja',MODEL/'model.safetensors.index.json',Path(__file__).resolve()]})
    seal(F/'plan.json',lock);print(lock['subjects'],len(bank),len(zh))
def inputs():
    plan=read(F/'plan.json')
    for f,h in plan['sha256'].items():check(digest(ROOT/f)==h,f)
    return plan
def worker(i):
    from vllm import LLM,SamplingParams
    cfg=inputs()
    model=LLM(model=str(MODEL),tensor_parallel_size=1,dtype='bfloat16',max_model_len=2048,gpu_memory_utilization=.86,
        limit_mm_per_prompt={'image':0,'video':0},trust_remote_code=False,enforce_eager=True,max_num_seqs=32,max_num_batched_tokens=3072)
    tok=load_tokens()
    rows=read_jsonl(F/'prompts.jsonl')[i::N]
    sample=SamplingParams(temperature=0,max_tokens=cfg['cap'],n=1)
    for j in range(0,len(rows),96):
        path=F/f'raw-{i}-{j}.jsonl'
        batch=rows[j:j+96]
        if path.exists():
            check([r['id'] for r in read_jsonl(path)]==[r['id'] for r in batch],'batch');continue
        inp=[{'prompt_token_ids':tok.apply_chat_template(r['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False)} for r in batch]
        check(max(len(r['prompt_token_ids']) for r in inp)+cfg['cap']<=2048,'too long')
        outs=model.generate(inp,sampling_params=sample,use_tqdm=False)
        result=[dict(id=p['id'],text=o.outputs[0].text,reason=o.outputs[0].finish_reason) for p,o in zip(batch,outs,strict=True)]
        commit(path,result);print('batch',i,j,len(result),flush=True)
    seal(F/f'shard-{i}.done.json',{'plan':digest(F/'plan.json'),'hashes':{p.name:digest(p) for p in F.glob(f'raw-{i}-*.jsonl')}})
def valid(x,answer):
    if x['reason']!='stop':return False
    s=x['text'].strip();body,nl,last=s.rpartition('\n')
    if not nl or last.strip()!='#### '+answer or not 24<=len(body.strip())<=1000 or len(body.splitlines())>10:return False
    if re.search(r'####|<think>|</think>|\b(?:wait|actually|oops|alternatively|hold on|reconsider)\b|\x00|\u2028|\u2029',body,re.I):return False
    return True
def aggregate():
    tok=load_tokens();cfg=inputs()
    bank=read_jsonl(F/'questions.jsonl')
    prompts={r['id']:r for r in read_jsonl(F/'prompts.jsonl')}
    results={}
    for i in range(N):
        meta=read(F/f'shard-{i}.done.json')
        check(meta['plan']==digest(F/'plan.json'),'wrong plan')
        for f,h in meta['hashes'].items():
            check(digest(F/f)==h,'raw checksum')
            for x in read_jsonl(F/f):
                check(x['id'] not in results,'duplicate');results[x['id']]=x
    check(set(results)==set(prompts),'coverage')
    kept=[];causes=collections.Counter()
    for r in bank:
        orig=r['id']+'/0';alt=r['id']+'/1'
        if not valid(results[orig],r['answer']):causes['original']+=1;continue
        if not valid(results[alt],r['rotated']):causes['rotated']+=1;continue
        body=results[orig]['text'].strip()
        x=training(tok,r,prompts[orig]['messages'][0]['content'],body)
        if not 18<=x['completion_tokens']<=220:causes['compactness']+=1;continue
        kept.append({**x,'verification':'original and rotated letter match','teacher':str(MODEL)})
    kept.sort(key=lambda r:(r['category']=='ARC-Easy',rank(r['id'])))
    quota=cfg['targets']['science_mcq']
    chosen=kept[:quota]
    commit(F/'science-mcq.verified.jsonl',chosen)
    receipt=dict(candidates=len(bank),passed=len(kept),kept=len(chosen),shortfall=max(0,quota-len(chosen)),
        counts=dict(collections.Counter(x['category'] for x in chosen)),failure_counts=dict(causes),merged=False,
        sha256=digest(F/'science-mcq.verified.jsonl'),plan_sha256=digest(F/'plan.json'))
    seal(F/'completed.json',receipt);print(receipt)
def dispatch():
    check(inputs()['shards']==N,'shards')
    order=gpu_uuids(range(N))
    pending=[i for i in range(N) if not (F/f'shard-{i}.done.json').exists()]
    active={};tries=collections.Counter()
    while pending or active:
        for u,(p,lease,i) in list(active.items()):
            if p.poll() is None:continue
            lease.close();del active[u]
            print(time.ctime(),'finished',i,p.returncode,flush=True)
            if p.returncode and tries[i]<2:pending.append(i)
        free=[x for x in order if x not in active]
        if pending and free and (reservation:=reserve_idle(free)):
            u,lease=reservation
            i=pending.pop(0);tries[i]+=1
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,CUDA_DEVICE_ORDER='PCI_BUS_ID',VLLM_WORKER_MULTIPROC_METHOD='spawn',VLLM_NO_USAGE_STATS='1',DO_NOT_TRACK='1')
            with (F/f'worker-{i}.log').open('a') as log:
                proc=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker',str(i)],env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),))
            active[u]=(proc,lease,i)
            continue
        time.sleep(5)
    aggregate()
if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='setup':setup()
    if cmd=='worker':worker(int(sys.argv[2]))
    if cmd=='aggregate':aggregate()
    if cmd=='run':
        with (F/'controller.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);dispatch()
