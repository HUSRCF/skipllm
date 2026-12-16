"""AMD GLM follow-up to the P4 train-only science MCQ run. No SFT export."""
import sys,os,fcntl,hashlib,json,time,re,random,http.client,urllib.request,urllib.error,threading
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from email.utils import parsedate_to_datetime
H=Path(__file__).resolve().parent
Q=H.parent/'p4-amd-20261215'
sys.path.insert(0,str(Q))
from retry import check,api,p4,audit,read,sha,records,SYS,BLOCK,D,F,R,read_amd_credential,save
from sample import Pace,Protocol,AuthError,Backoff,NoRedirect
MODEL='GLM-5.3-Flash'
SUPPORTED=(MODEL,'self-dploy/'+MODEL,'amd/'+MODEL)
CAP=1024
PLAN=H/'plan.json'
URL='https://developer.amd.com.cn/radeon/api/v1/chat/completions'
PHASE='p4-blind-glm-science-20261216'
PARENT='e1ff8e2eb861ac30ef3815c6cc263f79650531d7e9a63daf56b7d6db25df887b'
def payload(prompt,phase):
    check(phase==PHASE and prompt['id'].startswith('patch:train:mcq:') and prompt['id'].endswith(('/0','/1')),'unapproved item')
    p=api.payload(prompt,phase)
    p.update(model=MODEL,max_tokens=CAP)
    return p
def request(prompt,phase,token,pace):
    body=json.dumps(payload(prompt,phase),ensure_ascii=False).encode('utf8')
    recipe=sha(PLAN)
    opener=urllib.request.build_opener(NoRedirect())
    for trial in range(6):
        pace.sleep()
        req=urllib.request.Request(URL,data=body,headers={'Content-Type':'application/json','Authorization':'Bearer '+token})
        try:
            try:r=opener.open(req,timeout=150)
            except urllib.error.HTTPError as e:r=e
            with r:
                status=r.getcode()
                retry=r.headers.get('Retry-After','')
                data=r.read(200000)
            if status in (401,403):raise AuthError()
            if status==200:
                reply=json.loads(data)
                choices=reply.get('choices') or []
                if len(choices)!=1 or reply.get('model') not in SUPPORTED:raise Protocol('schema_or_model')
                c=choices[0];msg=c.get('message') or {};text=msg.get('content') or ''
                usage=reply.get('usage') or {}
                private=bool(any(msg.get(k) for k in ['reasoning_content','reasoning','reasoning_details']) or
                             (usage.get('completion_tokens_details') or {}).get('reasoning_tokens'))
                if not isinstance(text,str) or token in text or not isinstance(c.get('finish_reason'),str):raise Protocol('invalid_content')
                return dict(id=prompt['id'],model=reply['model'],phase=phase,text=text,reason=c['finish_reason'],
                       private_reasoning=private,api_prompt_tokens=usage.get('prompt_tokens'),
                       api_completion_tokens=usage.get('completion_tokens'),recipe_sha256=recipe,
                       input_sha256=hashlib.sha256(body).hexdigest())
            if status not in (408,425,429,301,302) and status<500:raise Protocol('http_'+str(status))
            delay=30*(trial+1) if status==429 else min(60,2**(trial+1))
            if retry:
                try:delay=max(delay,int(retry) if retry.isdecimal() else parsedate_to_datetime(retry).timestamp()-time.time())
                except (ValueError,TypeError,OverflowError):pass
            if delay>3600:raise Backoff('extended_provider_pause')
            if status==429:pace.pause(delay)
        except (http.client.HTTPException,OSError,ValueError):
            delay=min(60,3*2**trial)
        if trial!=5:pace.halt.wait(delay+random.random())
    raise Backoff('transient_limit')
def inventory(tok):
    check(URL==api.URL and api.RPM==19 and sha(Q/'audit-final.json')==PARENT,'parent or provider changed')
    a=read(Q/'audit-final.json')
    d=read(Q/'done.json')
    c=read(Q/'plan.json')
    check(a['ready_for_review'] and d['checked']==761 and d['accepted']==376 and a['coverage']['rejected']==385,'parent results')
    check(a['completed_sha256']==sha(Q/'done.json') and a['plan_sha256']==d['plan_sha256']==sha(Q/'plan.json'),'parent manifests')
    check(c['controller_sha256']==sha(Q/'retry.py') and c['api_code_sha256']==sha(Path(api.__file__)) and c['system']==SYS,'parent code')
    check(c['queue_sha256']==sha(Q/'queue.jsonl') and d['review_sha256']==sha(Q/'science-amd.review.jsonl'),'parent lists')
    p4.inputs()
    check(c['input_sha256']==sha(F/'plan.json') and c['review_sha256']==sha(R/'screened-manifest.json'),'source')
    for n,h in read(R/'screened-manifest.json')['files_sha256'].items():check(sha(D/n)==h,'rocm')
    accepted={x['id'] for x in records(Q/'science-amd.review.jsonl')}
    excluded={x['source_id'] for f in [R/'science-mcq.review.jsonl',R/'science-mcq.screened.review.jsonl',R/'science-holds.jsonl'] for x in records(f)}
    excluded.update(x['origin'] for x in records(D/'p1-prompts.jsonl'))
    check(len(accepted)==376,'duplicate accepted')
    bank={x['id']:x for x in records(F/'questions.jsonl')}
    prompts={x['id']:x for x in records(F/'prompts.jsonl')}
    rows=[];all_reasons=Counter()
    for x in records(Q/'queue.jsonl'):
        k=x['id'];q=bank[k]
        if k in accepted:continue
        check(k.startswith('patch:train:mcq:') and q['origin'].startswith('webinstruct:') and q['domain']=='science_mcq' and q['origin'] not in excluded,'scope')
        check(not BLOCK.search(q['question']) and len({audit.norm(t) for t in q['options']})==4,'screening')
        shift=1+int(p4.rank(k)[:6],16)%3
        for j,off in enumerate((0,shift)):
            p=prompts[f'{k}/{j}']
            body=q['stem']+'\n'+'\n'.join(f'{l}) {v}' for l,v in zip('ABCD',q['options'][off:]+q['options'][:off]))
            msg='Solve the problem with a short derivation. End with one line that starts with ####, followed only by the choice letter A through D.\n\nQuestion: '+body+'\nSolution:'
            check(p['partition']=='train' and p['messages']==[{'role':'user','content':msg}],'prompt integrity')
        check('ABCD'[('ABCD'.index(q['answer'])-shift)%4]==q['rotated'],'rotation')
        why='passed'
        for j,key in enumerate((q['answer'],q['rotated'])):
            rid=f'{k}/{j}'
            path=Q/'responses'/(hashlib.sha256(rid.encode()).hexdigest()+'.json')
            check(sha(path)==a['checksums'][path.name],'parent response')
            obj=read(path)
            reason=audit.classify(dict(text=obj['text'],finish_reason=obj['reason']),key)
            if reason!='ok':
                why=('rot_' if j else 'orig_')+reason;break
            if not j and not 18<=len(tok.encode(obj['text'].strip(),add_special_tokens=False))+1<=220:
                why='length';break
        check(why!='passed','ineligible retry')
        group='wrong_letter' if why.endswith('wrong_letter') else 'truncated' if why.endswith('truncated') else 'format_or_size'
        all_reasons[why]+=1
        rows.append(dict(id=k,priority=group,reason=why,subject=q['subject']))
    check(all_reasons+Counter(passed=len(accepted))==Counter(d['outcomes']),'rejection accounting')
    check(len({bank[r['id']]['origin'] for r in rows})==len(rows)==385,'unique')
    rows.sort(key=lambda x:(['wrong_letter','format_or_size','truncated'].index(x['priority']),p4.rank(x['id'])))
    p4.commit(H/'queue.jsonl',rows)
    plan=dict(model=MODEL,endpoint=URL,aliases=SUPPORTED,phase=PHASE,temperature=0,thinking_requested=False,cap=CAP,system=SYS,
        worker_limit=5,rpm=api.RPM,queue_sha256=sha(H/'queue.jsonl'),queue=dict(Counter(x['priority'] for x in rows)),
        policy='No answer hints. Original then independent rotation. Only visible completions. Original 18-220 tokens. Review only.',
        input_sha256=sha(F/'plan.json'),parent_audit_sha256=PARENT,review_sha256=sha(R/'screened-manifest.json'),
        controller_sha256=sha(Path(__file__)),api_code_sha256=sha(Path(api.__file__)),training_eligible=False,merged=False)
    plan['aliases']=list(SUPPORTED)
    p4.seal(PLAN,plan)
    return prompts,bank,rows
def prompt_for(prompts,rid):
    return dict(id=rid,messages=[dict(role='system',content=SYS),*prompts[rid]['messages']])
def run(mode):
    tok=p4.load_tokens()
    prompts,bank,queue=inventory(tok)
    print(time.strftime('%F %T %Z'),MODEL,dict(Counter(x['priority'] for x in queue)),flush=True)
    if mode=='prep':return
    check(mode=='send','unknown mode')
    pace=Pace()
    key=read_amd_credential()
    raw=H/'responses';raw.mkdir(exist_ok=True)
    signature=sha(PLAN)
    def query(k,j):
        rid=f'{k}/{j}'
        p=raw/(hashlib.sha256(rid.encode()).hexdigest()+'.json')
        prompt=prompt_for(prompts,rid)
        if not p.is_file():
            r=request(prompt,PHASE,key,pace)
            if re.search(r'</?(?:think|reasoning)\b',r['text'],re.I):r['text']=''
            save(p,r)
        obj=read(p)
        check(obj['recipe_sha256']==signature and obj['model'] in SUPPORTED and obj['id']==rid and
              obj['input_sha256']==hashlib.sha256(json.dumps(payload(prompt,PHASE),ensure_ascii=False).encode()).hexdigest(),'unmatched response')
        return obj
    def one(x):
        k=x['id'];q=bank[k]
        for j,gold in enumerate((q['answer'],q['rotated'])):
            r=query(k,j)
            if not p4.valid(r,gold):
                return ('rot_' if j else 'orig_')+audit.classify(dict(text=r['text'],finish_reason=r['reason']),gold),None
            if not j:
                answer=r['text'].strip()
                if not 18<=len(tok.encode(answer,add_special_tokens=False))+1<=220:return 'length',None
        row=p4.training(tok,q,prompts[k+'/0']['messages'][0]['content'],answer)
        return 'passed',dict(**row,teacher=MODEL,verification='GLM original and rotated independently verified',qwen_rejection=x['reason'],
                             requires_manual_review=True,merged=False,training_eligible=False)
    counts=Counter(); kept={}; by=defaultdict(Counter)
    def record(item,result):
        status,row=result
        counts[status]+=1;by[item['priority']][status]+=1
        if row:kept[item['id']]=row
        snap=dict(questions=len(queue),checked=sum(counts.values()),accepted=len(kept),outcomes=dict(counts),
             by_first_rejection=by,attempts_this_process=pace.tries,throttled_this_process=pace.throttled,
             model=MODEL,merged=False,training_eligible=False,updated=time.strftime('%F %T %Z'))
        save(H/'progress.json',snap)
        if snap['checked']<=3 or snap['checked']%25==0:print(snap['updated'],snap['checked'],snap['accepted'],pace.throttled,flush=True)
    # Validate provider identity and cache the first real request before concurrency.
    record(queue[0],one(queue[0]))
    with ThreadPoolExecutor(max_workers=5) as pool:
        pending=iter(queue[1:]);active={}
        while True:
            while len(active)<5:
                item=next(pending,None)
                if item is None:break
                active[pool.submit(one,item)]=item
            if not active:break
            ready,_=wait(active,return_when=FIRST_COMPLETED)
            for job in ready:
                item=active.pop(job)
                try:record(item,job.result())
                except Exception:
                    pace.halt.set();raise
    review=H/'science-glm.review.jsonl'
    p4.commit(review,[kept[x['id']] for x in queue if x['id'] in kept])
    save(H/'done.json',dict(**read(H/'progress.json'),review_sha256=sha(review),plan_sha256=signature,requires_manual_review=True))
if __name__=='__main__':
    os.umask(0o077)
    with (H/'run.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:run(sys.argv[1])
        except (AuthError,Protocol,Backoff) as exc:
            print('client stop',type(exc).__name__,str(exc) if isinstance(exc,Protocol) else '',flush=True)
            raise SystemExit(2)
