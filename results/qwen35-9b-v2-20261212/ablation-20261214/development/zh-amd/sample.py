"""Authenticated AMD queue, P4 Chinese training questions only. No SFT export."""
from __future__ import annotations
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
import hashlib,os,sys,time,json,re,collections,subprocess,threading,random,ssl,urllib.request,urllib.error,http.client
from email.utils import parsedate_to_datetime
HOME=Path(__file__).resolve().parent
D=HOME.parent
Z=D/'p4-zh-v2'
REF=D/'zh-reuse'
ROOT=D.parents[3]
sys.path[:0]=[str(ROOT),str(D),str(Z),str(REF)]
from authorize import valid
from reference import sha,read,records,write,check
from verify_zh import verdict,HAN
from recovery import equations, HINT,check_policy
from run_zh import QUERY,select
from qwen_math_cot_api_rollout import MODEL,HOST,API_PATH,NoRedirect
from p4 import load_tokens,training
URL='https://'+HOST+API_PATH
PLAN=HOME/'ready.json'
WORKERS=5
RPM=19
CAP=512
class AuthError(Exception):pass
class Backoff(Exception):pass
class Protocol(Exception):pass
class NoWork(Exception):pass
def progress(state,**fields):
    p=HOME/'progress.tmp'
    p.write_text(json.dumps(dict(status=state,updated=time.strftime('%Y-%m-%d %H:%M:%S %Z'),**fields),indent=2)+'\n')
    p.replace(HOME/'progress.json')
def pool():
    check(URL=='https://developer.amd.com.cn/radeon/api/v1/chat/completions' and MODEL=='Qwen3.8-Flash-Next','endpoint')
    check_policy()
    for name,h in read(Z/'plan.json')['sha256'].items():check(sha(ROOT/name)==h,'input '+name)
    keys={x['id']:x for x in records(Z/'keys.jsonl')}
    prompts=list(records(Z/'prompts.jsonl'))
    check(len(prompts)==len(keys)==4479 and {x['id'] for x in prompts}==keys.keys(),'roster')
    dev={x['origin'] for x in records(D/'p1-prompts.jsonl')}
    for p in prompts:
        key=keys[p['id']]
        check(p['partition']=='train' and key['origin'] not in dev and p['id'].startswith('patch:train:zh'),'isolation')
        check(p['messages']==[dict(role='user',content=QUERY+key['question'])],'unexpected prompt')
    refs={x['id']:x for x in records(REF/'reference-graphs.jsonl')}
    check(len(refs)==2598 and all(keys[k]['answer']==x['answer'] and x['origin']==keys[k]['origin'] for k,x in refs.items()),'refs')
    return keys,prompts,refs
def build():
    keys,prompts,refs=pool()
    paths=[Z/'plan.json',Z/'prompts.jsonl',Z/'keys.jsonl',REF/'policy.json',REF/'reference-graphs.jsonl',
           ROOT/'qwen_math_cot_api_rollout.py',HOME/'authorize.py',HOME/'sample.py',Z/'run_zh.py',Z/'verify_zh.py',REF/'recovery.py']
    plan=dict(provider='AMD',model=MODEL,endpoint=URL,cap=CAP,temperature=0.0,enable_thinking=False,workers=WORKERS,rpm=RPM,
              n=len(prompts),counts=dict(collections.Counter(x['subject'] for x in keys.values())),
              targets=read(Z/'plan.json')['targets'],merged=False,requires_review=True,
              scope='P4 Chinese only. First pass sees only training prompts. Extra expression-assisted pass only for unresolved Ape items.',
              selection='Keep at most 1299 blind per source. Store additional qualifying outputs separately. Never substitute assisted in blind pool.',
              sha256={str(x.relative_to(ROOT)):sha(x) for x in paths})
    write(PLAN,plan)
def check_plan():
    cfg=read(PLAN)
    for path,h in cfg['sha256'].items():check(sha(ROOT/path)==h,'recipe '+path)
    return cfg
def payload(prompt,phase):
    seed=int.from_bytes(hashlib.sha256((phase+'|'+prompt['id']).encode()).digest()[:4],'big')>>1
    return dict(model=MODEL,messages=prompt['messages'],temperature=0.,top_p=1.,n=1,seed=seed,
                max_tokens=CAP,stream=False,chat_template_kwargs={'enable_thinking':False})
class Pace:
    def __init__(self):
        self.lock=threading.Lock()
        self.due=0.;self.interval=60/RPM;self.throttled=0;self.tries=0;self.halt=threading.Event()
    def sleep(self):
        while not self.halt.is_set():
            with self.lock:
                w=self.due-time.monotonic()
                if w<=0:
                    self.due=time.monotonic()+self.interval
                    self.tries+=1
                    return
            self.halt.wait(w)
        raise Backoff('stopped')
    def pause(self,delay):
        with self.lock:
            self.throttled+=1;self.due=max(self.due,time.monotonic()+delay)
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
                if len(choices)!=1 or reply.get('model') not in (MODEL,'amd/'+MODEL):raise Protocol('schema_or_model')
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
def directory(phase):
    d=HOME/phase;d.mkdir(exist_ok=True)
    return d
def location(d,item):
    return d/(hashlib.sha256(item['id'].encode()).hexdigest()+'.json')
def one(row,phase,token,pace):
    path=location(directory(phase),row)
    if path.is_file():
        r=read(path)
        check(r['id']==row['id'] and r['phase']==phase and r['recipe_sha256']==sha(PLAN) and
            r['input_sha256']==hashlib.sha256(json.dumps(payload(row,phase),ensure_ascii=False).encode()).hexdigest(),'cache')
        return r
    out=request(row,phase,token,pace)
    write(path,out)
    return out
def collect(rows,phase,token,pace):
    results={};d=directory(phase)
    todo=collections.deque()
    for p in rows:
        if location(d,p).exists():results[p['id']]=one(p,phase,token,pace)
        else:todo.append(p)
    def publish():
        progress('collecting',phase=phase,model=MODEL,received=len(results),total=len(rows),requests=pace.tries,
          stopped=sum(r['reason']=='stop' for r in results.values()),throttles=pace.throttled,workers=WORKERS)
    publish()
    for attempt in range(4):
        deferred=[];active={}
        with ThreadPoolExecutor(max_workers=WORKERS) as waiters:
            try:
                while active or todo:
                    while len(active)<WORKERS and todo:
                        p=todo.popleft();active[waiters.submit(one,p,phase,token,pace)]=p
                    done,_=wait(active,return_when=FIRST_COMPLETED)
                    for f in done:
                        p=active.pop(f)
                        try:x=f.result()
                        except Backoff:deferred.append(p);continue
                        results[p['id']]=x
                    publish()
            except BaseException:
                pace.halt.set()
                raise
        if not deferred:break
        if attempt<3:
            progress('cooldown',phase=phase,received=len(results),total=len(rows),deferred=len(deferred))
            time.sleep(90*(attempt+1));todo=collections.deque(deferred)
    if len(results)!=len(rows):raise Backoff('requests_pending')
    return results
def suspend_standby():
    """Only the two pre-existing, sleeping P4 wrappers. No GPU worker is signalled."""
    targets=[('v2-zh-reuse-1214','%63','3717499',REF),('v2-zh-1214','%61','3708942',Z)]
    waiters=[]
    for name,pane,pid,folder in targets:
        p=subprocess.run(['tmux','list-panes','-t','='+name,'-F','#{pane_pid}|#{pane_id}|#{pane_current_path}|#{pane_current_command}'],text=True,capture_output=True)
        if p.returncode:continue
        check(p.stdout.strip()==f'{pid}|{pane}|{folder}|bash','queue identity')
        children=Path('/proc/'+pid+'/task/'+pid+'/children').read_text().split()
        check(len(children)==1,'wrapper state')
        c=children[0]
        check(Path('/proc/'+c+'/cmdline').read_bytes()==b'bash\0queue.sh\0','not a standby shell')
        leaves=Path('/proc/'+c+'/task/'+c+'/children').read_text().split()
        check(len(leaves)==1 and Path('/proc/'+leaves[0]+'/comm').read_text().strip()=='sleep','not idle')
        waiters.append(pane)
    for pane in waiters:
        subprocess.run(['tmux','send-keys','-t',pane,'C-c'],check=True)
    for _ in range(15):
        if all(subprocess.run(['tmux','has-session','-t','='+name],capture_output=True).returncode for name,*_ in targets):
            return
        time.sleep(1)
    raise RuntimeError('standby did not exit')
def assess(raw,x,refs,tok,assisted=False):
    body=raw['text'].strip()
    why=verdict(raw,x['answer'],x['question'])
    if raw['private_reasoning']:why='thinking'
    evidence=None
    if x['id'] in refs:
        evidence=equations(body.rpartition('\n')[0],refs[x['id']])
        if evidence['mismatches']:why='arithmetic_contradiction'
        if assisted and why=='pass' and not evidence['final_value_derived']:why='unchecked_terminal_step'
    if assisted and ('参考算式' in body or '题意不符' in body):why='hint_or_conflict'
    if why=='pass' and len(tok.encode(body,add_special_tokens=False))+1>320:why='over_320'
    if why!='pass':return why,None,evidence
    result=training(tok,x,QUERY+x['question'],body)
    result.update(source_topic=x.get('topic','Ape'),teacher='amd/'+MODEL,phase=raw['phase'],han_count=len(HAN.findall(body)),
            verification='Chinese format and exact final rational, checkable numeric equalities screened',
            requires_manual_review=True,merged=False)
    return why,result,evidence
def grade(keys,answers,refs,tok,assisted=False,seen=None):
    accepted=[];audit=[]
    if seen is None:seen=set()
    for i in sorted(answers):
        why,out,ev=assess(answers[i],keys[i],refs,tok,assisted)
        if out:
            if out['completion'] in seen:why='duplicate'
            else:
                accepted.append(out)
                seen.add(out['completion'])
        audit.append(dict(id=i,status=why,evidence=ev))
    return accepted,audit
def run(token):
    cfg=check_plan()
    keys,prompts,refs=pool()
    pace=Pace();tok=load_tokens()
    # If local decoding started before authentication, leave it alone and only help unresolved cases.
    route=HOME/'route.json'
    if not route.exists():
        if (Z/'controller.lock').exists() or any(Z.glob('raw-*.jsonl')):
            while not (Z/'completed.json').exists():
                progress('waiting_for_already_running_9b')
                if subprocess.run(['tmux','has-session','-t','=v2-zh-1214'],capture_output=True).returncode:raise Protocol('9b_incomplete')
                time.sleep(30)
            while not subprocess.run(['tmux','has-session','-t','=v2-zh-reuse-1214'],capture_output=True).returncode:
                progress('waiting_for_preexisting_9b_assisted_pass')
                time.sleep(30)
            gate={x['id']:x['status'] for x in records(Z/'selection-audit.jsonl')}
            check(set(gate)==set(keys),'late roster')
            fixed=set()
            if (REF/'complete.json').exists():
                check(sha(REF/'assisted-review.jsonl')==read(REF/'complete.json')['assisted_sha256'],'local rescue digest')
                fixed={r['id'] for r in records(REF/'assisted-review.jsonl')}
            todo=[p['id'] for p in prompts if gate[p['id']]!='pass' and p['id'] not in fixed]
            write(route,dict(mode='late_unresolved_only',roster=todo,sha256=sha(Z/'selection-audit.jsonl')))
        else:
            progress('testing_first_training_prompt',model=MODEL)
            r=one(prompts[0],'blind',token,pace)
            if not r['text'].strip() or r['private_reasoning']:raise Protocol('empty_or_thinking')
            check(not (Z/'controller.lock').exists(),'local sampling started during probe')
            suspend_standby()
            write(route,dict(mode='amd_primary',roster=[p['id'] for p in prompts],first_reply_sha256=sha(location(HOME/'blind',prompts[0]))))
    mode=read(route)
    ids=set(mode['roster'])
    chosen_prompts=[p for p in prompts if p['id'] in ids]
    check(len(chosen_prompts)==len(ids),'unknown IDs')
    answers=collect(chosen_prompts,'blind',token,pace)
    accepted,audit=grade(keys,answers,refs,tok)
    chosen=select(accepted)
    chosen_ids={r['id'] for r in chosen}
    write(HOME/'blind-audit.jsonl',audit,True)
    write(HOME/'blind.review.jsonl',chosen,True)
    write(HOME/'blind-reserve.review.jsonl',[r for r in accepted if r['id'] not in chosen_ids],True)
    hints=[dict(id=r['id'],partition='train',messages=[{'role':'user','content':HINT+'\n\n题目：'+keys[r['id']]['question']+'\n参考算式：'+refs[r['id']]['expression']}])
           for r in audit if r['id'] in refs and r['status']!='pass']
    write(HOME/'hint-prompts.jsonl',hints,True)
    counts=collections.Counter(r['category'] for r in chosen)
    report=dict(mode=mode['mode'],blind=len(answers),passed=len(accepted),selected=dict(counts),reserve=len(accepted)-len(chosen),
                reasons=dict(collections.Counter(r['status'] for r in audit)),assisted_requests=len(hints),merged=False)
    write(HOME/'first-pass.json',report)
    assisted=collect(hints,'expression_assisted',token,pace)
    fixed,audit2=grade(keys,assisted,refs,tok,True,{r['completion'] for r in accepted})
    write(HOME/'assisted.review.jsonl',fixed,True)
    write(HOME/'assisted-audit.jsonl',audit2,True)
    write(HOME/'complete.json',dict(**report,assisted_review=len(fixed),unresolved=len(answers)-len(accepted)-len(fixed),
         recipe_sha256=sha(PLAN),sha256={p.name:sha(p) for p in HOME.glob('*.jsonl')}))
    progress('complete',**report,assisted_review=len(fixed))
if __name__=='__main__':
    if sys.argv[1:]==['prepare']:build()
    else:
        value=sys.stdin.buffer.readline(550).strip()
        if not valid(value):sys.exit(77)
        try:run(value.decode('ascii'))
        except AuthError:sys.exit(77)
        except Exception as exc:
            progress('stopped',error_type=type(exc).__name__,reason=str(exc)[:80] if isinstance(exc,(Protocol,Backoff)) else 'check local job')
            print('Stopped',type(exc).__name__,flush=True)
            sys.exit(1)
