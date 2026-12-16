"""P4 WebInstruct MCQ second teacher. Only staged train prompts can leave the host."""
import os,sys,re,json,hashlib,fcntl,time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, wait,FIRST_COMPLETED
from pathlib import Path
H=Path(__file__).resolve().parent
D=H.parent
R=D/'p4-rocm-20261215'
sys.path[:0]=[str(D/'zh-amd'),str(R),str(D)]
import sample as api
from qwen_amd_credentials import read_amd_credential
import audit, p4
from audit import sha, records, read, norm
F=p4.F
api.CAP=384
api.PLAN=H/'plan.json'
PHASE='science-mcq-blind-v1'
SYS=('Give a concise solution in English. State the decisive concept or equation, use the given values, '
     'and justify the correct option in 2 to 4 sentences under 100 words. Do not list every option. '
     'No headings, blank lines or restatement. End with a separate line containing #### followed by one space and the correct capital letter.')
BLOCK=re.compile(r'\b(?:diagram|fig(?:ure)?s?|graphs?|picture|photograph|photo|images?|shown|see attached|attached file|illustration|drawing|brainliest|eliminate|sketch|passage|chart|accompanying|according to the equation|this reaction|highlighted|illustrated|these data|the table|both of these|neither of these|underlined|labels? in|labeled|missing data|see link|as follows[:.]$|screenshot|substance [xy]|bomb|gun|weapon|projectile|bullet|bioweapon|pathogen|malware|exploit|hacking|password|synthesize|synthesis|detonat\w*|explosive\w*|firearms?|ammunition|poison|virus|culturing|bacteria|toxin|opioid|missile|api key|ignore previous|http\w*|www)\b|\ufffd|@|\[asy\]',re.I)
def check(ok,label):
    if not ok:raise RuntimeError(label)
def save(p,x):
    t=p.with_suffix('.part')
    t.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
    t.replace(p)
def inventory(tok):
    cfg=p4.inputs()
    check(api.MODEL=='Qwen3.8-Flash-Next' and api.URL=='https://developer.amd.com.cn/radeon/api/v1/chat/completions','unregistered external destination')
    for m in ('review-manifest.json','screened-manifest.json'):
        for p,h in read(R/m)['files_sha256'].items():check(sha(D/p)==h,p)
    raw={}
    for i in range(8):
        path=R/'returned'/f'shard-{i}'/'raw.jsonl'
        check(sha(path)==read(F/'rocm-source.json')['shards'][str(i)]['raw_sha256'],'rollout')
        raw.update({x['id']:x for x in records(path)})
    forbidden={r['source_id'] for f in [R/'science-mcq.review.jsonl',R/'science-mcq.screened.review.jsonl',R/'science-holds.jsonl'] for r in records(f)}
    forbidden.update(r['origin'] for r in records(D/'p1-prompts.jsonl'))
    rows=[];groups=Counter();counts=Counter()
    prompts={r['id']:r for r in records(F/'prompts.jsonl')}
    for q in records(F/'questions.jsonl'):
        if not q['origin'].startswith('webinstruct:'):continue
        k=q['id']
        reason='passed'
        for j,key in enumerate((q['answer'],q['rotated'])):
            v=audit.classify(raw[k+'/'+str(j)],key)
            if v!='ok':
                reason=v;break
        if reason=='passed' and not 18<=len(tok.encode(raw[k+'/0']['text'].strip(),add_special_tokens=False))+1<=220:
            reason='compactness'
        counts[reason]+=1
        if reason=='passed':continue
        check(q['origin'] not in forbidden and q['domain']=='science_mcq' and k.startswith('patch:train:mcq:'),'scope')
        if BLOCK.search(q['question']) or len({norm(x) for x in q['options']})!=4:
            groups['screened_out']+=1;continue
        priority='format_or_size' if reason not in ('truncated','wrong_letter') else reason
        groups[priority]+=1
        off=1+int(p4.rank(k)[:6],16)%3
        for j,d in enumerate([0,off]):
            p=prompts[k+'/'+str(j)]
            expected=q['stem']+'\n'+'\n'.join(f'{a}) {t}' for a,t in zip('ABCD',q['options'][d:]+q['options'][:d]))
            check(p['partition']=='train' and len(p['messages'])==1 and p['messages'][0]==dict(role='user',content='Solve the problem with a short derivation. End with one line that starts with ####, followed only by the choice letter A through D.\n\nQuestion: '+expected+'\nSolution:'),'prompt integrity')
        rows.append(dict(id=k,subject=q['subject'],reason=reason,priority=priority))
    check(sum(counts.values())==992 and counts['passed']==197 and sum(groups.values())==795,'coverage')
    order=['format_or_size','wrong_letter','truncated']
    rows.sort(key=lambda x:(order.index(x['priority']),p4.rank(x['id'])))
    p4.commit(H/'queue.jsonl',rows)
    plan=dict(model=api.MODEL,endpoint=api.URL,release='review only',training_eligible=False,merged=False,
        system=SYS,prior=dict(counts),queue=dict(groups),worker_limit=5,rpm=19,cap=api.CAP,thinking=False,
        rules='Independent original then rotated if original passes. Original answer 18–220 tokens. Never mix teachers.',
        queue_sha256=sha(H/'queue.jsonl'),input_sha256=sha(F/'plan.json'),controller_sha256=sha(Path(__file__)),
        api_code_sha256=sha(Path(api.__file__)),review_sha256=sha(R/'screened-manifest.json'))
    p4.seal(api.PLAN,plan)
    print('sealed',len(rows),dict(groups),flush=True)
    return prompts,{x['id']:x for x in records(F/'questions.jsonl')},rows

def run(do_send):
    tok=p4.load_tokens()
    prompts,bank,queue=inventory(tok)
    if not do_send:return
    key=read_amd_credential()
    pace=api.Pace()
    path=H/'responses';path.mkdir(exist_ok=True)
    planhash=sha(api.PLAN)
    def query(k,j):
        rid=k+'/'+str(j)
        prompt=dict(id=rid,messages=[dict(role='system',content=SYS),*prompts[rid]['messages']])
        p=path/(hashlib.sha256(rid.encode()).hexdigest()+'.json')
        if not p.exists():
            r=api.request(prompt,PHASE,key,pace)
            if r['private_reasoning']:r['text']=''
            save(p,r)
        a=read(p)
        check(a['recipe_sha256']==planhash and a['id']==rid and a['input_sha256']==hashlib.sha256(json.dumps(api.payload(prompt,PHASE),ensure_ascii=False).encode('utf8')).hexdigest(),'response integrity')
        return a
    def one(x):
        k=x['id'];q=bank[k]
        for j,gold in enumerate((q['answer'],q['rotated'])):
            r=query(k,j)
            if r['private_reasoning'] or not p4.valid(r,gold):
                return ('orig_' if not j else 'rot_')+('private' if r['private_reasoning'] else audit.classify(dict(text=r['text'],finish_reason=r['reason']),gold)),None
            if not j:
                answer=r['text'].strip()
                if not 18<=len(tok.encode(answer,add_special_tokens=False))+1<=220:return 'length',None
        row=p4.training(tok,q,prompts[k+'/0']['messages'][0]['content'],answer)
        return 'passed',dict(**row,teacher=api.MODEL,verification='original and rotated, independently checked against the stored keys',
              requires_manual_review=True,training_eligible=False,merged=False,original_rejection=x['reason'])
    counts=Counter(); subjects=Counter(); kept={}; active={}; pending=iter(queue)
    by_cause=defaultdict(Counter)
    with ThreadPoolExecutor(max_workers=5) as pool:
        while True:
            while len(active)<5:
                x=next(pending,None)
                if x is None:break
                active[pool.submit(one,x)]=x
            if not active:break
            jobs,_=wait(active,return_when=FIRST_COMPLETED)
            for f in jobs:
                x=active.pop(f)
                try:status,row=f.result()
                except Exception as ex:
                    pace.halt.set()
                    print('stop',type(ex).__name__,flush=True)
                    raise SystemExit(2) from None
                counts[status]+=1
                by_cause[x['priority']][status]+=1
                if row:
                    kept[row['id']]=row
                    subjects[row['category']]+=1
            snap=dict(questions=len(queue),checked=sum(counts.values()),accepted=len(kept),outcomes=dict(counts),subjects=subjects,
                      by_first_rejection=by_cause, attempts=pace.tries,throttled=pace.throttled,merged=False,training_eligible=False,
                      updated=time.strftime('%F %T %Z'))
            save(H/'progress.json',snap)
            if snap['checked']%25==0 or snap['checked']<=3:print(snap['updated'],snap['checked'],len(kept),pace.throttled,flush=True)
    review=H/'science-amd.review.jsonl'
    p4.commit(review,[kept[x['id']] for x in queue if x['id'] in kept])
    check(len({x['source_id'] for x in kept.values()})==len(kept),'unique')
    save(H/'done.json',dict(**snap,plan_sha256=planhash,review_sha256=sha(review),requires_manual_review=True))
if __name__=='__main__':
    os.umask(0o077)
    with (H/'run.lock').open('a') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1]=='send')
