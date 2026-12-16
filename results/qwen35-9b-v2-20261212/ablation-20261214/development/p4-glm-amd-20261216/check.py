"""Check completed original/rotation pairs offline. Never submit, modify or merge a row."""
import json,hashlib,collections,os,re,time
from pathlib import Path
from driver import SUPPORTED,payload as make_payload,Q,PARENT,api,read,sha,records,p4,D,F,R,H,SYS,PHASE,check,BLOCK

def audit():
    cfg=read(H/'plan.json')
    check(cfg['controller_sha256']==sha(H/'driver.py') and cfg['api_code_sha256']==sha(Path(api.__file__)),'source')
    check(cfg['input_sha256']==sha(F/'plan.json') and cfg['queue_sha256']==sha(H/'queue.jsonl') and
          cfg['review_sha256']==sha(R/'screened-manifest.json'),'registry')
    roster=records(H/'queue.jsonl')
    check(sha(Q/'audit-final.json')==cfg['parent_audit_sha256']==PARENT,'wrong Qwen parent')
    parent={x['id'] for x in records(Q/'queue.jsonl')}
    accepted={x['id'] for x in records(Q/'science-amd.review.jsonl')}
    check({x['id'] for x in roster}==parent-accepted,'wrong complement')
    bank={r['id']:r for r in records(F/'questions.jsonl')}
    blocked={x['source_id'] for file in (R/'science-mcq.screened.review.jsonl',R/'science-holds.jsonl') for x in records(file)}
    blocked.update(x['origin'] for x in records(D/'p1-prompts.jsonl'))
    check(len({bank[r['id']]['origin'] for r in roster})==len(roster)==385,'unique')
    check(all(bank[r['id']]['origin'] not in blocked for r in roster),'overlap')
    prompts={p['id']:p for p in records(F/'prompts.jsonl')}
    p4.inputs()
    tok=p4.load_tokens()
    status=collections.Counter()
    src=collections.Counter()
    files={}
    pairs=[]
    for item in roster:
        k=item['id']
        q=bank[k]
        check(q['origin'].startswith('webinstruct:') and not BLOCK.search(q['question']),'scope')
        outputs=[]
        for j,a in enumerate([q['answer'],q['rotated']]):
            rid=f'{k}/{j}'
            p=H/'responses'/(hashlib.sha256(rid.encode()).hexdigest()+'.json')
            if not p.is_file():
                status['pending']+=1
                break
            obj=read(p)
            payload=dict(id=rid,messages=[dict(role='system',content=SYS),*prompts[rid]['messages']])
            encoded=json.dumps(make_payload(payload,PHASE),ensure_ascii=False).encode('utf8')
            check(hashlib.sha256(encoded).hexdigest()==obj['input_sha256'] and obj['id']==rid,'payload or identity mismatch')
            check(obj['model'] in SUPPORTED and obj['recipe_sha256']==sha(H/'plan.json'),'source mismatch')
            files[p.name]=sha(p)
            check(not re.search(r'</?(?:think|reasoning)\b',obj['text'],re.I),'unexpected tags')
            if not p4.valid(obj,a) or (j==0 and not 18<=1+len(tok.encode(obj['text'].strip(),add_special_tokens=False))<=220):
                status['rejected']+=1
                break
            outputs.append(obj)
        if len(outputs)==2:
            status['both_correct']+=1
            src[q['subject']]+=1
            pairs.append((k,outputs[0]['text'].strip()))
    out=dict(as_of=time.strftime('%F %T %Z'),coverage=dict(status),sources=dict(src),
             merged=False,training_eligible=False,requires_manual_review=True,
             responses=len(files),checksums=files,plan_sha256=sha(H/'plan.json'))
    name='audit-live.json'
    if (H/'done.json').is_file() and not status['pending']:
        final=read(H/'done.json')
        review=H/'science-glm.review.jsonl'
        check(sha(review)==final['review_sha256'] and final['accepted']==len(pairs),'receipt')
        rr=records(review)
        check([(x['id'],x['completion']) for x in rr]==pairs,'order')
        check(all(not x['training_eligible'] and not x['merged'] and x['requires_manual_review'] for x in rr),'review only')
        out.update(ready_for_review=True,completed_sha256=sha(H/'done.json'))
        check(all(x['teacher']==cfg['model'] and x['id'] not in accepted for x in rr),'teacher or overlap')
        check(len(files)==len(list((H/'responses').glob('*.json'))),'extra replies')
        name='audit-final.json' 
    tmp=H/f'.audit-{os.getpid()}'
    tmp.write_text(json.dumps(out,indent=2)+'\n')
    tmp.replace(H/name)
    print(out['as_of'],dict(status),dict(src),name)
if __name__=='__main__':
    os.umask(0o077)
    audit()
