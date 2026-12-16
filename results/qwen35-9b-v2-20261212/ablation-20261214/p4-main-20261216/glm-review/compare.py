"""Offline unblinded discrepancy screening on discarded MCQs, never a source of SFT rows."""
from pathlib import Path
import hashlib,os,json,re,time,sys
from collections import Counter
H=Path(__file__).resolve().parent
D=H.parents[1]/'development'
Q=D/'p4-amd-20261215'
G=D/'p4-glm-amd-20261216'
def get(f):return json.loads(f.read_bytes())
def lines(f):return [json.loads(s) for s in f.open()]
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def check(x,label):
    if not x:raise ValueError(label)
def write(f,data):
    t=f.with_suffix('.tmp')
    t.write_text(data)
    t.replace(f)
def analyze():
    final=(G/'audit-final.json').is_file()
    qreceipt=get(Q/'audit-final.json')
    check(sha(Q/'audit-final.json')==get(G/'plan.json')['parent_audit_sha256']=='e1ff8e2eb861ac30ef3815c6cc263f79650531d7e9a63daf56b7d6db25df887b','parent')
    cfg=get(G/'plan.json')
    check(sha(G/'queue.jsonl')==cfg['queue_sha256'],'roster')
    jobs=lines(G/'queue.jsonl')
    check(len({x['id'] for x in jobs})==385,'size')
    check({x['id'] for x in jobs}.isdisjoint(x['id'] for x in lines(H.parent/'patch-ledger.jsonl')),'training intersection')
    bank={x['id']:x for x in lines(D/'p4/questions.jsonl')}
    if final:
        receipt=get(G/'audit-final.json')
        check(receipt.get('ready_for_review') and receipt['plan_sha256']==sha(G/'plan.json') and receipt['coverage'].get('pending',0)==0,'incomplete')
    def result(root,rid):
        f=root/'responses'/(hashlib.sha256(rid.encode()).hexdigest()+'.json')
        if not f.exists():return None
        x=get(f)
        check(x['id']==rid and x['recipe_sha256']==sha(root/'plan.json'),'identity')
        if root==Q or final:
            check(sha(f)==(qreceipt if root==Q else receipt)['checksums'][f.name],'unsigned')
        check(x['model'] in (cfg['aliases'] if root==G else ['amd/Qwen3.8-Flash-Next']),'teacher')
        text=x['text'].strip()
        if x['reason']!='stop' or text.count('####')!=1:return None
        m=re.fullmatch(r'#### ([ABCD])',text.splitlines()[-1].strip())
        return m[1] if m else None
    C=Counter();review=[];ABC='ABCD'
    for r in jobs:
        k=r['id'];q=bank[k]
        shift=1+int(hashlib.sha256(('3417|patch|'+k).encode()).hexdigest()[:6],16)%3
        check(ABC[(ABC.index(q['answer'])-shift)%4]==q['rotated'],'rotation')
        for j in (0,1):
            a,b=[result(root,k+'/'+str(j)) for root in [Q,G]]
            if not a or not b:continue
            a,b=[ABC[(ABC.index(x)+j*shift)%4] for x in [a,b]]
            C['paired_rotated' if j else 'paired_original']+=1
            if a==b and a!=q['answer']:
                review.append(dict(id=k,source=q['origin'],subject=q['subject'],order='rotated' if j else 'original',
                                   dataset_key=q['answer'],same_nonkey_choice_in_original_order=a,training_eligible=False,
                                   action='review reference, distractors, missing context and both outputs independently'))
    ids={x['id'] for x in review}
    out=dict(status='verified-final' if final else 'provisional',updated=time.strftime('%F %T %Z'),coverage=dict(C),
             pool=385,conflict_questions=len(ids),by_subject=dict(Counter(bank[i]['subject'] for i in ids)),
             training_overlap=0,training_eligible=False,merged=False,definition='Two parseable answers on the same order agree against the key. This is a review flag, not proof of a bad key.',
             qwen_audit_sha256=sha(Q/'audit-final.json'),glm_audit_sha256=sha(G/'audit-final.json') if final else None)
    write(H/'flags.jsonl',''.join(json.dumps(x)+'\n' for x in review))
    write(H/'summary.json',json.dumps(out,indent=2)+'\n')
    print(json.dumps(out),flush=True)
    return final
if __name__=='__main__':
    os.umask(0o077)
    while not analyze() and '--follow' in sys.argv:
        if (G/'exit.code').exists() and not (G/'audit-final.json').is_file():raise SystemExit('GLM final audit not published')
        time.sleep(90)
