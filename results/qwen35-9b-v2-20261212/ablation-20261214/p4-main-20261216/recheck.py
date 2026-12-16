"""Revalidate sealed review inputs. Read question stems only for decontamination."""
from pathlib import Path
import sys,json,hashlib,unicodedata,importlib.util,collections,os,io,re
J=Path(__file__).resolve().parent
D=J.parent/'development'
Z=D/'zh-amd/review-v2';L=D/'p4-rocm-20261215';A=D/'p4-amd-20261215'
sys.path[:0]=[str(D),str(L),str(D/'p4-zh-v2')]
import p4, audit, verify_zh
from audit import sha,read,records
spec=importlib.util.spec_from_file_location('development_builder',D/'prepare.py')
pr=importlib.util.module_from_spec(spec);spec.loader.exec_module(pr)
from find_risks import flag
from teacher_rollouts import digest
from qwen_math_cot_sft import encode_cot_trace,IM_END_ID
from verify_zh import verdict
import torch
def need(t,label):
    if not t:raise ValueError(label)
def normalized(s):return ''.join(unicodedata.normalize('NFKC',s).casefold().split())
def verify():
    plan=read(D/'plan.json')
    p4.inputs()
    for n,h in plan['sha256'].items():need(digest(D/n)==h,n)
    for n,h in read(L/'screened-manifest.json')['files_sha256'].items():need(digest(D/n)==h,n)
    for n,h in read(Z/'manifest.json')['sha256'].items():need(digest(Z/n)==h,n)
    for n,h in read(D/'p4-zh-v2/plan.json')['sha256'].items():need(digest(pr.ROOT/n)==h,n)
    receipt=read(A/'audit-final.json')
    need(sha(A/'audit-final.json')=='e1ff8e2eb861ac30ef3815c6cc263f79650531d7e9a63daf56b7d6db25df887b','qwen audit')
    need(receipt['ready_for_review'] and sha(A/'done.json')==receipt['completed_sha256'] and read(A/'done.json')['review_sha256']==sha(A/'science-amd.review.jsonl'),'AMD')
    files=[J/'zh-rechecked.jsonl',L/'science-mcq.screened.review.jsonl',A/'science-amd.review.jsonl']
    allrows=[]
    for f,count,teacher in zip(files,(2598,1949,376),('amd/Qwen3.8-Flash-Next',str(p4.MODEL),'Qwen3.8-Flash-Next')):
        r=records(f)
        need(len(r)==count and all(t['teacher']==teacher and not t['merged'] and not t['training_eligible'] and t['partition']==t['source_split']=='train' for t in r),f)
        allrows+=r
    keys={x['id']:x for x in records(D/'p4-zh-v2/keys.jsonl')}
    blocked=records(Z/'ape-consensus-block.jsonl')+records(L/'science-holds.jsonl')
    bans={x['source_id'] for x in blocked}
    bans.update(x['origin'] for x in records(D/'p1-prompts.jsonl'))
    badstems={normalized(x['stem']) for x in blocked if x.get('stem')}
    need(len(blocked)==58 and not bans.intersection(r['source_id'] for r in allrows),'exclusion')
    need(len({r['id'] for r in allrows})==len({r['source_id'] for r in allrows})==len(allrows)==4923,'unique IDs')
    print('Verified source identities, P1 and permanent holds',flush=True)
    bank={r['id']:r for r in records(D/'p4/questions.jsonl')}
    prompts={r['id']:r for r in records(D/'p4/prompts.jsonl')}
    ape={r['id']:r for r in records(D/'zh-candidates.jsonl')}
    raw={}
    for n in range(8):
        f=L/'returned'/f'shard-{n}'/'raw.jsonl'
        need(sha(f)==read(D/'p4/rocm-source.json')['shards'][str(n)]['raw_sha256'],'ROCm source')
        raw.update({r['id']:r for r in records(f)})
    for name in ['train-sft-top2.jsonl','subval-300.jsonl']:
        need(digest(pr.S/name)==plan['source_sha256'][name],name)
    train={}
    for x in pr.lines(pr.S/'train-sft-top2.jsonl'):train.setdefault(x['id'],pr.stem(x))
    need(len(train)==125369,'base qids')
    protected=pr.Index([('training',{},list(train.values())),('subval',{},[pr.stem(r) for r in pr.lines(pr.S/'subval-300.jsonl')])])
    pub,sci=pr.load_protected_indexes(pr.PANEL_LOCK)
    excluded=pr.quarantine(pr.ROOT,pr.DATA)[1]
    source=pr.V/'gsm1k-source/gsm1k.arrow'
    need(digest(source)==plan['source_sha256']['public_fingerprint_source'],'publisher')
    gs=[]
    with pr.pa.memory_map(str(source)) as handle:
        t=pr.pa.ipc.open_stream(handle)
        for b in t:gs.extend(b.column(t.schema.get_field_index('question')).to_pylist())
    need(len(gs)==1205,'publisher count')
    need(digest(pr.C/'evalplus-dedup.jsonl')==plan['source_sha256']['code_registry'],'code')
    dev=[]
    for r in records(D/'p1-prompts.jsonl'):
        text=pr.stem(r)
        dev.extend([text,text.split('\nA) ')[0]])
    prot2=pr.Index([('publisher',{},gs),('EvalPlus',{},[r['stem'] for r in records(pr.C/'evalplus-dedup.jsonl')]),('P1',{},dev)])
    print('Loaded original 125369 questions and',list(pub.panels),list(sci.panels),flush=True)
    new=pr.Index([]);pool=[];flags=[];holds=[];seen=set()
    tok=p4.load_tokens()
    for row in allrows:
        k=row['id'];text=row['completion']
        need(normalized(row['stem']) not in badstems,'quarantined')
        need(row['question_weight']==1 and row['sample']==0 and row['kept_for_question']==1,'count')
        if row['dataset']=='zh_math':
            q=keys[k]
            need(q['question']==row['stem'] and q['origin']==row['source_id'],'zh identity')
            need(verdict(dict(reason='stop',text=text),q['answer'],row['stem'])=='pass',k)
            variants=[row['stem']]+([ape[k]['english']] if k in ape else [])
        else:
            need(row['dataset']=='science_mcq','unknown domain')
            q=bank[k]
            need(q['question']==row['stem'] and row['source_id']==q['origin'] and prompts[k+'/0']['messages']==row['messages'],'science identity')
            shift=1+int(p4.rank(k)[:6],16)%3
            need('ABCD'[('ABCD'.index(q['answer'])-shift)%4]==q['rotated'],'wrong rotation')
            for j,answer in enumerate((q['answer'],q['rotated'])):
                rid=f'{k}/{j}'
                if row['teacher'].startswith('/'):
                    r=raw[rid]
                else:
                    f=A/'responses'/(hashlib.sha256(rid.encode()).hexdigest()+'.json')
                    need(sha(f)==receipt['checksums'][f.name],'Qwen response')
                    u=read(f);need(u['model']=='amd/Qwen3.8-Flash-Next' and u['id']==rid,'Qwen-origin')
                    r=dict(text=u['text'],finish_reason=u['reason'])
                need(audit.classify(r,answer)=='ok' and (j or text==r['text'].strip()),'wrong MCQ')
            variants=[q['stem'],q['question']]
            hints=flag(q)
            if any(re.search(r'(?i)\b(?:both|neither|none|all) of (?:these|them|the above)\b',o) for o in q['options']):hints.append('order')
            if re.search(r'(?i)\b(?:no correct (?:choice|answer|option)|none of the (?:provided|given)|does not match any|not among (?:the|these) options|cannot be determined from|without (?:the|a) (?:graph|diagram)|closest (?:option|answer)|misprint|typographical error|no (?:listed|matching) option|problem is (?:ambiguous|incomplete)|insufficient information)\b',text):hints.append('ambiguous')
            if hints:flags.append(dict(id=k,origin=row['source_id'],hints=hints))
        issues=[]
        for s in variants:
            if normalized(s) in seen or pr.canonical_tokens(s) in excluded:issues.append('exact_or_quarantine')
            for name,idx in [('original',protected),('external',sci),('public',pub),('other',prot2),('within_patch',new)]:
                if m:=idx.match(s):issues.append(name+'/'+m[0]+'/'+m[1])
        if issues:
            holds.append(dict(id=k,source_id=row['source_id'],issues=sorted(set(issues))));continue
        for s in variants:pr.add(new,s);seen.add(normalized(s))
        prompt,resp=encode_cot_trace(tok,row['messages'],text)
        need(len(prompt)==row['prompt_tokens'] and len(resp)==row['completion_tokens'],'token count')
        need(len(prompt)+len(resp)<=4097 and resp[-1]==IM_END_ID and not (set(tok.all_special_ids)&set(resp[:-1])),'token boundaries')
        pool.append(dict(id=k,dataset=row['dataset'],category=row['category'],level=None,sample=0,prompt_len=len(prompt),
                         resp_len=len(resp),full_ids=torch.tensor(prompt+resp,dtype=torch.int32)))
    p4.commit(J/'second/review-flags.jsonl',flags);p4.commit(J/'second/dedup-holds.jsonl',holds)
    need(len(pool)+len(holds)==4923,'coverage')
    torch.save(pool,J/'second/patch-candidates.pt')
    pr.seal(J/'second/audit.json',dict(rows=len(pool),quarantine_count=len(holds),review_flags=len(flags),
              preserved_qwen_teachers=dict(collections.Counter(r['teacher'] for r in allrows)),
              policy=pr.Index.POLICY,original_train=len(train),public=list(pub.panels),science=list(sci.panels),
              extended=['P1','GSM1k publisher question fingerprints','EvalPlus','subval','quarantine','prior training','within-patch'],
              sha256={str(p.relative_to(J.parent)):sha(p) for p in [*files,J/'second/patch-candidates.pt',J/'second/dedup-holds.jsonl',J/'second/review-flags.jsonl',Path(__file__)]}))
    print('Remaining',len(pool),'holds',len(holds),'flags',len(flags),flush=True)
if __name__=='__main__':os.umask(0o077);verify()
