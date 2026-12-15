"""Build a disjoint, unlabeled routing dev panel and two separate training candidate pools."""
from pathlib import Path
import sys,random,json,hashlib,re,unicodedata,os,collections,time,ast,math
import pyarrow as pa,pyarrow.parquet as pq
D=Path(__file__).resolve().parent
V=D.parents[1]
R=V.parent
ROOT=R.parent
sys.path[:0]=[str(ROOT),str(R/'qwen35-v4-source-preflight-20261204')]
from qwen_webinstruct_rollout import DATA, SOURCE,SOURCE_SHA, clean_source, load_protected_indexes,PANEL_LOCK
from qwen_9b_multiskip_eval import read,seal
from qwen_math_cot_v2 import INSTRUCTION,DIAGRAM
from qwen_v3_tonight_three_stage import UnifiedTemplateAwareHoldouts as Index,canonical_tokens_v2
from public_dedup import canonical_tokens,grams,has_anchor,similarity
from post_audit import quarantine
from qwen_math_cot_v3 import stem_digest
import qwen_code_rollout as code
from teacher_rollouts import digest,read_jsonl,write_jsonl
from transformers import AutoTokenizer
S=R/'qwen35-9b-sft-ready-code-final-20261208/split'
C=R/'qwen35-code-rollout/pilot-2000/inputs'
SEED=3417
LIMIT=64
TGT={'science_mcq':1949,'zh_math':2598}
def check(t,s):
    if not t:raise RuntimeError(s)
def keyed(value):return hashlib.sha256(f'{SEED}:dev14:{value}'.encode()).hexdigest()
def lines(p):
    with p.open() as stream:
        for line in stream:yield json.loads(line)
def stem(x):
    return (x.get('stem') or x.get('question') or x.get('student_prompt') or x['messages'][0]['content']).split('\n\nQuestion: ',1)[-1].removesuffix('\nSolution:').strip()
def commit(p,rows):
    if p.exists():
        check(list(lines(p))==rows,'changed file '+str(p))
    else:
        tmp=p.with_suffix('.new')
        write_jsonl(tmp,rows)
        tmp.replace(p)
def add(idx,s):
    t=canonical_tokens_v2(s);i=len(idx.entries)
    idx.entries.append(('new',i,'',t));idx.raw[stem_digest(s)]=i
    if t:idx.normalized[t]=i
    for g in grams(t,13):idx.shingles13.setdefault(g,i)
    for g in grams(t,8):
        if has_anchor(g):idx.anchors8[g].add(i)
def pr(s):print(time.strftime('%H:%M:%S'),s,flush=True)
def prepare():
    plan=read(S/'sft-split-plan.json')
    paths={}
    for name in ('train-sft-top2.jsonl','subval-300.jsonl'):
        check(digest(S/name)==plan['sha256'][name],name)
        paths[name]=plan['sha256'][name]
    check(digest(SOURCE)==SOURCE_SHA,'WebInstruct')
    paths['webinstruct']=SOURCE_SHA
    pr('Loading training index')
    train={}
    for x in lines(S/'train-sft-top2.jsonl'):train.setdefault(x['id'],stem(x))
    check(len(train)==125369,'unique training IDs')
    pool=Index([('train',{},list(train.values())),('subval',{},[stem(r) for r in lines(S/'subval-300.jsonl')])])
    pr('Loading protected registries')
    mathidx,sciidx=load_protected_indexes(PANEL_LOCK)
    _,bad,src=quarantine(ROOT,DATA)
    paths['quarantine']=src
    # Read only the question column from the publisher archive for collision checking.
    # Never use the frozen split in this workflow.
    raw=V/'gsm1k-source/gsm1k.arrow'
    paths['public_fingerprint_source']=digest(raw)
    check(paths['public_fingerprint_source']=='bf7b848f2badbdcb138d6fbc1f246a1902337ce4c00cc079e4f35baf8ed10764','publisher checksum')
    with pa.memory_map(str(raw)) as handle:
        t=pa.ipc.open_stream(handle)
        for batch in t:
            for s in batch.column(t.schema.get_field_index('question')).to_pylist():add(pool,s)
    protected=read_jsonl(C/'evalplus-dedup.jsonl')
    check(len(protected)==542,'code registry')
    paths['code_registry']=digest(C/'evalplus-dedup.jsonl')
    checks=code.Holdouts(protected)
    for r in protected:add(pool,r['stem'])
    new=Index([])
    skipped=collections.Counter()
    def accept(text,*aliases):
        for s in (text,*aliases):
            if canonical_tokens(s) in bad:skipped['quarantine']+=1;return False
            for label,index in [('public',mathidx),('science',sciidx),('training_and_holdouts',pool),('within_new',new)]:
                if m:=index.match(s):
                    skipped[label+'/'+m[0]]+=1;return False
        for s in (text,*aliases):add(new,s)
        return True
    dev=[];mc=[];zh=[]
    tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen3.5-9B',local_files_only=True)
    def prompt(dom,origin,text,cap,subject):
        msg=[dict(role='user',content=text)]
        count=len(code.apply_template(tok,msg))
        check(0<count<=4096-cap,'context')
        return {'id':'mixed-dev:'+keyed(origin)[:24],'domain':dom,'origin':origin,'subject':subject,'messages':msg,'prompt_tokens':count,'cap':cap}
    pr('Selecting dev prompts and MCQ bank')
    sheet=pq.read_table(SOURCE).to_pylist()
    sheet.sort(key=lambda r:keyed(r['id']))
    label=re.compile(r'(?<!\S)\(?([A-Fa-f])[.):](?=\s|[\d$\\])')
    banned=re.compile(r'\b(?:see (?:the )?(?:image|graph)|figure|diagram|graph below|table below|shown (?:below|above)|passage|image|refer to|answer key|solution:|none of these questions|select all|all that apply|multiple answers|gun|bullet|rifle|explosive|weapon|bomb|pathogen|toxin|infectious|viral|virus|bacteria|gene|dna|synthesi[sz]|dose|drug|nuclear|munition|attack|malware|password|exploit|injection)\b|<img|\[asy\]|https?://|####|\uFFFD',re.I)
    mcq='Solve the problem with a short derivation. End with one line that starts with ####, followed only by the choice letter A through D.'
    for cat in ('Physics','Chemistry','Other STEM','Engineering','Computer Science','Mathematics'):
        for r in sheet:
            if r['category']!=cat or r['answer_type']!='Multiple Choice':continue
            key=str(r['answer']).strip().upper()
            s=clean_source(r['question'])
            if key not in list('ABCD') or not 60<=len(s)<=1200 or banned.search(s):continue
            pieces=label.split(s)
            if ''.join(pieces[1::2]).upper()!='ABCD' or len(pieces)!=9 or len(pieces[0].strip())<28:continue
            options=[p.strip() for p in pieces[2::2]];q=pieces[0].strip()
            if not all(options) or len({o.casefold() for o in options})!=4 or re.search(r'\b[Ee][.:)]\s',options[-1]):continue
            question=q+'\n'+'\n'.join(f'{k}) {v}' for k,v in zip('ABCD',options))
            if not accept(q,question):continue
            ident='webinstruct:'+str(r['id'])
            if cat in ('Physics','Chemistry') and sum(x['subject']==cat+'/MCQ' for x in dev)<16:
                dev.append(prompt('science',ident,f'{mcq}\n\nQuestion: {question}\nSolution:',512,cat+'/MCQ'))
            else:
                mc.append({'id':'patch:train:mcq:'+keyed(ident)[:24],'domain':'science_mcq','origin':ident,'subject':cat,
                           'question':question,'answer':key,'stem':q,'options':options})
    for cat,domain,goal in [('Physics','science',16),('Chemistry','science',16),('Mathematics','en_math',64)]:
        for r in sheet:
            if r['category']!=cat or r['answer_type'] not in ('Integer','Float','Fraction','Expression'):continue
            q=clean_source(r['question'])
            if not 85<=len(q)<=650 or banned.search(q) or DIAGRAM.search(q) or label.search(q) or not re.search(r'\d',q):continue
            if not accept(q):continue
            dev.append(prompt(domain,'webinstruct:'+str(r['id']),f'{INSTRUCTION}\n\nQuestion: {q}\nSolution:',512,cat+'/open'))
            if sum(x['subject']==cat+'/open' for x in dev)==goal:break
    mc.sort(key=lambda x:keyed(x['id']))
    pr(['MCQ candidates',len(mc),collections.Counter(r['subject'] for r in mc)])
    codepath=C/'kodcode.parquet'
    paths['kodcode']=digest(codepath)
    check(paths['kodcode']==next(r['sha256'] for r in read(C/'sources.json') if r['local_name']==codepath.name),'KodCode')
    for uid,r,key,refs in code.source_rows('kodcode',[codepath]):
        q=r['stem']
        if r['id'] in train or len(q)>1250 or banned.search(q) or checks.match(q,key) or not accept(q):continue
        if code.check_reference((r,key,refs))!='reference_pass':continue
        text='Write Python 3 using the standard library. Give a short algorithm explanation and one final fenced Python block with the complete runnable solution.\n\n'+q+'\n\nFunction name: '+key['function']
        dev.append(prompt('code',r['id'],text,1024,'KodCode'))
        if sum(x['domain']=='code' for x in dev)==LIMIT:break
    pr(['Dev before Chinese',collections.Counter(r['domain'] for r in dev)])
    check(len(dev)==192,'missing dev source')
    commit(D/'mcq-candidates.jsonl',mc)
    commit(D/'dev-interim.jsonl',dev)
    srcpath=D/'source/ape-train.parquet'
    for _ in range(160):
        if srcpath.exists():break
        time.sleep(10)
    paths['ape_original_train']=digest(srcpath)
    check(paths['ape_original_train']=='09f4fb7a2f86b1eb28750f7c61dbdac739aa21b07550278dae3fa087a687ca5b','Ape')
    import chinese
    zhdata=chinese.build(srcpath,keyed)
    pr(['Valid Chinese bank',len(zhdata)])
    for r in zhdata:
        if not accept(r['question'],r['english']):continue
        if len(dev)<256:
            dev.append(prompt('zh_math',r['origin'],f"{INSTRUCTION}\n\nQuestion: {r['question']}\nSolution:",512,'Ape'))
        else:
            zh.append(r)
        if len(zh)>=5000:break
    pr(['after dedup',len(zh),len(mc)])
    check(len(dev)==256 and len({x['origin'] for x in dev})==256,'P1 counts')
    check(not {x['origin'] for x in dev}.intersection(r['origin'] for r in mc+zh),'P1-P4 cross')
    check(len({r['id'] for r in mc+zh})==len(zh)+len(mc),'P4 ID')
    dev.sort(key=lambda x:keyed(x['id']))
    commit(D/'p1-prompts.jsonl',dev)
    commit(D/'zh-candidates.jsonl',zh)
    files=['mcq-candidates.jsonl','zh-candidates.jsonl','p1-prompts.jsonl','chinese.py','prepare.py']
    seal(D/'plan.json',{'seed':SEED,'p1':dict(collections.Counter(r['domain'] for r in dev)),
        'p1_rule':'Unlabeled full-depth greedy generations, equal token weight per domain, sequential conditional weighted quantiles at fixed joint quotas 0.48, 0.30 and 0.12. Report realized depth. Original math-only lock retained separately.',
        'p4_candidates':{'zh_math':len(zh),'science_mcq':len(mc)},'p4_additive_target':TGT,'merged':False,
        'protected':sorted(mathidx.panels)+sorted(sciidx.panels)+['original 9B train and subval','EvalPlus','public publisher question fingerprints','quarantine'],
        'policy':Index.POLICY,'source_sha256':paths,'exclusions':dict(skipped),'sha256':{n:digest(D/n) for n in files}})
    pr('Prepared P1 and candidate manifests')
if __name__=='__main__':prepare()
