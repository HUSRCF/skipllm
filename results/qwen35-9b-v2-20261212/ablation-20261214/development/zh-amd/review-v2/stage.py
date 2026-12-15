"""Build a separate Chinese review bundle. Never modify training splits, sampling receipts or evaluation data."""
from pathlib import Path
import hashlib, sys, os, re, unicodedata, json
from collections import defaultdict, Counter
from fractions import Fraction

OUT = Path(__file__).resolve().parent
P = OUT.parent
G = P / 'glm-review'
Q = P / 'compact'
sys.path[:0] = [str(P), str(G)]
from source import Source, c, a
from reference import check, sha, read, records, write
from verify_zh import HAN, verdict
from p4 import training
OP = a.ROOT / 'results/qwen35-4b-v4-scalemax-20261205/olympiadbench_eval.py'
sys.path.insert(0, str(OP.parent))
import olympiadbench_eval as oe

PINS = {
    Q/'complete.json': '3a0b8c2316b2779e62d33a80dfeed1824b88353d5cdd5defa44a2436451c3769',
    G/'summary.json': '974c3ab40d2c30ddcbc5750b2b30ff345c71da741f237e188c218131e7b9cca2',
    G/'manual-flags.jsonl': 'f683b12cd99e7eb8f0eeee168ed8d3b31606c857c66213b6d3023deec2e08ae9',
}
def h(s):
    return hashlib.sha256(s.encode()).hexdigest()

def stem_key(text):
    return h(''.join(unicodedata.normalize('NFKC', text).casefold().split()))

def verify_sources():
    check(Path(oe.__file__).resolve()==OP.resolve(), 'template source')
    for f,expected in PINS.items():
        check(sha(f)==expected, str(f))
    for folder,receipt in ((G, 'summary.json'),(Q,'complete.json')):
        cfg=read(folder/receipt)
        check(cfg['merged'] is False,'not isolated')
        for name,expected in cfg['sha256'].items():
            check(sha(folder/name)==expected, name)
    check(sha(Q/'plan.json')==read(Q/'complete.json')['recipe_sha256'],'Qwen recipe')
    check(read(G/'summary.json')['status']=='complete','GLM incomplete')
    check(sha(G/'source.py')==read(G/'batch-plan.json')['recipe_sha256']['source.py'],'helper')

def quarantine(keys):
    result=[]
    for pair in records(G/'paired-review.jsonl'):
        i=pair['id']
        x=keys[i]
        left,right=pair['qwen'],pair['glm']
        if not (left['numeric']==right['numeric']=='different' and left['number']==right['number']):
            continue
        check(pair['question']==x['question'] and x['subject']=='Ape' and
              pair['reference']==x['answer'] and Fraction(left['number'])!=Fraction(x['answer']),'conflict')
        result.append(dict(id=i,source_id=x['origin'],stem_sha256=stem_key(x['question']),stem=x['question'],
                           source_answer=x['answer'],common_prediction=left['number'],reason='consensus_conflict',
                           training_eligible=False,expires=False))
    check(len(result)==len(set(r['id'] for r in result))==52,'incomplete blocklist')
    return sorted(result,key=lambda r:r['id'])

class Blocklist:
    def __init__(self,block):
        self.ids={r['id'] for r in block}
        self.sources={r['source_id'] for r in block}
        self.stems={r['stem_sha256'] for r in block}
    def reject(self,r):
        return (r['id'] in self.ids or r['source_id'] in self.sources or stem_key(r['stem']) in self.stems)

def compact_formula(text):
    lines=[]
    expressions=[]
    for line in text.split('\n'):
        if '$$' not in line:
            lines.append(line)
            continue
        m=re.fullmatch(r'\s*\$\$([^$]+)\$\$\s*',line)
        check(m and lines and lines[-1].strip(),'unexpected display syntax')
        expr=m.group(1).strip()
        check(expr and r'\\' not in expr,'multiline environment')
        expressions.append(expr)
        prefix=lines[-1].rstrip()
        lines[-1]=prefix+(' ' if prefix.endswith('$') else '')+'$'+expr+'$'
    out='\n'.join(lines)
    check('$$' not in out and out.splitlines()[-1]==text.splitlines()[-1],'display or final line')
    check(re.sub(r'[\s$]','',text)==re.sub(r'[\s$]','',out),'changed text')
    check(text.count('$')-out.count('$')==2*len(expressions),'delimiter count')
    return out,len(expressions)

def assign(rows):
    # Balance each algebra topic up to one question. Reverse the odd-topic surplus between categories.
    rank=lambda s:h('3417|zh-format-v2|'+s)
    by_topic=defaultdict(list)
    for r in rows:
        by_topic[r['source_topic']].append(r['id'])
    compact=set()
    for cat,goal in [('Ape',649),('school_algebra',650)]:
        topics={k:sorted(v,key=rank) for k,v in by_topic.items() if (k=='Ape')==(cat=='Ape')}
        odds=sorted((k for k,v in topics.items() if len(v)%2),key=rank)
        take=goal-sum(len(v)//2 for v in topics.values())
        check(0<=take<=len(odds),'template split')
        for k,v in topics.items():
            compact.update(v[:len(v)//2+int(k in odds[:take])])
    check(len(compact)==1299,'50/50')
    return compact

def build():
    verify_sources()
    s=Source()
    check(len(s.keys)==len(s.answers)==4479,'parent coverage')
    blocked=quarantine(s.keys)
    guard=Blocklist(blocked)
    flagged={r['id'] for r in records(G/'manual-flags.jsonl') if r['category'] in ('reference_conflict','ambiguous_stem')}
    rows=list(records(Q/'blind.review.jsonl'))
    check(len(rows)==2598 and Counter(r['category'] for r in rows)=={'Ape':1299,'school_algebra':1299},'counts')
    check(all(len(set(r[k] for r in rows))==2598 for k in ['id','source_id','stem','completion']),'duplicate')
    compact=assign(rows)
    built=[]
    ledger=[]
    for r in rows:
        i=r['id']
        key=s.keys[i]
        raw=s.answers[i]
        check(not guard.reject(r) and i not in flagged,'quarantine '+i)
        check(r['phase']==raw['phase'] in ('pilot','blind','independent') and raw['reason']=='stop'
              and r['teacher']=='amd/Qwen3.8-Flash-Next' and not raw['private_reasoning']
              and r['completion']==c.tidy(raw)['text'].strip() and s.status[i]['reason']=='pass','not Qwen blind '+i)
        check(r['source_id']==key['origin'] and r['stem']==key['question'] and
              r['category']==key['subject'] and r['messages']==s.prompts[i]['messages'],'identity '+i)
        text,n=compact_formula(r['completion'])
        check(verdict(dict(text=text,reason='stop'),key['answer'],r['stem'])=='pass','verification '+i)
        if i in s.refs:
            ev=a.equations(text.rpartition('\n')[0],s.refs[i])
            check(not ev['mismatches'],'arithmetic conflict '+i)
        prompt=(oe.olympiadbench_prompt({'language':'Chinese','question':r['stem']})
                if i in compact else r['messages'][0]['content'])
        check(prompt.endswith(r['stem']),'changed stem')
        variant='eval_instruction' if i in compact else 'sampling_instruction'
        item=dict(r,**training(s.tok,key,prompt,text),prompt_variant=variant,
                  han_count=len(HAN.findall(text)),requires_manual_review=True,training_eligible=False,merged=False)
        check(item['completion_tokens']<=320 and item['partition']=='train','length or split')
        built.append(item)
        ledger.append(dict(id=i,variant=variant,display_count=n,source_phase=r['phase'],
                           raw_receipt_sha256=s.status[i]['qwen_sha256'],before=h(r['completion']),after=h(text)))
    check(len(set(x['completion'] for x in built))==2598,'duplicate after conversion')
    check(sum(bool(x['display_count']) for x in ledger)==22 and sum(x['display_count'] for x in ledger)==103,'display inventory')
    files={'ape-consensus-block.jsonl':blocked,'zh-aligned.review.jsonl':built,'transform-audit.jsonl':ledger}
    for name,data in files.items():write(OUT/name,data,True)
    counts=lambda records,field:sum(r[field] for r in records)
    tracked=[*PINS,OP,Path(__file__).resolve(),G/'source.py',Q/'blind.review.jsonl',G/'paired-review.jsonl',
             a.Z/'plan.json',a.PLAN,Q/'plan.json',a.ROOT/'qwen_math_cot_v2.py']
    plan=dict(merged=False,training_eligible=False,requires_manual_review=True,teacher=built[0]['teacher'],
              rows=len(built),unique_origins=len(set(x['source_id'] for x in built)),
              by_category={k:dict(Counter(r['prompt_variant'] for r in built if r['category']==k))
                           for k in ['Ape','school_algebra']},
              variants=dict(Counter(r['prompt_variant'] for r in built)),sampling_prefix=a.QUERY,
              eval_prefix=oe.olympiadbench_prompt({'language':'Chinese','question':''}),
              prompts_rewritten_after_generation=True,display_questions=22,display_formulas=103,
              tokens={k:dict(before=counts(rows,k),after=counts(built,k)) for k in ('completion_tokens','prompt_tokens')},
              max_tokens=max(r['prompt_tokens']+r['completion_tokens'] for r in built),
              blocked_consensus=len(blocked),blocked_hits=sum(guard.reject(r) for r in built),manual_holds_checked=len(flagged),
              inputs={str(f.relative_to(a.ROOT)):sha(f) for f in tracked},sha256={name:sha(OUT/name) for name in files})
    write(OUT/'manifest.json',plan)
    print(json.dumps({k:v for k,v in plan.items() if k not in ('inputs','sha256','sampling_prefix','eval_prefix')},ensure_ascii=False))
if __name__=='__main__':
    os.umask(0o077)
    build()
