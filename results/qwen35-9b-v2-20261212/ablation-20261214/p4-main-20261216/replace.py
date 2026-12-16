from pathlib import Path
import sys,json
J=Path(__file__).resolve().parent
sys.path.insert(0,str(J.parent/'development/zh-amd/review-v2'))
from stage import *
verify_sources()
s=Source()
guard=Blocklist(quarantine(s.keys))
flagged={r['id'] for r in records(G/'manual-flags.jsonl') if r['category'] in ('reference_conflict','ambiguous_stem')}
old=records(OUT/'zh-aligned.review.jsonl')
remove={t['source_id'] for t in records(J/'dedup-holds.jsonl')}|set(read(J/'manual-holds.json'))
reserve={r['source_id']:r for r in records(Q/'blind-reserve.review.jsonl')}
swaps={'generated:3417:arithmetic_weighted:14':'generated:3417:square_root:77','generated:3417:linear_ratio:60':'generated:3417:logarithm:71','generated:3417:arithmetic_weighted:2':'generated:3417:equivalent:88','ape-original-train:ape210k__00336379':'ape-original-train:ape210k__01023431'}
built=[];ledger=[]
for prev in old:
    if prev['source_id'] not in remove:
        built.append(prev);continue
    r=reserve[swaps[prev['source_id']]]
    i=r['id'];key=s.keys[i];raw=s.answers[i]
    check(not guard.reject(r) and i not in flagged,'quarantine '+i)
    check(r['phase']==raw['phase'] in ('pilot','blind','independent') and raw['reason']=='stop'
          and r['teacher']=='amd/Qwen3.8-Flash-Next' and not raw['private_reasoning']
          and r['completion']==c.tidy(raw)['text'].strip() and s.status[i]['reason']=='pass','not Qwen blind '+i)
    check(r['source_id']==key['origin'] and r['stem']==key['question'] and
          r['category']==prev['category']==key['subject'] and r['messages']==s.prompts[i]['messages'],'identity '+i)
    text,n=compact_formula(r['completion'])
    check(verdict(dict(text=text,reason='stop'),key['answer'],r['stem'])=='pass','verification '+i)
    if i in s.refs:
        ev=a.equations(text.rpartition('\n')[0],s.refs[i])
        check(not ev['mismatches'],'arithmetic conflict '+i)
    variant=prev['prompt_variant']
    prompt=(oe.olympiadbench_prompt({'language':'Chinese','question':r['stem']}) if variant=='eval_instruction' else r['messages'][0]['content'])
    item=dict(r,**training(s.tok,key,prompt,text),prompt_variant=variant,han_count=len(HAN.findall(text)),requires_manual_review=True,training_eligible=False,merged=False)
    check(item['completion_tokens']<=320 and item['partition']=='train' and item['han_count']>=15,'length or split')
    built.append(item)
    ledger.append(dict(replaced=prev['source_id'],source=r['source_id'],phase=r['phase'],receipt=s.status[i]['qwen_sha256']))
check(len(ledger)==4 and len(set(x['completion'] for x in built))==len(built)==2598,'missed replacement')
check(Counter(r['prompt_variant'] for r in built)=={'eval_instruction':1299,'sampling_instruction':1299},'templates')
write(J/'zh-rechecked.jsonl',built,True)
write(J/'replacements.json',ledger)
print(ledger)
