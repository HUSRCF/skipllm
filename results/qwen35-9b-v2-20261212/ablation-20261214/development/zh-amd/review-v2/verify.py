"""Offline receipt and mutation checks on the isolated P4 review package."""
import re, os, json
from collections import Counter,defaultdict
from stage import OUT, P, Q, G, a, c, check, sha, read, records, write, h, Blocklist, verify_sources, compact_formula
from verify_zh import verdict

def main():
    verify_sources()
    m=read(OUT/'manifest.json')
    for base,entries in ((OUT,m['sha256']),(a.ROOT,m['inputs'])):
        for n,d in entries.items():check(sha(base/n)==d,'changed '+n)
    old=list(records(Q/'blind.review.jsonl'))
    view=list(records(OUT/'zh-aligned.review.jsonl'))
    audit=list(records(OUT/'transform-audit.jsonl'))
    keys={r['id']:r for r in records(a.Z/'keys.jsonl')}
    excluded=list(records(OUT/'ape-consensus-block.jsonl'))
    bad={r['id'] for r in records(G/'paired-review.jsonl') if r['review_bucket']=='both_disagree_same_value_check_key'}
    check(bad=={r['id'] for r in excluded} and len(bad)==52,'consensus block')
    block=Blocklist(excluded)
    for r in excluded:
        for k,v in [('id',r['id']),('source_id',r['source_id']),('stem','  '+r['stem'].replace('，',', ')+'\n')]:
            bogus=dict(id='changed',source_id='changed',stem='changed')
            bogus[k]=v
            check(block.reject(bogus),'blocklist bypass '+k)
    for text in ('題幹\n$$x=1$', '數量 $$x=1$$', '$$x=1$$\n#### 1'):
        try:compact_formula(text)
        except ValueError:continue
        raise RuntimeError('malformed display was accepted')
    prefixes={'sampling_instruction':a.QUERY,'eval_instruction':'請簡要推導，最後另起一行，以 #### 開頭並寫出最終答案。\n\nQuestion: '}
    check(len(old)==len(view)==len(audit)==2598 and len({r['id'] for r in view})==2598,'size')
    check(not m['training_eligible'] and not m['merged'] and m['requires_manual_review'],'approval')
    check(Counter(r['prompt_variant'] for r in view)==dict.fromkeys(prefixes,1299),'prompt quotas')
    dev={r['origin'] for r in records(a.D/'p1-prompts.jsonl')}
    tok=a.load_tokens()
    counter=defaultdict(Counter)
    both=0
    for o,n,b in zip(old,view,audit):
        i=n['id']
        check(i==o['id']==b['id'] and n['source_id']==keys[i]['origin']==o['source_id'] and n['stem']==o['stem']==keys[i]['question'],'pairing')
        check(n['source_id'] not in dev and not block.reject(n) and n['partition']==n['source_split']=='train','cross-split')
        check(n['teacher']==o['teacher']=='amd/Qwen3.8-Flash-Next' and n['phase'] in ('independent','pilot','blind'),'teacher')
        check(not n['merged'] and not n['training_eligible'] and n['requires_manual_review'],'review')
        check(n['messages']==[dict(role='user',content=prefixes[n['prompt_variant']]+n['stem'])],'actual template')
        counter[n['source_topic']][n['prompt_variant']]+=1
        t=n['completion'];prev=o['completion']
        check(b['before']==h(prev) and b['after']==h(t) and t.splitlines()[-1]==prev.splitlines()[-1],'change record')
        formulas=lambda s:[x.strip() for x in re.findall(r'\$([^\n$]+)\$',s)]
        check(formulas(prev.replace('$$','$'))==formulas(t) and '$$' not in t,'formula payload')
        check(''.join(prev.replace('$$','$').split())==''.join(t.split()),'changed solution')
        check(prev.count('$$')==2*b['display_count'] and (prev==t)==(not b['display_count']),'edit scope')
        check(verdict({'text':t,'reason':'stop'},keys[i]['answer'],n['stem'])=='pass','answer')
        p=tok.apply_chat_template(n['messages'],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        prompt=len(tok.encode(p,add_special_tokens=False))
        answer=len(tok.encode(t+'<|im_end|>',add_special_tokens=False))
        check((prompt,answer)==(n['prompt_tokens'],n['completion_tokens']) and prompt+answer<=4096,'token counts')
        both+=prompt+answer
    check(all(abs(x['sampling_instruction']-x['eval_instruction'])<=1 for x in counter.values()),'topic mix')
    result=dict(rows=len(view),exact_answers_checked=len(view),formula_pairs=sum(x['display_count'] for x in audit),
                max_template_imbalance_per_topic=1,review_only=True,training_eligible=False,merged=False,
                block_tests=3*len(bad),duplicate_ids=0,dev_hits=0,total_tokens=both,
                manifest_sha256=sha(OUT/'manifest.json'),validator_sha256=sha(OUT/'verify.py'))
    write(OUT/'verified.json',result)
    print(json.dumps(result))
if __name__=='__main__':
    os.umask(0o077)
    main()
