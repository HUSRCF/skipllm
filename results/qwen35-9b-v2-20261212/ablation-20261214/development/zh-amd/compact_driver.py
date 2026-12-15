"""Matched prompt check and compact generation on the same P4 Chinese training questions."""
from pathlib import Path
from collections import Counter
import os,sys,fcntl,json,hashlib,time
import sample as a
from qwen_amd_credentials import read_amd_credential
P=Path(__file__).resolve().parent
O=P/'compact'
S='你是数学解答编辑。只输出紧凑的中文解答。直接写3到5行中文推导，每行说明理由并列出关键等式。正文约60至110个汉字，使用普通数学符号，不用标题、序号、空行、Markdown或展示型公式。保留关键计算，不要复述题目，不要补充第二种解法。末行严格写 #### 后加一个空格和精确数值，分数用 a/b。'
def compact(p):
    return dict(id=p['id'],partition='train',messages=[{'role':'system','content':S},*p['messages']])
def tidy(r):
    return {**r,'text':'\n'.join(line for line in r['text'].splitlines() if line.strip())}
def load_old(prompts):
    data={}
    for p in prompts:
        f=a.location(P/'blind',p)
        if not f.exists():continue
        r=a.read(f)
        assert r['id']==p['id'] and r['recipe_sha256']==a.sha(P/'ready.json') and r['phase']=='blind'
        assert r['input_sha256']==hashlib.sha256(json.dumps(a.payload(p,'blind'),ensure_ascii=False).encode()).hexdigest()
        data[p['id']]=r
    return data
def evaluate(keys,answers,refs,tok,assisted=False,seen=None):
    acc,audit=a.grade(keys,{k:tidy(v) for k,v in answers.items()},refs,tok,assisted,seen)
    for item in audit:item['source_phase']=answers[item['id']]['phase']
    return acc,audit
def resume(token,keys,prompts,refs,tok,pace,old):
    oldids=set(old)
    rows=[p for p in prompts if p['id'] in oldids]
    trial=rows[:16]
    a.check(len(trial)==16,'missing matched prompts')
    plan=dict(parent=a.sha(P/'ready.json'),runner=a.sha(Path(__file__)),system=S,model=a.MODEL,
              pilot=[p['id'] for p in trial],controls=[p['id'] for p in rows],quota_per_source=1299,
              control_sha={p['id']:a.sha(a.location(P/'blind',p)) for p in rows},workers=a.WORKERS,rpm=a.RPM,cap=a.CAP,
              normalization='strip empty lines only, same exact numeric check and constraints for both',
              policy='First 16 old training prompts in fixed order. Use compact instruction when at least 10 pass and no fewer pass than controls. Preserve old valid outputs. Regenerate old rejects only, excluding already repeated pilot items. Hinted solutions kept separately.',
              merged=False)
    a.HOME=O;a.PLAN=O/'plan.json'
    a.write(a.PLAN,plan)
    pilot=a.collect([compact(p) for p in trial],'pilot',token,pace)
    baseline={k:old[k] for k in pilot}
    base_ok,base_audit=evaluate(keys,baseline,refs,tok)
    test_ok,test_audit=evaluate(keys,pilot,refs,tok)
    use=len(test_ok)>=max(10,len(base_ok))
    def stats(data,ok,audit):
        lengths=[len(tok.encode(tidy(x)['text'].strip(),add_special_tokens=False))+1 for x in data.values()]
        return dict(accepted=len(ok),total=len(audit),truncated=sum(x['reason']=='length' for x in data.values()),
                    mean_tokens=round(sum(lengths)/len(lengths),2),states=dict(Counter(r['status'] for r in audit)))
    compare=dict(control=stats(baseline,base_ok,base_audit),compact=stats(pilot,test_ok,test_audit),
             use_compact=use,scope='fixed 16 training prompts, not a benchmark')
    a.write(O/'pilot.json',compare);print(compare,flush=True)
    prior_ok,_=evaluate(keys,old,refs,tok)
    accepted_old={r['id'] for r in prior_ok}
    answers=dict(old)
    for r in test_ok:
        k=r['id']
        if k not in accepted_old:answers[k]=pilot[k]
    remaining=[p for p in prompts if p['id'] not in oldids or (use and p['id'] not in accepted_old and p['id'] not in pilot)]
    a.write(O/'dispatch.json',dict(initial_replies=len(old),primary_left=len(remaining),prior_accepted=len(accepted_old),
         prior_repeated=sum(r['id'] in oldids for r in remaining),pilot_recovered=sum(r['id'] not in accepted_old for r in test_ok)))
    answers.update(a.collect([compact(p) if use else p for p in remaining],'independent',token,pace))
    a.check(set(answers)==set(keys),'blind coverage')
    accepted,audit=evaluate(keys,answers,refs,tok)
    chosen=a.select(accepted)
    chosen_ids={r['id'] for r in chosen}
    a.write(O/'blind-audit.jsonl',audit,True)
    a.write(O/'blind.review.jsonl',chosen,True)
    a.write(O/'blind-reserve.review.jsonl',[r for r in accepted if r['id'] not in chosen_ids],True)
    hints=[]
    for r in audit:
        k=r['id']
        if k not in refs or r['status']=='pass':continue
        hints.append(dict(id=k,partition='train',messages=[dict(role='user',content=a.HINT+'\n\n题目：'+keys[k]['question']+'\n参考算式：'+refs[k]['expression'])]))
    a.write(O/'hint-prompts.jsonl',hints,True)
    counts=Counter(r['category'] for r in chosen)
    report=dict(model=a.MODEL,blind=len(answers),passed=len(accepted),selected=dict(counts),
        shortfall={k:1299-counts[k] for k in ('Ape','school_algebra')},reserve=len(accepted)-len(chosen),
        reasons=dict(Counter(r['status'] for r in audit)),assisted_requests=len(hints),merged=False)
    a.write(O/'first-pass.json',report)
    assisted=a.collect(hints,'expression_assisted',token,pace)
    fixed,audit2=evaluate(keys,assisted,refs,tok,True,{r['completion'] for r in accepted})
    a.write(O/'assisted.review.jsonl',fixed,True)
    a.write(O/'assisted-audit.jsonl',audit2,True)
    a.write(O/'complete.json',dict(**report,assisted_review=len(fixed),unresolved=len(answers)-len(accepted)-len(fixed),
          recipe_sha256=a.sha(a.PLAN),sha256={p.name:a.sha(p) for p in O.glob('*.jsonl')}))
    a.progress('complete',**report,assisted_review=len(fixed))
def main():
    os.umask(0o077)
    with (P/'controller.lock').open('a') as lease:
        fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
        a.check_plan()
        keys,prompts,refs=a.pool()
        a.check(a.read(P/'route.json')['mode']=='amd_primary','not the AMD lane')
        old=load_old(prompts)
        resume(read_amd_credential(),keys,prompts,refs,a.load_tokens(),a.Pace(),old)
if __name__=='__main__':main()
