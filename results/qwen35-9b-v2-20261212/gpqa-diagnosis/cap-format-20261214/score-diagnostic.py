"""Offline audit. No prompt, answer key or generation text is exported to the report."""
from inputs import *
from collections import Counter
import csv,signal,statistics as stat
import numpy as np
from scipy.stats import binomtest
sys.path[:0]=[str(FLA),str(ROOT)]
from transformers import AutoTokenizer
from qwen_9b_multiskip_eval import load_module,prompt_ids
from qwen_math_cot_eval import STOP_SET
from qwen_math_cot_v2 import sanitize_inline_breaks
scorer=load_module('science_scorer',BASE/'score.py')
def timeout(*_):raise TimeoutError
signal.signal(signal.SIGALRM,timeout)
plan=read(P/'plan.json')
inventory=read(P/'inventory.json')
check(sha(P/'worker.py')==plan['worker'] and sha(P/'inventory.json')==plan['inventory'],'plan mismatch')
check(sha(BASE/'score.py')==inventory['scorer'] and sha(P/'inputs.py')==inventory['inputs_sha'],'code mismatch')
panel=BASE/'panels/science'
check(sha(panel/'plan.json')==inventory['source'],'original registry')
for fn,h in read(panel/'plan.json')['sha256'].items():check(sha(panel/fn)==h,fn)
keys={x['id']:x for x in rows(panel/'test-key.jsonl') if x['panel']=='GPQA-Diamond'}
prompts={x['id']:x for x in roster()}
with (D/'questions.csv').open() as f: lengths={x['id']:int(x['prompt_tokens']) for x in csv.DictReader(f)}
check(len(keys)==198 and keys.keys()==prompts.keys()==lengths.keys(),'science IDs')
tok=AutoTokenizer.from_pretrained(ROOT/'models/Qwen3.5-9B',local_files_only=True)
codes={c:tok.encode(' '+c,add_special_tokens=False)[0] for c in 'ABCD'}
newline,marker=tok.encode('\n####',add_special_tokens=False)
def decode(z):return sanitize_inline_breaks(tok.decode(z,skip_special_tokens=False))
for i in keys:check(len(prompt_ids(tok,prompts[i]))==lengths[i] and lengths[i]+1024<=4096,'length')
def pick(decision):
    logits=decision['logits']
    require=max('ABCD',key=lambda c:(logits[c],-codes[c]))
    check(decision['letter']==require,'letter')
    return require
def grade(i,ev,text,finish):
    return scorer.answer_outcome({'text':text,'finish_reason':finish},keys[i],prompts[i],ev)['status']
def outcomes(i,ev,z,extra,cap):
    stop=z[-1] in STOP_SET
    check(len(z)<=cap and (stop or len(z)==cap) and STOP_SET.isdisjoint(z[:-1]),'stop')
    body=z[:-1] if stop else z
    text=decode(body)
    outcome=grade(i,ev,text,'stop' if stop else 'length')
    ok=outcome=='correct'
    letter=bool(stop and legal(dict(finish_reason='stop',text=text)))
    cls='length' if not stop else 'correct' if ok else 'wrong_letter' if letter else 'non_letter'
    constrained=forced=ok
    literal=False
    actual_marker=False
    if stop and not letter:
        marks=[int(k) for k in extra['marker_decisions'] if int(k)<len(z)]
        if marks:
            m=marks[-1]
            check(z[m-1]==marker,'expected marker')
            value=pick(extra['marker_decisions'][str(m)])
            answer=decode(z[:m]+[codes[value]])
            constrained=grade(i,ev,answer,'stop')=='correct'
            actual_marker=True
        forced=constrained
        opts=re.split(r'^([A-D])\) ',prompts[i]['messages'][0]['content'].removesuffix('\nSolution:'),flags=re.M)
        m=re.fullmatch(r'####[ \t]+([^\n]+)',text.strip().splitlines()[-1].strip())
        hits=[c for c,s in zip(opts[1::2],opts[2::2],strict=True) if m and s.strip()==m[1].strip()]
        literal=hits==[keys[i]['answer']]
    if not stop:
        letter_at_cap=pick(extra['deadline_decisions'][str(cap)])
        final=z[:cap-3]+[newline,marker,codes[letter_at_cap]]
        check(len(final)==cap,'deadline')
        forced=grade(i,ev,decode(final),'stop')=='correct'
    return {'n':len(z),'state':cls,'official':int(ok),'letter':int(constrained),'deadline':int(forced),
            'literal':int(literal),'marker_forced':int(actual_marker),'grade':outcome}
def load_arm(k,partial):
    d=arms[k];inv=inventory['arms'][k]
    check(sha(d/'evaluation-plan.json')==inv['plan_sha'] and [sha(f) for f in rawfiles(k)]==inv['raw_sha'],'source')
    ev=read(d/'evaluation-plan.json');aud=d/'decode/science'/d.name/'audit.jsonl'
    check(sha(aud)==inv['audit_sha'],'audit file')
    ref={x['id']:x for x in rows(aud) if x['id'] in keys}
    check(ref.keys()==keys.keys(),'reference coverage')
    pending={}
    receipts=[]
    for j,ids in enumerate(inv['shards']):
        folder=P/k/str(j)
        check(read(folder/'recipe.json')==dict(plan=sha(P/'plan.json'),key=k,index=j),'shard plan')
        path=folder/'progress.jsonl'
        if not partial:
            meta=read(folder/'done.json')
            check(meta['sha256']==sha(path) and meta['rows']==len(ids),'shard receipt')
            receipts.append(meta)
        data=[json.loads(l) for l in path.read_bytes().splitlines(keepends=True) if l.endswith(b'\n')]
        check([r['id'] for r in data]==(ids[:len(data)] if partial else ids),'shard coverage')
        pending.update({r['id']:r for r in data})
    result={}
    for i,r in raw(k).items():
        t=r['token_ids']
        if legal(r):
            check(i not in pending and t[-3]==marker and t[-2] in codes.values() and t[-1] in STOP_SET,'greedy')
            extra={'continuation':[],'greedy_mismatch_positions':[]}
        else:
            if partial and i not in pending: continue
            extra=pending[i]
            check(extra['original_tokens']==len(t) and extra['prompt_tokens']==lengths[i],'prefix')
            check((r['finish_reason']=='length' and len(t)==512 and len(extra['continuation'])>0) or
                  (r['finish_reason']=='stop' and not extra['continuation']),'continuation')
            check(extra['finish_reason']==('stop' if (t+extra['continuation'])[-1] in STOP_SET else 'length'),'new stop')
        check(decode(t[:-1] if t[-1] in STOP_SET else t)==r['text'],'original text')
        a=outcomes(i,ev,t,extra,512)
        check(a['grade']==ref[i]['status'] and (a['state']=='length')==ref[i]['truncated'],'original scoring')
        b=outcomes(i,ev,t+extra['continuation'],extra,1024)
        if a['state']!='length':check(a==b,'completed changed')
        result[i]={'512':a,'1024':b,'mismatch':len(extra['greedy_mismatch_positions'])}
    return result,receipts
def ci(delta):
    x,n=np.unique(delta,return_counts=True)
    b=np.random.default_rng(3417).multinomial(len(delta),n/len(delta),size=50000) @ x
    return np.percentile(100*b/len(delta),[2.5,97.5]).tolist()
def paired(a,b):
    d=[x-y for x,y in zip(b,a,strict=True)]
    g=d.count(1);l=d.count(-1)
    return {'n':len(d),'from':sum(a),'to':sum(b),'gain':g,'loss':l,'delta':sum(d),
            'delta_pp':100*sum(d)/len(d),'ci95_pp':ci(d),'p':binomtest(g,g+l).pvalue if g+l else 1.0}
def results(data,ids):
    out={'n':len(ids),'arms':{},'paired':{},'change_difference':{}}
    def hits(k,cap,mode):return [data[k][i][cap][mode] for i in ids]
    for k,values in data.items():
        a=out['arms'][k]={}
        source=[i for i in ids if values[i]['512']['state']=='length']
        for cap in ('512','1024'):
            z=[values[i][cap] for i in ids]
            wrong=[x for x in z if x['state']=='non_letter']
            a[cap]={'counts':dict(Counter(x['state'] for x in z)),
                'mean_completion_tokens':stat.mean(x['n'] for x in z),'median_completion_tokens':stat.median(x['n'] for x in z),
                'scores':{mode:sum(hits(k,cap,mode)) for mode in ('official','letter','deadline')},
                'non_letter':len(wrong),'non_letter_with_marker':sum(x['marker_forced'] for x in wrong),
                'correct_option_text':sum(x['literal'] for x in wrong),
                'literal_and_letter_correct':sum(x['literal']*x['letter'] for x in wrong),
                'format_effect':paired(hits(k,cap,'official'),hits(k,cap,'letter')),
                'deadline_effect_on_top_of_format':paired(hits(k,cap,'letter'),hits(k,cap,'deadline'))}
        a['recoveries']={m:sum(values[i]['1024'][m] for i in source) for m in ('official','letter','deadline')}
        a['newly_ended']=sum(values[i]['1024']['state']!='length' for i in source)
        a['extra_tokens']=sum(values[i]['1024']['n']-512 for i in source)
        a['extension']=paired(hits(k,'512','official'),hits(k,'1024','official'))
        a['changed_prefix_rows']=sum(values[i]['mismatch']>0 for i in ids)
        a['total_argmax_mismatches']=sum(values[i]['mismatch'] for i in ids)
    for cap in ('512','1024'):
        for m in ('official','letter','deadline'):
            label=cap+'_'+m
            comparisons=out['paired'][label]={}
            for a,b in [('four-v1','four-v2'),('native-v1','native-v2'),('native-v2','four-v2')]:
                comparisons[a+'__'+b]=paired(hits(a,cap,m),hits(b,cap,m))
            delta=[data['four-v2'][i][cap][m]-data['four-v1'][i][cap][m]-
                   data['native-v2'][i][cap][m]+data['native-v1'][i][cap][m] for i in ids]
            out['change_difference'][label]={'delta':sum(delta),'ci95_pp':ci(delta),'delta_pp':100*sum(delta)/len(ids)}
    return out
if __name__=='__main__':
    partial='--check-only' in sys.argv
    allrows={};receipts={}
    for k in arms:
        allrows[k],receipts[k]=load_arm(k,partial)
        print(k,'checks passed',len(allrows[k]),'prefix disagreements',sum(bool(v['mismatch']) for v in allrows[k].values()))
    if partial:sys.exit(0)
    ids=sorted(keys)
    check(all(x.keys()==keys.keys() for x in allrows.values()),'coverage')
    out={'plan_sha256':sha(P/'plan.json'),'script_sha256':sha(Path(__file__)),'receipts':receipts,
         'methods':'Paired by ID, exact two-sided McNemar and 50000 question bootstrap, seed 3417. Diagnostic only. No multiplicity adjustment.',
         'all':results(allrows,ids),'short':results(allrows,[i for i in ids if lengths[i]<=218]),
         'long':results(allrows,[i for i in ids if lengths[i]>218])}
    write(P/'summary.json',out)
    columns=['arm','id','prompt_tokens','prefix_disagreements']
    for c in ('512','1024'):
        columns.extend(c+'_'+v for v in ['state','n','official','letter','deadline','literal','marker_forced'])
    with (P/'items.csv.tmp').open('w') as f:
        w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
        for k,a in allrows.items():
            for i in ids:
                x=dict(arm=k,id=i,prompt_tokens=lengths[i],prefix_disagreements=a[i]['mismatch'])
                for c in ('512','1024'):
                    x.update({c+'_'+v:t for v,t in a[i][c].items() if c+'_'+v in columns})
                w.writerow(x)
    (P/'items.csv.tmp').replace(P/'items.csv')
    for k,r in out['all']['arms'].items():
        print(k,r['512']['scores'],r['1024']['scores'],r['1024']['counts'])
