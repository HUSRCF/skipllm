from base import *
from pairs import exact,ci
import multiprocessing as mp
from qwen_v3_priority1_audit import _worker_init,_score_single_item
def main():
    reg=read(REG/'plan.json')
    for name in ['pilot-key.jsonl','pilot-prompts.jsonl']:assert reg['sha256'][name]==sha(REG/name)
    keys=index(rows(REG/'pilot-key.jsonl'))
    p=index(rows(REG/'pilot-prompts.jsonl'))
    test=index(rows(REG/'test-prompts.jsonl'))
    entries={'hard':EXT/'08b/eval-pilot/hardtrunc18-fixed'}
    for mode in ['cot-warmup-online-subval','cot-warmup-online-d30','cot-warmup-online-d31','cot-warmup-online-d32','cot-warmup-full','static18']:
        entries[mode]=END/'eval-pilot'/mode
    result={}
    with mp.Pool(4,initializer=_worker_init) as pool:
        for mode,d in entries.items():
            x=index(rows(d/'raw.jsonl'))
            assert x.keys()==p.keys()==keys.keys() and len(x)==400
            tasks=[(q,'unscored',r['finish_reason'],r.get('text',r.get('completion')),str(keys[q]['answer']),p[q]['messages'][0]['content']) for q,r in x.items()]
            ans={q:status=='answer_verified' for q,status,_,_ in pool.map(_score_single_item,tasks)}
            if mode=='hard':
                h=ans
                depth=18.
                assert sum(h.values())==164
            else:
                turns=sum(len(r['decode_routes']) for r in x.values())
                depth=sum(sum(r['full_depth'] if b else r['short_depth'] for b in r['decode_routes']) for r in x.values())/turns
            b=sum(h[q] and not ans[q] for q in ans)
            c=sum(ans[q] and not h[q] for q in ans)
            slices={ds:[sum(answers[q] for q in p if p[q]['dataset']==ds) for answers in (h,ans)] for ds in ('gsm8k','math','mathqa')}
            result[mode]=dict(source=sha(d/'raw.jsonl'),mean_depth=depth,correct=sum(ans.values()),wins_h=b,losses_h=c,p=exact(b,c),delta_pp=(b-c)*.25,ci=ci(400,b,c),hard_then_comparator=slices)
            print(mode,round(depth,3),sum(ans.values()),b,c,round(exact(b,c),5),slices)
    dump('pilot.json',dict(arms=result,test_id_overlap=len(set(test)&set(p)),n_by_dataset=dict(collections.Counter(r['dataset'] for r in p.values()))))
if __name__=='__main__':main()
