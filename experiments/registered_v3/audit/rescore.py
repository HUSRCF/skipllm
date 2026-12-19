from base import *
import multiprocessing as mp
from qwen_v3_priority1_audit import _worker_init,_score_single_item

def main():
    plan=read(REF/'evaluation-plan.json')
    reg=read(REG/'plan.json')
    assert sha(REG/'plan.json')==plan['registry_plan_sha256']
    for file in ('test-key.jsonl','test-prompts.jsonl'):
        assert sha(REG/file)==plan['test_sha256'][file]==reg['sha256'][file]
    prompts=index(rows(REG/'test-prompts.jsonl'))
    keys=index(rows(REG/'test-key.jsonl'))
    assert len(prompts)==6101 and keys.keys()==prompts.keys()
    evidence=read(REPO/'docs/report/evidence/v3-test-unified.json')['scales']['08b']['arms']
    root={}
    proof={}
    with mp.Pool(8,initializer=_worker_init) as pool:
        for arm,folder in ARMS.items():
            raw=index(rows(folder/'raw.jsonl'))
            assert raw.keys()==prompts.keys()
            allrows=[]
            files={}
            for pos in range(32):
                sd=folder/f'shard-{pos}-of-32'
                rr=rows(sd/'raw.jsonl')
                assert [r['id'] for r in rr]==list(prompts)[pos::32]
                allrows.extend(rr)
                files[str(pos)]=sha(sd/'raw.jsonl')
                if arm!='hard':
                    recipe=read(sd/'decode-recipe.json')
                    assert recipe['max_tokens']==384 and recipe['prompts_sha256']==plan['test_sha256']['test-prompts.jsonl']
                    assert recipe['mode']==folder.name
            assert index(allrows)==raw
            tasks=[]
            data={}
            for q,p in prompts.items():
                r=raw[q]
                text=r['completion'] if arm=='hard' else r['text']
                n=r.get('emitted_tokens',r.get('completion_tokens'))
                if arm=='hard':
                    layers=r['step_layers']
                    assert set(layers)<={18}
                else:
                    layers=[r['full_depth'] if deep else r['short_depth'] for deep in r['decode_routes']]
                assert len(layers)==n-1 and n<=384 and (r['finish_reason']!='length' or n==384)
                prompt=p['messages'][0]['content']
                tasks.append((q,'unscored',r['finish_reason'],text,str(keys[q]['answer']),prompt))
                data[q]=dict(tokens=n,trunc=r['finish_reason']=='length',depthsum=sum(layers),full=sum(x==24 for x in layers))
            scores=pool.map(_score_single_item,tasks,chunksize=24)
            for q,status,tag,pred in scores:
                data[q].update(status=status,tag=tag,pred=pred,ok=status=='answer_verified')
            if arm=='hard':
                old=index(rows(folder/'audit.jsonl'))
                assert all(d['ok']==old[q]['correct'] and str(keys[q]['answer'])==old[q]['gold'] for q,d in data.items())
            n_correct=sum(r['ok'] for r in data.values())
            expected=read(folder/'summary.json')['correct'] if arm=='hard' else evidence[folder.name]['new_correct']
            print(arm,n_correct,expected,collections.Counter(r['tag'] for r in data.values() if r['ok']),flush=True)
            assert n_correct==expected
            root[arm]=data
            proof[arm]=dict(raw=sha(folder/'raw.jsonl'),shards=files,score=n_correct)
    dump('rows.json',root)
    dump('sources.json',dict(outputs=proof,test=plan['test_sha256'],grader=sha(REPO/'qwen_v3_priority1_audit.py')))
if __name__=='__main__':main()
