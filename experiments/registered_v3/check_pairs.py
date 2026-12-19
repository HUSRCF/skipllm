"""CPU test: exercise external grading and paired statistics with a temporary synthetic registry."""
import json, tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch,MagicMock
import qwen_v3_external_baselines_eval as ev

def test():
    with tempfile.TemporaryDirectory() as folder:
        repo=Path(folder)
        ref=repo/'results/qwen35-08b-v3-endgame/eval-pilot'
        for name in ('cot-warmup-online-subval','static18','cot-warmup-full','native24'):
            (ref/name).mkdir(parents=True)
        data=repo/'data'
        data.mkdir()
        out=repo/'candidate'
        shard=out/'shard-0-of-1'
        shard.mkdir(parents=True)
        prompts=[dict(id='example'+str(i),dataset='math',category='algebra',messages=[dict(content='2+2')]) for i in range(8)]
        ev.write_jsonl(data/'pilot-prompts.jsonl',prompts)
        ev.write_jsonl(data/'pilot-key.jsonl',[dict(id=p['id'],answer='4') for p in prompts])
        (data/'plan.json').write_text(json.dumps({'sha256':{p.name:ev.digest(p) for p in data.glob('*.jsonl')}}))
        (data/'stub').write_text('stub')
        (data/'cal.json').write_text(json.dumps(dict(mode='hardtrunc18',family='hardtrunc',policies={'fixed':{}},checkpoint='stub',checkpoint_sha256=ev.digest(data/'stub'),full_depth=18)))
        candidate=[dict(id=p['id'],completion='ok',emitted_tokens=6,step_layers=[18]*5,finish_reason='eos') for p in prompts]
        ev.write_jsonl(shard/'raw.jsonl',candidate[::-1])
        reference=[dict(id=p['id'],text='bad',finish_reason='eos') for p in prompts]
        arg=SimpleNamespace(calibration=data/'cal.json',ckpt=data/'stub',policy='fixed',partition='pilot',registry=data,
                             scale='08b',devices=[0],max_tokens=384,num_shards=1,out=out,model=data)
        proc=MagicMock()
        proc.poll.return_value=0
        with patch.object(ev,'REPO',repo),patch.object(ev,'gpu_uuids',return_value=['fake']),patch.object(ev,'reserve_idle',return_value=('fake',MagicMock())),patch.object(ev.subprocess,'Popen',return_value=proc),patch.object(ev,'load_arm_raw_rows',return_value=reference[::-1]),patch.object(ev.mp,'Pool') as factory:
            factory.return_value.__enter__.return_value.map.side_effect=lambda f,tasks:[(t[0],'answer_verified' if t[3]=='ok' else 'wrong_answer',None,None) for t in tasks]
            ev.dispatch_and_score_panel(arg)
        rec=json.loads((out/'summary.json').read_text())['paired_vs_v3']
        assert len(rec)==4
        for r in rec.values():
            assert r['b_only_wins']==8 and r['a_only_wins']==0 and r['diff_b_minus_a']==1 and r['mcnemar_exact_p']==2/256
        print('PASS candidate minus reference, reverse row order, four controls, exact p')
if __name__=='__main__':test()
