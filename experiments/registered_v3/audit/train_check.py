from base import *
import ast,random,re
import numpy as np
import torch
from transformers import AutoTokenizer

def schedule(path):
    tree=ast.parse(path.read_text())
    defs=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name in {'build_replay_schedule','build_epoch_schedule'}]
    assert len(defs)==2
    ns={'np':np,'random':random}
    exec(compile(ast.Module(body=defs,type_ignores=[]),str(path),'exec'),ns)
    return ns

def audit():
    plan=read(REF/'evaluation-plan.json')
    chk=plan['scales']['08b']
    model=Path(chk['model'])
    for name,expected in chk['config_and_tokenizer_sha256'].items():assert sha(model/name)==expected,name
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    assert sha(END/'locked-tau-star-08b.json')==plan['threshold_lock_sha256']['08b']
    meta={}
    for a,p in SFT.items():
        d=read(p/'design.json')
        receipt=read(p/'done.json')
        best=p/'best.pt'
        wanted=chk['arms'][ARMS[a].name]['sha256'] if a!='hard' else read(ARMS[a]/'summary.json')['checkpoint_sha256']
        assert sha(best)==wanted
        obj=torch.load(best,map_location='cpu',weights_only=True,mmap=True)
        assert obj['step']==receipt['best_step']==1966
        assert obj['design']==d
        sd=obj['model']
        periods={}
        for w in sd:
            if not w.endswith('weight') or 'attn' not in w:continue
            subtree,number,kind=w.split('.')[:3]
            if subtree in ('layers','writer','tail','middle') and kind in ('self_attn','linear_attn'):
                periods.setdefault(subtree,{})[int(number)]=kind
        seq=[t for branch in ('layers','writer','middle','tail') for _,t in sorted(periods.get(branch,{}).items())]
        assert len(seq)==(18 if a in ('hard','static') else 24)
        assert all(v.dtype==torch.bfloat16 for v in sd.values() if v.is_floating_point())
        assert d['seed']==3417 and d['epochs']==2 and d['total_steps']==1966 and d['lr_max']==6e-5
        assert d['base_model']==str(model) and d['math_micro_per_step']==4 and d['batch_math']*d['world']==16
        assert receipt['fineweb_supervised_tokens']==8052736 and receipt['math_supervised_tokens']==21119646
        scores={p2.stem:read(p2) for p2 in p.glob('subval-step-*.json')}
        meta[a]={'sha256':wanted,'param_count':sum(w.numel() for w in sd.values()),'attention':' '.join('A' if t=='self_attn' else 'G' for t in seq),'blocks':{k:len(v) for k,v in periods.items()},'warmup':d.get('seam_warmup_steps',0),'dp':d['world'],'subval':scores}
        print(a,meta[a]['param_count'],meta[a]['attention'],meta[a]['blocks'])
        del obj,sd
    data=Path(read(SFT['hard']/'design.json')['sft_data'])
    m=read(data/'sft-data-manifest.json')
    assert sha(data/'sft-data-manifest.json')==read(SFT['hard']/'design.json')['data_manifest_sha256']
    assert all(sha(data/k)==v for k,v in m['sha256'].items())
    assert m['sha256']['math-train-grouped.pt']==plan['training']['math_train_grouped_sha256']
    for a,p in SFT.items():assert read(p/'design.json')['sft_data']==str(data)
    groups=torch.load(data/'math-train-grouped.pt',map_location='cpu',mmap=True,weights_only=False)
    streams=[]
    for src in [REPO/'qwen_math_cot_sft.py',REF/'runtime/qwen_math_cot_sft.py']:
        fn=schedule(src)
        batches=fn['build_epoch_schedule'](groups,2,16,4,3417)
        ex=[(r['id'],r['sample']) for b in batches for r in b]
        n=np.cumsum(np.array([sum(int(r['resp_len']) for r in b) for b in batches]).reshape(-1,4).sum(1))
        replay=fn['build_replay_schedule'](m,1966,4,3417)
        streams.append(dict(exposures=len(ex),unique_ids=len(set(i for i,j in ex)),label_count=int(n[-1]),
            schedule_sha256=hashlib.sha256(json.dumps(ex).encode()).hexdigest(),
            replay_rows=int(replay.size),replay_sha256=hashlib.sha256(replay.astype('<i8').tobytes()).hexdigest()))
        assert len(ex)==1966*64 and n[-1]==21119646
    assert streams[0]==streams[1]
    print('DP4/DP8 reconstructed',streams[0])
    for a in ('dyn','native','static'):
        for r in rows(SFT[a]/'curve.jsonl'):
            assert r['math_supervised_tokens']==n[r['step']-1] and r['fineweb_supervised_tokens']==r['step']*4096
    # Exact prompt overlap only. This does not rule out semantically similar problems.
    def sig(ids):return hashlib.sha256(np.array(ids,dtype='<i8').tobytes()).digest()
    train=set(sig(g[0]['full_ids'][:g[0]['prompt_len']].numpy()) for g in groups)
    test=rows(REG/'test-prompts.jsonl')
    pids={p['id']:tok.apply_chat_template(p['messages'],tokenize=True,return_dict=False,add_generation_prompt=True,enable_thinking=False) for p in test}
    overlap=sum(sig(ids) in train for ids in pids.values())
    print('exact matches',overlap)
    dump('prefill.json',{q:len(ids) for q,ids in pids.items()})
    dump('training.json',dict(checkpoints=meta,matched_schedule=streams[0],exact_training_matches=overlap))
if __name__=='__main__':audit()
