"""Fixed-prefix GPQA diagnostics. No labels are read by this process."""
from inputs import *
import copy,time,fcntl
import torch,transformers
from qwen_9b_multiskip_eval import load_four_gear,prompt_ids
from qwen_native_skip_eval import load_native_skip_ckpt
from qwen_math_cot_eval import STOP_SET

def job(key,index):
    plan=read(P/'plan.json')
    check(plan['worker']==sha(P/'worker.py') and plan['inventory']==sha(P/'inventory.json'),'recipe')
    inventory=read(P/'inventory.json')
    check(inventory['inputs_sha']==sha(P/'inputs.py') and all(sha(ROOT/f)==v for f,v in inventory['decoder'].items()),'dependencies')
    spec=inventory['arms'][key]
    d=arms[key];fg=key.startswith('four')
    check(spec['plan_sha']==sha(d/'evaluation-plan.json') and spec['raw_sha']==[sha(f) for f in rawfiles(key)],key)
    ev=read(d/'evaluation-plan.json');w=ev['arms'][d.name];ck=Path(w['checkpoint'])
    check([ck.stat().st_mtime_ns,ck.stat().st_size]==spec['stats'] and w['checkpoint_sha256']==spec['checkpoint_sha'],'checkpoint')
    dev=torch.device('cuda:0');torch.cuda.set_device(dev)
    check(torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name(dev),'GPU')
    folder=P/key/str(index);folder.mkdir(exist_ok=True,parents=True)
    lock=(folder/'write.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    pin(folder/'recipe.json',dict(plan=sha(P/'plan.json'),key=key,index=index))
    prompts={x['id']:x for x in roster()};src=raw(key)
    ids=spec['shards'][index]
    file=folder/'progress.jsonl';old=[]
    if file.exists():
        blob=file.read_bytes();n=blob.rfind(b'\n')+1
        if n<len(blob):
            with file.open('r+b') as f:f.truncate(n)
        old=list(rows(file))
    check([x['id'] for x in old]==ids[:len(old)],'resume index')
    tok=transformers.AutoTokenizer.from_pretrained(ev['model'],local_files_only=True)
    letters={tok.encode(' '+c,add_special_tokens=False)[0]:c for c in 'ABCD'}
    check(all(tok.encode(' '+v,add_special_tokens=False)==[k] for k,v in letters.items()) and len(letters)==4,'letter ids')
    allowed=sorted(letters);order=torch.tensor(allowed,dtype=torch.long,device=dev)
    newline,marker=tok.encode('\n####',add_special_tokens=False)
    check(tok.decode([marker])=='####' and tok.decode([newline])=='\n','marker id')
    for r in src.values():
        if legal(r):
            z=r['token_ids']
            check(z[-3]==marker and z[-2] in letters and z[-1] in STOP_SET and z.count(marker)==1,'reused marker')
    if fg:
        model=load_four_gear(ev['model'],w,ev['four_gear_executor'],dev)
    else:
        model,_,arch=load_native_skip_ckpt(ev['model'],ck,dev)
        check(arch=='native32' and model.full_depth==model.short_depth==32 and model.lm_head is not None,'native')
    def step(x,c,pos):
        y,depth,_=model.decode_step(x,c,pos)
        check(depth==32 if fg else bool(depth),'depth')
        return y[0,-1]
    def restrict(logits):
        logits=logits.index_select(0,order).float()
        check(torch.isfinite(logits).all().item(),'choice logits')
        return dict(letter=letters[allowed[int(logits.argmax().item())]],logits={letters[i]:v for i,v in zip(allowed,logits.tolist())})
    def tensor(v):return torch.tensor([[v]],dtype=torch.long,device=dev)
    def run(i):
        prompt=prompt_ids(tok,prompts[i])
        prior=src[i];orig=prior['token_ids'];n=len(prompt)
        check(len(orig)==prior['completion_tokens'] and n+1024<=4096,'length')
        cache=model.make_cache()
        logits=model.prefill_and_first_token(torch.tensor([prompt],dtype=torch.long,device=dev),cache)[0,-1]
        seq=[];marked={};deadline={};diff=[]
        # Replay the locked greedy tokens individually, then generate freely at slots 513-1024.
        # Track any discrepancy between this environment's argmax and the saved prefix.
        for j in range(1024):
            guess=int(logits.argmax().item())
            if j<len(orig):
                tid=orig[j]
                if guess!=tid:diff.append(j)
            else:tid=guess
            seq.append(tid)
            if tid in STOP_SET or j==1023:break
            logits=step(tensor(tid),cache,n+j)
            if tid==marker:
                marked[str(j+1)]=restrict(logits)
            if len(seq) in (509,1021):
                alt=copy.deepcopy(cache)
                step(tensor(newline),alt,n+len(seq))
                last=step(tensor(marker),alt,n+len(seq)+1)
                deadline[str(len(seq)+3)]=restrict(last)
                del alt,last
        check(seq[:len(orig)]==orig,'continuation drift')
        if prior['finish_reason']=='stop':
            check(len(seq)==len(orig) and marked,'non-letter prefix')
        else: check(len(orig)==512 and '512' in deadline,'truncated prefix')
        return dict(id=i,original_tokens=len(orig),prompt_tokens=n,greedy_mismatch_positions=diff,
                    continuation=seq[len(orig):],finish_reason='stop' if seq[-1] in STOP_SET else 'length',
                    marker_decisions=marked,deadline_decisions=deadline)
    start=time.monotonic()
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16),file.open('a',buffering=1) as out:
        for j,i in enumerate(ids[len(old):],len(old)+1):
            rec=run(i)
            out.write(json.dumps(rec,separators=(',',':'))+'\n')
            out.flush();os.fsync(out.fileno())
            print(time.ctime(),j,len(ids),rec['original_tokens'],len(rec['continuation']),len(rec['greedy_mismatch_positions']),flush=True)
    check([r['id'] for r in rows(file)]==ids,'shard IDs')
    pin(folder/'done.json',dict(sha256=sha(file),rows=len(ids),torch=torch.__version__,transformers=transformers.__version__,
        cuda=torch.version.cuda,device=torch.cuda.get_device_name(dev),uuid=os.environ['CUDA_VISIBLE_DEVICES'],
        resumed=len(old),peak_reserved=torch.cuda.max_memory_reserved(dev),seconds=round(time.monotonic()-start,2)))
if __name__=='__main__':job(sys.argv[1],int(sys.argv[2]))
