from inputs import *
import subprocess,time,fcntl
sys.path.insert(0,str(ROOT))
from native_reader_gpu_availability import gpu_uuids,reserve_idle
with (P/'run.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=dict(inventory=sha(P/'inventory.json'),worker=sha(P/'worker.py'),entry=sha(P/'dispatch.py'),diagnostic=True,
        context=4096,original=512,extended=1024,arms=list(arms),panels=['GPQA-Diamond'],questions=198,
        generation='Batch 1, full 32 layers, unmodified prompt, no thinking, BF16. Reuse compliant greedy outputs. Replay locked prefixes token by token and extend only length stops. Record disagreements.',
        choice='At an emitted #### choose the argmax among the four single tokens space+A through space+D, then stop. Reuse valid greedy letter answers. No rescue of length stops.',
        deadline='Extra diagnostic only for length stops. After cap-3 tokens append newline, ####, best of the four letter tokens. No extra generation beyond the cap. Can guess.',
        scoring='Original official scorer. Primary: unconstrained 512 vs 1024, identical questions. Format-only and deadline separate for both caps. Paired comparisons unadjusted.')
    pin(P/'plan.json',plan)
    devices=gpu_uuids(range(8))
    queue=[];live={};bad=[]
    for k in ('four-v2','native-v1','native-v2','four-v1'):
        for n in (0,1):
            path=P/k/str(n)
            if not (path/'done.json').exists():queue.append((k,n))
            else:check(sha(path/'progress.jsonl')==read(path/'done.json')['sha256'],'output hash')
    while queue or live:
        for uuid,(p,lease,log,k,n) in list(live.items()):
            if p.poll() is not None:
                lease.close();log.close();del live[uuid]
                print(time.ctime(),k,n,p.returncode,flush=True)
                if p.returncode or not (P/k/str(n)/'done.json').is_file():bad.append((k,n))
        free=[u for u in devices if u not in live]
        if queue and free:
            z=reserve_idle(free)
            if z:
                uuid,lease=z;k,n=queue.pop(0)
                path=P/k/str(n);path.mkdir(exist_ok=True,parents=True)
                log=(path/'worker.log').open('a')
                env={**os.environ,'CUDA_VISIBLE_DEVICES':uuid,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','_QWEN_NSKIP_EVAL_ISOLATED':'1',
                     'HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false',
                     'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','PYTHONPATH':str(FLA)+':'+str(ROOT)}
                p=subprocess.Popen([sys.executable,'-B','-u',str(P/'worker.py'),k,str(n)],env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(lease.fileno(),))
                live[uuid]=(p,lease,log,k,n)
                print(time.ctime(),k,n,p.pid,uuid,flush=True)
                continue
        time.sleep(2)
    check(not bad,bad)
    print(time.ctime(),'all complete')
