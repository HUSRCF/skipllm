"""Post-hoc, fixed-weight routing ablation. No official result is updated."""
import sys,os,json,fcntl,time,subprocess
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
V=D.parent
ROOT=V.parents[1]
P=D/'bell-quota'
sys.path.insert(0,str(ROOT))
from qwen_9b_multiskip_eval import load_module,read,seal
from teacher_rollouts import digest,read_jsonl
from native_reader_gpu_availability import reserve_idle,gpu_uuids
base=load_module('v2_math_driver',V/'supplement.py')
N=24
Q=[.62,.36,.09]
def check(v,s):
    if not v:raise RuntimeError(s)
def prepare():
    old=V/'evaluation-v2/arms/four-gear-online/evaluation-plan.json'
    prior=read(old)
    weights=prior['arms']['four-gear-online']
    lock=read(V/'depth-training-ema.json')['official_lock']
    executor=prior['four_gear_executor']
    for key in ('checkpoint','checkpoint_sha256','thresholds','checkpoint_step'):
        check(weights[key]==lock[key],key)
    f=Path(weights['checkpoint'])
    check(digest(f)==weights['checkpoint_sha256'],'checkpoint hash')
    check(executor['sha256']==digest(Path(executor['path'])),'executor')
    check(digest(ROOT/'qwen_9b_multiskip_eval.py')==prior['four_gear_evaluator_sha256'],'loader')
    for k,file in [('tokenizer_sha256','tokenizer.json'),('chat_template_sha256','chat_template.jinja'),('model_config_sha256','config.json')]:
        check(prior[k]==digest(Path(prior['model'])/file),k)
    cal=V/'calibration/math-subval-300.pt'
    check(digest(cal)==lock['subval_tokenized_sha256'],'calibration')
    registry=prior['groups']['math-primary']
    check(registry['cap']==base.CAP==512 and registry['questions']==4337 and
          digest(base.REG/'plan.json')==registry['registry_sha256'],'panel')
    for name,h in read(base.REG/'plan.json')['sha256'].items():
        check(digest(base.REG/name)==h,'panel '+name)
    check(abs(sum(Q)-1.07)<1.e-8,'depth budget')
    spec=dict(scale='9b',model=prior['model'],checkpoint=str(f),checkpoint_sha256=weights['checkpoint_sha256'],
              checkpoint_step=3916,executor=executor,calibration=str(cal),calibration_sha256=lock['subval_tokenized_sha256'],
              baseline_thresholds=weights['thresholds'],baseline_plan=digest(old),panel_sha256=registry['registry_sha256'],
              evaluator_sha256=digest(V/'supplement.py'),scorer_sha256=digest(base.BASE/'score.py'),script_sha256=digest(Path(__file__)),
              dtype='bfloat16',cap=512,setting='bell-quota',shards=N,quotas=Q,expected_exit_shares=[.38,.26,.27,.09],
              note='Post-hoc. A fixed exploratory policy targets 24.28 layers on math development data. The comparison with 25.72 layers uses observed depths. Report observed aggregate depth on all 4337, no adjustment.')
    seal(P/'inputs.json',spec)
def setup():
    x=read(P/'inputs.json')
    check(x['script_sha256']==digest(Path(__file__)) and x['evaluator_sha256']==digest(V/'supplement.py') and
          x['scorer_sha256']==digest(base.BASE/'score.py'),'implementation')
    check(digest(base.REG/'test-prompts.jsonl')==read(base.REG/'plan.json')['sha256']['test-prompts.jsonl'],'prompts')
    return x
def calibrate():
    import numpy as np,torch
    from qwen_native_skip_sft import collate_math_with_prompt_mask
    spec=setup()
    model,_,dev=base.model_bundle(spec)
    data=torch.load(spec['calibration'],weights_only=True,map_location='cpu')
    module=load_module('formal_multi',Path(spec['executor']['path']))
    rows=[]
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        for r in data:
            x,y,p=collate_math_with_prompt_mask([r],4096,dev)
            scores=model.forward_writer(x)[-1]
            rows.append(scores[y.ne(-100)&~p].float().cpu().numpy())
    table=np.concatenate(rows)
    check(len(rows)==300 and table.shape==(32823,3),'development shape')
    tau,counts=module.calibrate_thresholds(table,quotas=Q)
    dep=20+4*sum(counts)/len(table)
    check(abs(dep-24.28)<.05,'calibrated depth')
    seal(P/'plan.json',{**spec,'thresholds':tau,'calibration_counts':counts,'calibration_layers':dep})
    print('dev',dep,tau,counts,flush=True)
def launch():
    prepare()
    order=gpu_uuids(range(8))
    env={**os.environ,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false',
         'HF_HUB_OFFLINE':'1','PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','PYTHONPATH':f'{base.FLA}:{ROOT}'}
    cmd=[sys.executable,'-B','-u',str(Path(__file__).resolve())]
    if not (P/'plan.json').exists():
        while (res:=reserve_idle(order)) is None:time.sleep(5)
        with res[1]:
            subprocess.run(cmd+['calibrate'],env={**env,'CUDA_VISIBLE_DEVICES':res[0]},check=True)
    x=setup();sp=read(P/'plan.json')
    check(all(sp[key]==value for key,value in x.items()),'calibration recipe')
    queue=[j for j in range(N) if not (P/f'shard-{j:02}.done.json').is_file()]
    active={};retry=Counter()
    while active or queue:
        for uuid,(j,job,lease,log) in list(active.items()):
            if job.poll() is None:continue
            del active[uuid];lease.close();log.close()
            print(time.ctime(),'finished',j,job.returncode,flush=True)
            if job.returncode:
                retry[j]+=1
                if retry[j]<3:queue.append(j)
        free=[u for u in order if u not in active]
        if queue and free and (z:=reserve_idle(free)):
            uuid,lock=z;j=queue.pop(0)
            log=(P/f'shard-{j:02}.log').open('a')
            job=subprocess.Popen(cmd+['decode',str(j)],env={**env,'CUDA_VISIBLE_DEVICES':uuid},
                                 stdout=log,stderr=subprocess.STDOUT,pass_fds=(lock.fileno(),))
            active[uuid]=j,job,lock,log
            print(time.ctime(),'started',j,uuid,job.pid,flush=True)
            continue
        time.sleep(3)
    check(all((P/f'shard-{j:02}.done.json').is_file() for j in range(N)),'shards incomplete')
    base.grade(P/'plan.json',N)
    subprocess.run([sys.executable,'-B',str(D/'paired-bell.py')],check=True)
if __name__=='__main__':
    if len(sys.argv)==1:
        with (P/'controller.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            launch()
    elif sys.argv[1]=='calibrate':calibrate()
    elif sys.argv[1]=='decode':
        setup()
        base.shard(P/'plan.json',int(sys.argv[2]),N)
