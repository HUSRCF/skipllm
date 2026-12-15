"""Frozen v2 router readout, teacher-forced on original development examples only."""
import hashlib,json,os,sys,subprocess
from pathlib import Path
D=Path(__file__).resolve().parent
V=D.parent
R=V.parent.parent
sys.path.insert(0,str(R))
from native_reader_gpu_availability import gpu_uuids,reserve_idle
def read(f):return json.loads(f.read_bytes())
def sha(f):
    with f.open('rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
if len(sys.argv)==1:
    env=dict(os.environ,CUDA_DEVICE_ORDER='PCI_BUS_ID',HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
             PYTHONPATH=f"{R}/results/qwen35-08b-retrofit/reader-pilot-local/runtime/fla-0.6.0:{R}")
    reservation=reserve_idle(gpu_uuids(range(8)))
    if not reservation:raise RuntimeError('No idle 4090')
    uuid,lease=reservation
    with lease:
        subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker'],env={**env,'CUDA_VISIBLE_DEVICES':uuid},check=True)
    sys.exit()
import torch,numpy as np
from qwen_9b_multiskip_eval import load_four_gear,load_module,seal
from qwen_native_skip_sft import collate_math_with_prompt_mask
f=V/'evaluation-v2/arms/four-gear-online/evaluation-plan.json'
plan=read(f);w=plan['arms']['four-gear-online']
ema_file=V/'depth-training-ema.json';ema=read(ema_file)
pack=V/'calibration/math-subval-300.pt'
assert sha(pack)==ema['official_lock']['subval_tokenized_sha256']
assert w['checkpoint_sha256']==ema['official_lock']['checkpoint_sha256']==sha(Path(w['checkpoint']))
assert w['thresholds']==ema['official_lock']['thresholds']
assert torch.cuda.device_count()==1
dev=torch.device('cuda:0')
torch.cuda.set_device(dev)
e=plan['four_gear_executor']
thresholds={'official':w['thresholds'],'ema_step3916':ema['terminal']['route_ema']['boundaries']['router'],
            'ema_last100_records_mean':[row['mean'] for row in ema['last_100_recorded_router_bounds']]}
seal(D/'probe-plan.json',dict(scope='Development only. First-pass scores on math-subval-300, no policy change.',probe=sha(Path(__file__)),
    source=sha(f),ema=sha(ema_file),calibration=sha(pack),checkpoint=w['checkpoint_sha256'],thresholds=thresholds))
model=load_four_gear(plan['model'],w,e,dev)
mod=load_module('router_probe_v2',Path(e['path']))
data=torch.load(pack,map_location='cpu',weights_only=True)
assert len(data)==300
sets=[]
with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
    for row in data:
        x,y,p=collate_math_with_prompt_mask([row],4096,dev)
        z=model.forward_writer(x)[-1]
        sets.append(z[y.ne(-100) & ~p].float().cpu().numpy())
scores=np.concatenate(sets)
assert scores.shape==(32823,3) and np.isfinite(scores).all()
def profile(tau):
    on=np.logical_and.accumulate(scores>np.asarray(tau,np.float32),axis=1)
    t=on.sum(1)
    return dict(thresholds=tau,exceedances=on.mean(0).tolist(),exit_rates=(np.bincount(t,minlength=4)/len(t)).tolist(),mean_layers=float(20+4*t.mean()))
refit,_=mod.calibrate_thresholds(scores)
result=dict(plan_sha=sha(D/'probe-plan.json'),device=torch.cuda.get_device_name(),torch=torch.__version__,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
            count=len(data),tokens=len(scores),score_table_sha256=hashlib.sha256(scores.tobytes()).hexdigest(),refit_4090=profile(refit),
            policies={n:profile(t) for n,t in thresholds.items()})
seal(D/'probe.json',result)
print(result)
