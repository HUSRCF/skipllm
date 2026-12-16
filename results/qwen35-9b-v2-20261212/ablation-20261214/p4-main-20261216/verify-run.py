"""Independent checks on raw controller output for the P4 run."""
from pathlib import Path
import sys, json, math, hashlib
def check(x,msg):
    if not x:raise SystemExit(msg)
def digest(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def get(f):return json.loads(Path(f).read_text())
d=get('train/design.json')
s=get('schedule-check.json')
check(d['mode']=='dyn20_24_28_32' and d['epochs']==2 and d['total_steps']==4070 and d['world']==8 and d['schedule_world']==4,'training shape')
check(d['seam_lr_scale']==1.0 and d['inter_kl_weight']==.2 and d['trainable_params']==d['params']==8962200067 and d['math_token_cap']==220,'full SFT')
check(d['archive_steps']==[2035,4070] and d['resume_every']==200 and d['math_questions_per_step']==64 and d['fineweb_rows_per_step']==4,'cadence')
check(d['input_manifest_sha256']=='d9da857534b831c69c9d3db6006ba5bc02d4f34694630b91d2fcc4d50a33bedf','signature')
check(d['frozen_schedule_sha256']==digest('schedule.json')==s['schedule_sha256'],'schedule')
check(d['data_manifest_sha256']==digest('data/sft-data-manifest.json'),'manifest')
check(d['init_checkpoint_sha256']=='f958d403cffaee1a313f07fd005bd04a8b875db347299eb2237ca267b5e44f9e','warmup weights')
check(digest('train/subval-step-0.json')=='f6e073de5e8bf793c73c9ed160ce72e3641037e83d32aa4107a17b09ea069250','different starting metrics')
curve=[json.loads(x) for x in Path('train/curve.jsonl').read_text().splitlines()]
for r in curve:
    i=r['step']
    check(r['fineweb_supervised_tokens']==16384*i and r['total_steps']==4070,'replay')
    if i<=10:check(r['math_supervised_tokens']==sum(s['first_10_response_tokens'][:i]),'SFT tokens')
    check(all(math.isfinite(r[k]) for k in ['math_short_ce','math_deep_ce','math_inter_ce','math_inter_kl','route_loss','grad_norm','fineweb_4096_ce']),'nonfinite')
    check(all(abs(lr-r['lr'])<6e-9 for lr in r['group_lrs']),'learning rate')
    check(all(v==16*i for v in r['route_ema']['updates'].values()),'EMA updates')
if '--complete' in sys.argv:
    check([r['step'] for r in curve]==[1,*range(10,4071,10)],'curve coverage')
    check(all(Path('train',f'subval-step-{i}.json').is_file() for i in [2035,4070,*range(400,4070,400)]),'subval coverage')
print('P4 measurements verified through',curve[-1]['step'])
if len(curve)>1:
    r=curve[1]
    t=r['wall_sec']-curve[0]['wall_sec']
    print('Steps 2..10, seconds/update',round(t/9,3),'positions/sec',round(sum(s['first_10_positions'][1:])/t,2))
