"""Verify the first recorded training update from each DP4 experiment."""
from pathlib import Path
import hashlib,json,math
home=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
ref=read(home.parent/'evaluation-v2/checkpoint/design.json')
e=home/'evidence'
prev=read(e/'original-step-1.json')
steps={}
for arm in ('tail1','short'):
    p=e/('train-dp4-'+arm)
    x=read(p/'design.json')
    a=read(p/'step-1.json')
    assert x['world']==4 and not x['split_replay_ranks']
    assert x['seam_lr_scale']==(1.0 if arm=='tail1' else 3.5/1.5)
    assert x['archive_steps']==[1958,3916] and x['resume_every']==100
    assert x['init_checkpoint_sha256']==(home/'sealed-inputs.SHA256').read_text().split()[0]
    for k in ('mode','seed','context','warmup_steps','router_schedule','router_ema_momentum','batch_fixed_tails','init_checkpoint','code_manifest_sha256','data_manifest_sha256','math_token_cap','math_loss_weight','deep_weight','inter_weight','short_weight','inter_kl_weight','lr_max','lr_min','math_questions_per_step','fineweb_rows_per_step'):
        assert x[k]==ref[k],k
    s=home.parent/'schedule-staged/schedule.json' if arm=='tail1' else home/'candidate-shortest-only.json'
    assert x['frozen_schedule_sha256']==sha(s)
    assert read(p/'subval-step-0.json')==read(home.parent/'evaluation-v2/checkpoint/subval-step-0.json')
    assert a['step']==1 and a['total_steps']==3916
    assert a['math_supervised_tokens']==prev['math_supervised_tokens'] and a['fineweb_supervised_tokens']==prev['fineweb_supervised_tokens']
    assert math.isclose(a['group_lrs'][-1]/a['group_lrs'][0],x['seam_lr_scale'])
    assert all(math.isfinite(a[k]) for k in ('math_deep_ce','math_inter_ce','math_short_ce','fineweb_4096_ce','grad_norm'))
    steps[arm]=a
assert steps['tail1']['route_ema']==steps['short']['route_ema']
for k in ('math_deep_ce','math_short_ce','math_inter_ce','fineweb_4096_ce','grad_norm','route_loss'):
    print(k,prev[k],steps['tail1'][k],steps['short'][k])
print('Matched initial checkpoint, nominal exposure counts and schedules. Both parameter updates were logged.')
