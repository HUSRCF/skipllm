"""Validate the new DP4 run, including a supervised 3,940-token row (update 1,163)."""
import hashlib,json,math,shutil
from pathlib import Path
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check(t,msg):
    if not t:raise ValueError(msg)
gate={'controller_sha256':sha('RUN.SHA256'),'gate_sha256':sha(__file__),'arms':{}}
ref=read('../registered-optimized/dynamic/design.json')
check(shutil.disk_usage('.').free>650*2**30,'insufficient free checkpoint space')
check(Path('/proc/sys/kernel/random/boot_id').read_text().strip()=='9dfa7621-5c93-419a-9fcf-b2e7c2cb6ffe','boot changed, re-verify hardware before launch')
counts=[int(f.read_text()) for f in sorted(Path('/sys/devices/system/edac/mc').glob('mc[0-9]*/ue_count'))]
check(counts==[0,7],'ECC counters changed')
gate['prelaunch_ue']=counts
for arm in ('tail1','short'):
    p=Path('longest-dp4-'+arm)
    b=read(p/'benchmark.json')
    d=read(p/'design.json')
    x=[json.loads(r) for r in (p/'curve.jsonl').read_text().splitlines()]
    check([r['step'] for r in x]==[1,2,3,4,5] and b['timed_steps']==4,'incomplete probe')
    for k in ('init_checkpoint','mode','context','batch_fixed_tails','math_token_cap','deep_weight','short_weight','inter_weight','inter_kl_weight','math_loss_weight','fineweb_loss_weight','fineweb_rows_per_step','math_questions_per_step','seed','router_ema_momentum','trainable_params','gemm_table_sha256','layer_checkpoint_threshold'):
        check(ref[k]==d[k],k)
    check(d['benchmark_start_offset']==1159 and d['world']==4 and d['schedule_world']==4 and d['pipelined_adamw_gib']==1,'wrong settings')
    s='../registered-optimized/schedule.json' if arm=='tail1' else 'candidate-shortest-only.json'
    check(d['frozen_schedule_sha256']==sha(s),'schedule')
    scale=1 if arm=='tail1' else 3.5/1.5
    check(math.isclose(d['seam_lr_scale'],scale),'rate scale')
    for j,r in enumerate(x,1):
        check(all(math.isfinite(r[k]) for k in ['math_deep_ce','math_inter_ce','math_short_ce','route_loss','fineweb_4096_ce','grad_norm']),'nonfinite')
        check(r['fineweb_supervised_tokens']==16384*j and r['route_ema']['updates']['router']==16*j,'exposures')
        check(math.isclose(r['group_lrs'][-1],r['group_lrs'][0]*scale,rel_tol=1e-9) and math.isclose(r['group_lrs'][0],r['lr'],abs_tol=5.1e-9),'group LR')
    check(0<b['max_reserved_gib']<62.5,'insufficient VRAM margin')
    gate['arms'][arm]={'seconds_per_step':b['seconds']/4,'max_reserved_gib':b['max_reserved_gib'],'max_allocated_gib':b['max_allocated_gib'],
        'curve_sha256':sha(p/'curve.jsonl'),'init_grad':x[0]['grad_norm'],'init_ce':x[0]['math_deep_ce'],'row_total':x[-1]['math_supervised_tokens']}
t,u=gate['arms'].values()
check(abs(t['init_ce']-u['init_ce'])<.001 and abs(t['init_grad']/u['init_grad']-1)<.01 and t['row_total']==u['row_total'],'paired supervision or gradient mismatch')
gate['passed']=True
Path('dp4-gate.json').write_text(json.dumps(gate,indent=2)+'\n')
print(json.dumps(gate),flush=True)
