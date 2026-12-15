"""Fetch only the two completed BF16 archives, lock P1 without test labels, and dispatch paired evaluations."""
import os,sys,subprocess,shutil,fcntl,time,json,functools,datetime,collections,math
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent
V=D.parent
ROOT=V.parents[1]
sys.path.insert(0,str(ROOT))
from teacher_rollouts import digest,read_jsonl
import qwen_9b_multiskip_eval as fg
from qwen_9b_multiskip_eval import read,seal,load_module
from native_reader_gpu_availability import reserve_idle,gpu_uuids
P=D/'development'
O=D/'epoch-final'
REMOTE='/media/P4501/skipllm-runs/qwen35-9b-v2-20261212/ablation-20261214'
STAGE=fg.STAGE2
driver=load_module('stage',STAGE/'evaluate.py')
GROUPS=('science','evalplus','math-primary')
KEYS=('short','tail1')
FILE='final.pt'
VAL='subval-step-3916.json'
Q=(.48,.30,.12)
WORKER=Path(__file__).resolve()
def log(*args):print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'),*args,flush=True)
def check(v,m):
    if not v:raise RuntimeError(m)
def check_inputs():
    a=read(O/'preregistered.json')
    for path,sha in a['sha256'].items():
        check(digest(ROOT/path)==sha,path)
def register():
    O.mkdir(exist_ok=True)
    files=[WORKER,D/'epoch-one.py',D/'epoch-one'/'preregistered.json',D/'candidate-shortest-only.json',V/'schedule-staged/schedule.json',P/'plan.json',P/'p1-prompts.jsonl',ROOT/'qwen_9b_multiskip_eval.py',ROOT/'qwen_native_skip.py',
           ROOT/'qwen_code_verify.py',V/'ops-probes/code-formal/qwen_native_multiskip.py',STAGE/'evaluate.py',
           driver.BASELINE/'evaluate.py',driver.BASELINE/'score.py',driver.BASELINE/'evaluation-plan.json',
           *[D/f'evidence/train-dp4-{k}/design.json' for k in KEYS]]
    plan=read(P/'plan.json')
    check(plan['sha256']['p1-prompts.jsonl']==digest(P/'p1-prompts.jsonl'),'dev')
    rows=read_jsonl(P/'p1-prompts.jsonl')
    check(len({r['id'] for r in rows})==256 and collections.Counter(r['domain'] for r in rows)==dict.fromkeys(['en_math','zh_math','science','code'],64),'roster')
    check(all(set(r)=={'id','domain','origin','subject','messages','prompt_tokens','cap'} for r in rows),'unlabeled')
    base=read(driver.BASELINE/'evaluation-plan.json')
    check({k:base['groups'][k]['questions'] for k in GROUPS}=={'science':778,'evalplus':542,'math-primary':4337},'panels')
    for k in KEYS:check((D/f'evidence/train-dp4-{k}/design.json').is_file(),k)
    schedules=[]
    for k,path in zip(KEYS,[D/'candidate-shortest-only.json',V/'schedule-staged/schedule.json']):
        cfg=read(D/f'evidence/train-dp4-{k}/design.json')
        check(cfg['frozen_schedule_sha256']==digest(path),'schedule')
        check(cfg['total_steps']==3916 and cfg['archive_steps']==[1958,3916] and
              math.isclose(cfg['seam_lr_scale'], 1 if k=='tail1' else 7/3),'training design')
        schedules.append(read(path)['sft'])
    check(schedules[0]['supervision'][:1958]==schedules[1]['supervision'][:1958] and schedules[0]['replay']==schedules[1]['replay'],'first epoch differs')
    check(all(len(s['supervision'])==3916 for s in schedules) and schedules[0]['supervision'][1958:]!=schedules[1]['supervision'][1958:],'second epoch schedule')
    first=read(D/'epoch-one'/'preregistered.json')
    for f,h in first['sha256'].items():check(digest(ROOT/f)==h,'epoch one dependency '+f)
    check(first['targets']==list(Q) and first['groups']==list(GROUPS) and first['dev']==plan['p1_rule'],'P1 mismatch')
    seal(O/'preregistered.json',dict(step=3916,targets=list(Q),dev=plan['p1_rule'],modes=list(fg.ARMS),groups=list(GROUPS),
         design='Final paired evaluation after both epochs. P1 and three panel groups match step 1958. Tail1 minus short combines LR and trajectory changes. Exploratory only. No GSM1k.',
         sha256={str(p.relative_to(ROOT)):digest(p) for p in files}))
SSH=['ssh','-T','-o','BatchMode=yes','-o','ConnectTimeout=12','-o','ServerAliveInterval=30','-o','ServerAliveCountMax=3','-o','StrictHostKeyChecking=yes']
def ssh(cmd):
    return subprocess.run([*SSH,'DiamondHill',cmd],text=True,capture_output=True,timeout=560)
def fetch(k):
    folder=O/k/'checkpoint';folder.mkdir(exist_ok=True,parents=True)
    remote=REMOTE+'/train-dp4-'+k
    verified=folder/'verified.json'
    if verified.exists():
        for f,h in read(verified)['sha256'].items():check(digest(folder/f)==h,'local copy')
        return True
    x=ssh(f'cd {remote} && test -f {FILE} && test -s {VAL} && test -s done.json && sha256sum design.json {VAL} done.json {FILE}')
    if x.returncode:
        if x.returncode!=1:log(k,'SSH unavailable',x.returncode,x.stderr[:140])
        return False
    hashes={s.split()[1]:s.split()[0] for s in x.stdout.strip().splitlines()}
    check(set(hashes)=={'design.json',VAL,'done.json',FILE},'inventory')
    check(hashes['design.json']==digest(D/f'evidence/train-dp4-{k}/design.json'),'design changed')
    check(shutil.disk_usage(O).free>23*2**30 or (folder/FILE).exists(),'local space')
    for f,h in hashes.items():
        target=folder/f
        if target.exists():
            check(digest(target)==h,'different saved artifact');continue
        tmp=folder/(f+'.incoming')
        subprocess.run(['rsync','-t','--partial','--checksum','--timeout=180','-e',' '.join(SSH),'DiamondHill:'+remote+'/'+f,str(tmp)],check=True,timeout=3600)
        check(digest(tmp)==h,'transfer checksum');tmp.replace(target)
    done=read(folder/'done.json')
    check(done['total_steps']==3916 and done['mode']==fg.ARCH and done['final_subval']==read(folder/VAL),'terminal receipt')
    import torch
    archive=torch.load(folder/FILE,mmap=True,weights_only=True,map_location='cpu')
    check(archive['step']==3916 and 'lm_head.weight' in archive['model'] and archive['design']['mode']==fg.ARCH,'wrong archive')
    check(json.loads(json.dumps(archive['design']))==read(folder/'design.json') and archive['subval']==read(folder/VAL),'wrong run')
    check(read(folder/VAL)['subval_math_tokens']==33123,'dev tokens')
    seal(verified,{'sha256':hashes,'step':3916,'remote':remote})
    log(k,'received',h);return True
def calibrate(k,shard):
    import torch
    from transformers import AutoTokenizer
    from qwen_math_cot_eval import STOP_SET
    folder=O/k/'checkpoint'
    cfg=read(driver.BASELINE/'evaluation-plan.json')
    for fn,key in [('tokenizer.json','tokenizer_sha256'),('chat_template.jinja','chat_template_sha256'),('config.json','model_config_sha256')]:
        check(digest(Path(cfg['model'])/fn)==cfg[key],fn)
    f=folder/FILE
    sha=read(folder/'verified.json')['sha256'][FILE]
    check(digest(f)==sha,'calibration weights')
    executor=V/'ops-probes/code-formal/qwen_native_multiskip.py'
    dev=torch.device('cuda:0')
    tok=AutoTokenizer.from_pretrained(cfg['model'],local_files_only=True)
    model=fg.load_four_gear(cfg['model'],{'checkpoint':str(f),'checkpoint_step':3916},{'path':str(executor),'sha256':digest(executor)},dev)
    dest=O/k/'dev';dest.mkdir(exist_ok=True)
    for j,r in enumerate(read_jsonl(P/'p1-prompts.jsonl')):
        if j%4!=shard:continue
        target=dest/f'{j:03}.json'
        if not target.is_file():
            ids=fg.prompt_ids(tok,r)
            check(len(ids)==r['prompt_tokens'],'template changed')
            seq=[]
            with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
                cache=model.make_cache()
                token=model.prefill_and_first_token(torch.tensor([ids],device=dev),cache)[:,-1].argmax(-1,keepdim=True)
                for t in range(r['cap']-1):
                    if token.item() in STOP_SET:break
                    logits,depth,s=model.decode_step(token,cache,len(ids)+t,thresholds=(-math.inf,)*3)
                    check(depth==32 and len(s)==3 and all(map(math.isfinite,s)),'unexpected route')
                    seq.append(list(s));token=logits[:,-1].argmax(-1,keepdim=True)
            tmp=target.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(id=r['id'],checkpoint=sha,plan=digest(O/'preregistered.json'),scores=seq)))
            tmp.replace(target)
        x=read(target)
        check(x['id']==r['id'] and x['checkpoint']==sha and x['plan']==digest(O/'preregistered.json'),'resume dev')
        if (j//4)%16==15:log(k,'P1',shard,(j//4)+1)
def finish_lock(k):
    folder=O/k/'checkpoint'
    f=folder/FILE
    sha=read(folder/'verified.json')['sha256'][FILE]
    executor=V/'ops-probes/code-formal/qwen_native_multiskip.py'
    scores=collections.defaultdict(list)
    for j,r in enumerate(read_jsonl(P/'p1-prompts.jsonl')):
        x=read(O/k/'dev'/f'{j:03}.json')
        check(x['id']==r['id'] and x['checkpoint']==sha and x['plan']==digest(O/'preregistered.json'),'dev identity')
        scores[r['domain']].extend(x['scores'])
    stats=thresholds(scores)
    lock=dict(checkpoint=str(f),checkpoint_sha256=sha,checkpoint_step=3916,executor=str(executor),executor_sha256=digest(executor),
        original_math_only=read(folder/VAL)['subval_thresholds'],dev_sha256=digest(P/'p1-prompts.jsonl'),prereg_sha256=digest(O/'preregistered.json'),**stats)
    seal(O/k/'locked-tau-star-9b-four-gear.json',lock)
def thresholds(scores):
    check(len(scores)==4 and min(map(len,scores.values()))>0,'domain coverage')
    z=np.concatenate([np.asarray(rows,dtype=float) for rows in scores.values()])
    w=np.concatenate([np.full(len(rows),.25/len(rows)) for rows in scores.values()])
    check(z.shape==(len(w),3) and np.isfinite(z).all(),'bad scores')
    keep=np.ones(len(w),dtype=bool);tau=[];realized=[]
    for j,q in enumerate(Q):
        unique,idx=np.unique(z[keep,j],return_inverse=True)
        hits=w[keep].sum()-np.cumsum(np.bincount(idx,weights=w[keep]))
        value=float(unique[np.argmin(abs(hits-q))])
        keep&=z[:,j]>value
        tau.append(value);realized.append(float(w[keep].sum()))
    check(max(abs(a-b) for a,b in zip(realized,Q))<.02,'large quota ties')
    return dict(thresholds=tau,joint_targets=list(Q),weighted_exceedances=realized,
       domains={k:len(s) for k,s in scores.items()},weighted_layers=20+4*sum(realized))
def score(k,arm,g):
    config=read(STAGE/'experiment-plan.json');config['arms'][arm]={'paired_baseline':'stage1-dynamic-full'}
    driver.score_panel(config,arm,g,run=O/k/'arms'/arm)
def report(arm):
    from qwen_math_cot_eval import paired_accuracy_comparison
    pairs={}
    for g in GROUPS:
        roots={k:O/k/'arms'/arm/'decode'/g for k in KEYS}
        audits={k:p/arm/'audit.jsonl' for k,p in roots.items()}
        outcomes={k:{r['id']:r for r in read_jsonl(f)} for k,f in audits.items()}
        a,b=outcomes['short'],outcomes['tail1']
        check(a.keys()==b.keys() and all(r['panel']==b[i]['panel'] for i,r in a.items()),'pairing')
        cohort={'all':sorted(a)}
        for field in ('panel','olympiad_config'):
            for name in sorted({r[field] for r in a.values() if r.get(field)}):
                cohort[name]=sorted(i for i,r in a.items() if r.get(field)==name)
        good={k:{i:r['status']=='correct' for i,r in d.items()} for k,d in outcomes.items()}
        pairs[g]={'depth':{k:read(p/'summary.json')['decode_depth'] for k,p in roots.items()},
          'audit_sha256':{k:digest(p) for k,p in audits.items()},'tail1_minus_short':{
            name:paired_accuracy_comparison(good['tail1'],good['short'],ids,full_precision=True) for name,ids in cohort.items()}}
    seal(O/(arm+'-paired.json'),pairs)
def run(k,arm):
    out=O/k
    lock=read(out/'locked-tau-star-9b-four-gear.json')
    check(lock['prereg_sha256']==digest(O/'preregistered.json'),'dev lock')
    run=out/'arms'/arm;run.mkdir(exist_ok=True,parents=True)
    base=driver.baseline_module('evaluate')
    base.RUN=run;base.GROUP_ORDER=GROUPS
    cfg=read(driver.BASELINE/'evaluation-plan.json')
    cfg['groups']={g:cfg['groups'][g] for g in GROUPS}
    from qwen_native_skip_eval import checkpoint_revision
    cfg['arms']={arm:{'mode':arm,'checkpoint_revision':checkpoint_revision(Path(lock['checkpoint'])),
        'thresholds':lock['thresholds'] if arm==fg.ARMS[0] else None,**{x:lock[x] for x in ('checkpoint','checkpoint_step','checkpoint_sha256')}}}
    cfg.update(four_gear_executor={'path':lock['executor'],'sha256':lock['executor_sha256']},
       four_gear_evaluator_sha256=digest(Path(fg.__file__)),routing_lock_sha256=digest(out/'locked-tau-star-9b-four-gear.json'))
    seal(run/'evaluation-plan.json',cfg)
    for n in ('panels','math-views.json'):driver.link_input(run/n,driver.BASELINE/n)
    if not (run/'evalplus-reference-check.json').is_file():shutil.copyfile(driver.BASELINE/'evalplus-reference-check.json',run/'evalplus-reference-check.json')
    base.preflight(cfg)
    base.launch=functools.partial(fg.launch,base,out)
    def start(g):
        with (run/'score.log').open('a') as stream:
            return subprocess.Popen([sys.executable,'-B','-u',str(WORKER),'score',k,arm,g],stdout=stream,stderr=subprocess.STDOUT)
    base.score=start
    base.dispatch(cfg,range(8))
def monitor():
    check_inputs()
    pending=set(KEYS)
    for poll in range(360):
        for k in KEYS:
            if k in pending:
                try:
                    if fetch(k):pending.remove(k)
                except (subprocess.SubprocessError,TimeoutError) as ex:log(k,'transfer retry',str(ex)[:180])
        if not pending:break
        if poll%10==0:log('waiting',sorted(pending))
        time.sleep(120)
    check(not pending,'archive timeout')
    jobs=[(k,i) for i in range(4) for k in KEYS if not (O/k/'locked-tau-star-9b-four-gear.json').exists()]
    active={};attempts=collections.Counter()
    uuids=gpu_uuids(range(8))
    while jobs or active:
        for u,(proc,lease,job) in list(active.items()):
            if proc.poll() is None:continue
            lease.close();del active[u]
            if proc.returncode and attempts[job]<3:jobs.append(job)
        free=[u for u in uuids if u not in active]
        if jobs and free and (gpu:=reserve_idle(free)):
            k,i=job=jobs.pop(0);attempts[job]+=1
            try:
                proc=subprocess.Popen([sys.executable,'-B','-u',str(WORKER),'dev',k,str(i)],pass_fds=(gpu[1].fileno(),),
                    env={**os.environ,'CUDA_VISIBLE_DEVICES':gpu[0],'CUDA_DEVICE_ORDER':'PCI_BUS_ID',
                         'PYTORCH_CUDA_ALLOC_CONF':'expandable_segments:True','PYTHONPATH':str(driver.baseline_module('evaluate').FLA)+':'+str(ROOT)})
            except BaseException:
                gpu[1].close()
                raise
            active[gpu[0]]=(proc,gpu[1],job)
            continue
        time.sleep(5)
    for k in KEYS:finish_lock(k)
    for arm in fg.ARMS:
        for k in KEYS:
            if not (O/k/'arms'/arm/'complete.json').exists():run(k,arm)
        report(arm)
    seal(O/'complete.json',{arm:digest(O/(arm+'-paired.json')) for arm in fg.ARMS})
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='register':register()
    if mode=='watch':
        with (O/'watch.lock').open('a') as lease:
            fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
            monitor()
    if mode=='dev':check_inputs();calibrate(sys.argv[2],int(sys.argv[3]))
    if mode=='score':check_inputs();score(*sys.argv[2:])
    if mode=='offline':
        check_inputs()
        check(read(O/'preregistered.json')['step']==3916 and FILE=='final.pt' and VAL=='subval-step-3916.json','artifact selection')
        for k in KEYS:
            test=D/'epoch-one'/k
            p1=read(test/'locked-tau-star-9b-four-gear.json')
            scores=collections.defaultdict(list)
            for i,r in enumerate(read_jsonl(P/'p1-prompts.jsonl')):
                saved=read(test/'dev'/f'{i:03}.json')
                check(saved['id']==r['id'] and saved['checkpoint']==p1['checkpoint_sha256'],'dev receipt')
                scores[r['domain']].extend(saved['scores'])
            stats=thresholds(scores)
            check(stats['thresholds']==p1['thresholds'],'P1 replay')
            print(k,stats['thresholds'],stats['weighted_layers'])
        print('Offline check OK')
    if mode=='test':
        x=thresholds({str(j):np.random.default_rng(j).standard_normal((5000,3)) for j in range(4)})
        print(x)
        for k in KEYS:
            p=ssh('cd '+REMOTE+'/train-dp4-'+k+' && sha256sum design.json')
            check(p.returncode==0 and p.stdout.split()[0]==digest(D/f'evidence/train-dp4-{k}/design.json'),k)
        print('DP4 manifests OK')
