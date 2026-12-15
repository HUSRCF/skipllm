"""Run from dd. Read live progress without consuming scores from incomplete shards."""
from pathlib import Path
import json,datetime as dt,subprocess,sys
D=Path(__file__).resolve().parent
C=D.parent/'evaluation-v2-controls/arms/native32'
def read(p):return json.loads(p.read_text())
def count(f):
    with f.open('rb') as stream:return sum(row.endswith(b'\n') for row in stream)
def total(d):
    return sum(count(next(f for f in (q/'raw.jsonl',q/'in-progress.jsonl') if f.exists())) for q in d.glob('shard-*') if (q/'raw.jsonl').exists() or (q/'in-progress.jsonl').exists())
def alive(s):return subprocess.run(['tmux','has-session','-t','='+s],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL).returncode==0
stamp=dt.datetime.now().astimezone()
r={'local_time':stamp.isoformat(timespec='seconds'),'sessions':{s:alive(s) for s in ['native-v2-main','v2-bell-1214','v2-patch-1214','v2-epoch-1214','v2-zh-1214','v2-paired-1214','v2-zh-amd-1214','v2-zh-reuse-1214']}}
prog=read(C/'progress.json')
r['native32']={g:{'rows':total(C/'decode'/g/'native32'),**meta} for g,meta in prog['panels'].items()}
r['native32'].update(active=len(prog['active']),failed=prog['failed'])
B=D/'bell-quota'
r['bell']={'calibrated':(B/'plan.json').is_file(),'rows':sum(count(f) for f in B.glob('shard-*.jsonl')),'complete':(B/'complete.json').is_file()}
F=D/'development/p4'
r['p4']={'rows':sum(count(f) for f in F.glob('raw-*.jsonl')),'total':read(F/'plan.json')['mcq_candidates']*2,'complete':(F/'completed.json').is_file()}
Z=D/'development/p4-zh-v2'
r['p4_zh']={'rows':sum(count(f) for f in Z.glob('raw-*.jsonl')),'total':sum(read(Z/'plan.json')['counts'].values()),'complete':(Z/'completed.json').is_file(),'merged':False}
r['readout']=list(read(D/'day-paired.json')) if (D/'day-paired.json').exists() else []
AMD=D/'development/zh-amd'
if (AMD/'progress.json').is_file():
    active=AMD/'compact' if (AMD/'compact/progress.json').is_file() else AMD
    r['zh_amd']={**read(active/'progress.json'),'controller_alive':alive('v2-zh-amd-1214')}
    control={p.name for p in (AMD/'blind').glob('*.json')}
    pilot={p.name for p in (active/'pilot').glob('*.json')}
    independent={p.name for p in (active/'independent').glob('*.json')}
    r['zh_amd'].update(unique_questions=len(control|pilot|independent),original_replies=len(control),matched_pilot=len(pilot),
        independent_replies=len(independent),assisted_replies=len(list((active/'expression_assisted').glob('*.json'))))
    if (active/'pilot.json').exists():r['zh_amd']['format_check']=read(active/'pilot.json')
    if (active/'first-pass.json').exists():r['zh_amd']['graded']=read(active/'first-pass.json')
    if (AMD/'route.json').exists() and read(AMD/'route.json')['mode']=='amd_primary':
        r['p4_zh'].update(source='AMD',rows=r['zh_amd']['unique_questions'],complete=(active/'complete.json').is_file())
O=D/'epoch-one'
r['epoch1']={k:{'sha_verified':(O/k/'checkpoint/verified.json').is_file(),'dev_prompts':len(list((O/k/'dev').glob('*.json'))),'locked':(O/k/'locked-tau-star-9b-four-gear.json').is_file(),'progress':{p.parent.name:read(p)['panels'] for p in (O/k/'arms').glob('*/progress.json')}} for k in ('short','tail1')}
if '--local' not in sys.argv:
    full=json.loads(subprocess.check_output([sys.executable,'-B',str(D/'status.py')],timeout=90))
    state=full['training']
    r['mc_ue']=state['ue_count']
    r['training']={}
    for key in ('short','tail1'):
        x=state[key];u=x['update'];n=u['step'];sec=u['wall_sec']/n
        def eta(step):return (stamp+dt.timedelta(seconds=(step-n)*sec-x['train_log_age_s'])).isoformat(timespec='minutes') if n<step else None
        r['training'][key]={'step':n,'seconds_per_step':round(sec,2),'checkpoints':x['latest_resume'],'first_archive':x['epoch1_archive'],'last_log_age':x['train_log_age_s'],'finished':x['finished'],'eta1958':eta(1958),'eta3916':eta(3916)}
print(json.dumps(r,indent=2))
