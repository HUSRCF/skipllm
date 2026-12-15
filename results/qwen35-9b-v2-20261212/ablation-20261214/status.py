"""Summarize our two specific training runs and local diagnostic, without reading unfinished answers for accuracy."""
from pathlib import Path
import json,datetime,subprocess
from collections import Counter
D=Path(__file__).resolve().parent
R='/media/P4501/skipllm-runs/qwen35-9b-v2-20261212/ablation-20261214'
p=D/'middle-quota'
def summarize():
    rows=0;tot=Counter();lengths=0
    for f in p.glob('shard-*.jsonl'):
        for line in f.open('rb'):
            if not line.endswith(b'\n'):continue
            x=json.loads(line)
            rows+=1
            tot.update(x['decode_depths'])
            lengths+=int(x['finish_reason']=='length')
    return dict(rows=rows,total=4337,shards=len(list(p.glob('shard-*.done.json'))),finished=(p/'complete.json').exists(),
                token_depth=sum(k*v for k,v in tot.items())/max(1,sum(tot.values())),length_stops=lengths,
                decode_tokens=sum(tot.values()),depth_counts=tot)
remote="""
from pathlib import Path
import json,os,time
report={}
for key in ('short','tail1'):
    p=Path('train-dp4-'+key)
    f=p/'curve.jsonl'
    log=p/'train.log'
    rec=[json.loads(line) for line in f.open('rb') if line.endswith(b'\\n')] if f.exists() else []
    done=p/'done.json'
    latest=p/'resume/latest.json'
    vals=sorted(p.glob('subval-step-*.json'),key=lambda f:int(f.stem.split('-')[-1]))
    report[key]={'rows':len(rec),'update':rec[-1] if rec else None,
                 'finished':done.is_file() and (p/'final.pt').is_file(),'epoch1_archive':(p/'step-1958.pt').is_file(),
                 'latest_resume':json.loads(latest.read_bytes())['generation'] if latest.is_file() else None,
                 'last_subval':{vals[-1].name:json.loads(vals[-1].read_bytes())} if vals else None,
                 'train_log_age_s':round(time.time()-log.stat().st_mtime) if log.exists() else None,
                 'log_tail':log.read_text(errors='replace').splitlines()[-1][:130] if log.exists() and log.stat().st_size else ''}
report['ue_count']=[int(p.read_text()) for p in sorted(Path('/sys/devices/system/edac/mc').glob('mc[0-9]*/ue_count'))]
print(json.dumps(report))
"""
output={'time':datetime.datetime.now().astimezone().isoformat(timespec='seconds'),'quota':summarize()}
proc=subprocess.run(['ssh','-T','-o','BatchMode=yes','DiamondHill','cd '+R+' && python3 -I -'],input=remote,text=True,capture_output=True,timeout=60)
if proc.returncode:raise SystemExit(proc.stderr)
output['training']=json.loads(proc.stdout)
print(json.dumps(output,ensure_ascii=False,indent=2))
