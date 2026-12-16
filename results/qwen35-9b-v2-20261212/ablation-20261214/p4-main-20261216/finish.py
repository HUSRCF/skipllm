import os,json,math,hashlib
from pathlib import Path
def need(b,label):
    if not b:raise SystemExit(label)
def read(f):return json.loads(Path(f).read_text())
def digest(f):
    h=hashlib.sha256()
    with Path(f).open('rb') as s:
        for t in iter(lambda:s.read(8388608),b''):h.update(t)
    return h.hexdigest()
d=read('train/done.json')
s=read('schedule-check.json')
need(d['total_steps']==4070 and s['supervised_tokens']==d['math_supervised_tokens'] and s['sft_replay_positions']==d['fineweb_supervised_tokens'],'budget mismatch')
need(read('train/subval-step-4070.json')==d['final_subval'],'final validation mismatch')
need(all(math.isfinite(v) for v in d['final_subval'].values() if isinstance(v,(int,float))),'nonfinite validation')
files=['RUN.SHA256','train/design.json','train/done.json','train/curve.jsonl']
for name,step in [('step-2035',2035),('final',4070)]:
    f='train/'+name+'.pt'
    need(Path(f).stat().st_size>17_000_000_000,'archive size')
    files.extend([f,'train/subval-step-%s.json'%step])
receipt=dict(done=d,coverage=s,sha256={f:digest(f) for f in files})
tmp=Path('complete.tmp')
with tmp.open('w') as w:json.dump(receipt,w,indent=2);w.flush();os.fsync(w.fileno())
tmp.replace('complete.json')
print('Final P4 acceptance and archive checksums saved.')
