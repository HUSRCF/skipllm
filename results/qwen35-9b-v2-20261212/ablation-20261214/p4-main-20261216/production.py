"""Make a full-horizon copy of the measured DP8 branch. No kernel or loss changes."""
from pathlib import Path
import hashlib
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
here=Path(__file__).resolve().parent
base=here.parent/'branch-l13-20-20261215/io/verified-code/direct-dp8'
c=here/'code'
if sha(base/'SHA256SUMS')!='fc40a5095fbefcd0ce013a93d12f51c1c1218d083d09be672cb45f21b9684e62':raise RuntimeError('probe')
for line in (base/'SHA256SUMS').read_text().splitlines():
    h,name=line.split()
    if sha(base/name)!=h:raise RuntimeError(name)
p='qwen_9b_v2_schedule.py'
src=(base/p).read_text()
s='''"""P4 fixed 2 x 2035 updates. Load only the signed schedule, never regenerate in workers."""
import json
from teacher_rollouts import digest
SFT_STEPS=4070
''' + src[src.index('BANK = '):src.index('def plan_updates')]+src[src.index('def load('):src.index('if __name__')]
s=s.replace('    plan = json.loads(path.read_text())','''    if phase!="sft" or seed!=3417 or digest(path)!=manifest["p4_schedule_sha256"]:
        raise ValueError("Wrong P4 training schedule or phase")
    plan = json.loads(path.read_text())''').replace('SEAM_STEPS if phase=="seam" else SFT_STEPS','SFT_STEPS').replace('registered DP4 data','registered four-lane data')
(c/p).write_text(s)
p='qwen_native_skip_sft.py'
s=(base/p).read_text()
start=s.index('        if not (split and a.resume_every==200')
end=s.index('        from overlap_resume',start)
s=s[:start]+'''        if not (split and not a.seam_only and a.stop_after_step is None
                and total_steps==4070 and a.resume_every==200 and archives=={2035,4070}):
            raise ValueError("Overlapped recovery requires the registered full P4 run")
'''+s[end:]
s=s.replace('total_steps==3916 and a.stop_after_step==800','total_steps==4070 and a.stop_after_step is None').replace('Invalid DP8 branch-probe configuration','Invalid DP8 P4 configuration')
s=s.replace('        "sft_data": str(a.data.resolve()),','''        "sft_data": str(a.data.resolve()),
        "p4_patch_sha256": manifest["p4_patch_sha256"],
        "supervised_micros_per_lane": [13,3],
        "initialization": "L13-20 two-sided seam at 600, new Stage-2 optimizer",
''')
if '3916' in s or 'step==800' in s or 'p4_patch_sha256' not in s:raise ValueError('old gate')
(c/p).write_text(s)
for f in c.glob('*.py'):compile(f.read_text(),str(f),'exec')
(c/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(c.glob('*.py'))))
