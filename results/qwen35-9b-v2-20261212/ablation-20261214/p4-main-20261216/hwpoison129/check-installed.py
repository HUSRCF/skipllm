"""Read-only deployment verifier. Runs without sudo on DiamondHill."""
import hashlib
import re
from pathlib import Path
import runpy
import subprocess
import sys

def cmd(*args):
    return subprocess.run(args, capture_output=True, text=True).stdout.strip()

def verify(ok,label):
    if not ok:raise SystemExit(label)

base=Path(__file__).resolve().parent
local=base/'diamondhill-hwpoison.py'
service=runpy.run_path(str(local))
name=service['NAME']
print(cmd('date','-Is'),Path('/proc/sys/kernel/random/boot_id').read_text().strip())
print(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('HardwareCorrupted:')))
state=cmd('systemctl','show',name,'-p','LoadState,ActiveState,SubState,UnitFileState,Result,ExecMainStatus,InvocationID')
print(state)
fields=dict(x.split('=',1) for x in state.splitlines() if '=' in x)
verify(fields.get('LoadState')=='loaded','Waiting for installation')
for f,data in ((service['PROGRAM'],local.read_bytes()),(service['SERVICE'],service['UNIT'].encode())):
    service['check_root_path'](f)
    verify(data==f.read_bytes(),'Installed artifact differs: '+str(f))
service['check_root_path'](service['SIGNATURE'])
verify((Path('/etc/systemd/system/sysinit.target.wants')/name).resolve()==service['SERVICE'],'Not enabled in sysinit.target')
verify(fields.get('UnitFileState')=='enabled','Not enabled')
verify('sysinit.target' in cmd('systemctl','show',name,'-p','Before','--value').split(),'Missing sysinit ordering')
verify(name in cmd('systemctl','show','sysinit.target','-p','Wants','--value').split(),'Not pulled in by sysinit')
verify(fields.get('ActiveState')=='active' and fields.get('Result')=='success' and fields.get('ExecMainStatus')=='0','Not successful')
inv=fields['InvocationID']
verify(re.fullmatch('[0-9a-f]{32}',inv),'Missing invocation')
log=cmd('journalctl','-q','--no-pager','-b','-o','cat','_SYSTEMD_INVOCATION_ID='+inv)
entries=re.findall(r'^PFN (0x[a-f0-9]+) physical (0x[a-f0-9]+) HWPOISON$',log,re.M)
wanted=set(service['topology']())
from collections import Counter
verify(Counter(entries)==Counter((hex(p),hex(p*4096)) for p in list(wanted)*2),'Expected each PFN exactly twice in this invocation')
got={int(x,16) for x,y in entries if int(x,16)*4096==int(y,16)}
verify(wanted==got and log.count('Verified HWPOISON: 129/129')>=2,'Missing per-page proof from apply and post-check')
print('Installed checksums and ownership match, startup ordering OK, all 129 HWPOISON flags read back.')
