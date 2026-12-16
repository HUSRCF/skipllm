#!/usr/bin/python3
"""In-place, pinned 12-to-13 migration. Keep existing registration and boot unit."""
import argparse,fcntl,hashlib,os,stat,subprocess,tempfile
from pathlib import Path
NAME='diamondhill-hwpoison.service'
UNIT=Path('/etc/systemd/system')/NAME
PROGRAM=Path('/usr/local/sbin/diamondhill-hwpoison')
D=Path(__file__).resolve().parent
PATCH=[
 (PROGRAM,D/'diamondhill-hwpoison.py','b9a070af23063a18c61cee93669bcb7994073cec136ef43e1a706ee6e8c56126','dbdaf1c4f2a05e79f324914e73312f64c3081639c6865838ecdee10806b81e11',0o755),
 (UNIT,D/NAME,'00aef5ea0c5094cf41255688888515e48a2e60db0397182eef82a6aeae338bf5','ebde7a86c20c7d173b2f04f4c6c666105dcd0aa487a102a199274db08179ec92',0o644)]
ENV=dict(PATH='/usr/sbin:/usr/bin:/sbin:/bin',LC_ALL='C',SYSTEMD_PAGER='cat')
def check(cond,msg):
    if not cond:raise SystemExit(msg)
def run(*args):subprocess.run(args,check=True,timeout=130,env=ENV)
def sha(data):return hashlib.sha256(data).hexdigest()
def current(p):
    for base in p.parents:
        st=base.lstat()
        check(st.st_uid==0 and stat.S_ISDIR(st.st_mode) and not st.st_mode&0o022,'untrusted directory '+str(base))
    st=p.lstat()
    check(st.st_uid==0 and stat.S_ISREG(st.st_mode) and not st.st_mode&0o022,'untrusted file '+str(p))
    return p.read_bytes()
def atomic(p,data,mode):
    fd,t=tempfile.mkstemp(prefix='.dh-upgrade-',dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as w:
            w.write(data);w.flush()
            os.fchmod(w.fileno(),mode);os.fsync(w.fileno())
        os.replace(t,p)
        handle=os.open(p.parent,os.O_DIRECTORY|os.O_RDONLY)
        try:os.fsync(handle)
        finally:os.close(handle)
    finally:
        Path(t).unlink(missing_ok=True)
def deployment():
    prepared=[]
    for p,f,before,after,mode in PATCH:
        old=current(p)
        check(sha(old) in (before,after),'unknown deployment '+str(p))
        data=f.read_bytes()
        check(sha(data)==after,'mismatched upgrade input '+str(f))
        prepared.append((p,old,data,mode))
    return prepared
def invoke(action):
    run('/usr/bin/python3','-I','-S','-B','-u',str(PROGRAM),action)
def ctl(action):
    run('/usr/bin/systemctl',action,*([] if action=='daemon-reload' else [NAME]))
def main():
    os.umask(0o077)
    ap=argparse.ArgumentParser()
    ap.add_argument('--install',action='store_true')
    a=ap.parse_args()
    prepared=deployment()
    # The existing service checks the hardware identity before writing any page.
    invoke('--preflight')
    run('/usr/bin/python3','-I','-S','-B','-u','-c',prepared[0][2].decode(),'--preflight')
    ctl('is-enabled')
    if not a.install:
        print('Both source digests and NUMA maps verified. No changes.')
        return
    check(os.geteuid()==0,'sudo is required to change the system service')
    with open('/run/diamondhill-hwpoison-upgrade.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        check(prepared==deployment(),'deployment changed')
        if prepared[0][1]!=prepared[0][2]:
            invoke('--verify')
        else:
            invoke('--apply')
        changed=[]
        try:
            for p,old,new,mode in prepared:
                if old==new:continue
                check(current(p)==old,'concurrent change')
                changed.append((p,old,mode))
                atomic(p,new,mode)
            run('/usr/bin/systemd-analyze','verify',str(UNIT))
            ctl('daemon-reload');ctl('restart');ctl('is-enabled');ctl('is-active')
            invoke('--verify')
        except BaseException:
            for p,old,mode in reversed(changed):atomic(p,old,mode)
            ctl('daemon-reload');ctl('restart')
            raise
        print('Upgrade complete. Existing DIMM identity and sysinit enablement retained.')
if __name__=='__main__':main()
