#!/usr/bin/python3
"""In-place, pinned 16-to-129 migration. Keep existing registration and boot unit."""
import argparse,fcntl,hashlib,os,stat,subprocess,tempfile
from pathlib import Path
NAME='diamondhill-hwpoison.service'
UNIT=Path('/etc/systemd/system')/NAME
PROGRAM=Path('/usr/local/sbin/diamondhill-hwpoison')
D=Path(__file__).resolve().parent
PATCH=[
 (PROGRAM,D/'diamondhill-hwpoison.py',('0a023a24bfff7250e9b8d588e8310d7762c3231978e286f997379387d564bae7',),'f907790cdad30431f7d3ffd693e160692c84324f61da58cfe452ba9d1540b206',0o755),
 (UNIT,D/NAME,('8e963d673bb9dbff7ea6e8853c6a94284d55d86537168ec6704cf6566afe183f',),'d7cd8f5d10b468caf4a9053274128563141a79d89ace043cf3e6484fae190def',0o644)]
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
        check(sha(old) in (*before,after),'unknown deployment '+str(p))
        data=f.read_bytes()
        check(sha(data)==after,'mismatched upgrade input '+str(f))
        prepared.append((p,old,data,mode))
    check(len({old==new for p,old,new,mode in prepared})==1,'inconsistent deployed pair')
    return prepared
def invoke(action):
    cmd=['/usr/bin/python3','-I','-S','-B','-u',str(PROGRAM),action]
    result=subprocess.run(cmd,env=ENV,timeout=130,stdout=subprocess.PIPE,text=True)
    for line in result.stdout.splitlines():
        if not line.startswith('PFN ') or not line.endswith(' HWPOISON'):print(line)
    result.check_returncode()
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
            print('Service update failed. See journalctl -b -u diamondhill-hwpoison.service. Existing HWPOISON flags will not be cleared.')
            for p,old,mode in reversed(changed):atomic(p,old,mode)
            ctl('daemon-reload');ctl('restart')
            raise
        print('Upgrade complete. Existing DIMM identity and sysinit enablement retained.')
if __name__=='__main__':main()
