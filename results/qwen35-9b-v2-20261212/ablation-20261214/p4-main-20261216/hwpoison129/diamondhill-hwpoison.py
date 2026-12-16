#!/usr/bin/python3
"""Fixed 129-page soft-offline service for DiamondHill only."""
import argparse
import collections
import hashlib
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys
import tempfile
import time

# Fixed 4 KiB PFNs. Each inclusive 32-page range is 128 KiB.
PFNS = {
    0: (*range(0x3f04fc0,0x3f04fe0), *range(0x4844e80,0x4844ea0), 0x679c6ff),
    1: (*range(0x13527de0,0x13527e00), *range(0x14dffd80,0x14dffda0)),
}
MACHINE = 'dd2f58206734f969e7a9a5ba0698f850ea1e0b7ac99f76164d9bfc9be0862df0'
LAYOUT = 'f70f61b539387e4d32843df636e721cbe3d0ca54deadddb3645148797484d840'
ENROLL_BOOT = 'fca7475f-806a-448a-8e75-b35bd8822ffb'
NAME = 'diamondhill-hwpoison.service'
SERVICE = Path('/etc/systemd/system') / NAME
PROGRAM = Path('/usr/local/sbin/diamondhill-hwpoison')
SIGNATURE = Path('/etc/diamondhill-hwpoison.dimm-sha256')
MEM = Path('/sys/devices/system/memory')
NODE = Path('/sys/devices/system/node')
BOOT = Path('/proc/sys/kernel/random/boot_id')
FLAGS = Path('/proc/kpageflags')
SOFT = MEM/'soft_offline_page'
HWPOISON, NOPAGE = 1 << 19, 1 << 20
UNIT = """[Unit]
Description=Reapply and verify 129 DiamondHill pages (27 historical UE, 102 precautionary)
DefaultDependencies=no
After=systemd-sysctl.service systemd-modules-load.service
Before=sysinit.target shutdown.target
Conflicts=shutdown.target

[Service]
Type=oneshot
ExecStart=/usr/bin/python3 -I -S -B -u /usr/local/sbin/diamondhill-hwpoison --apply
ExecStartPost=/usr/bin/python3 -I -S -B -u /usr/local/sbin/diamondhill-hwpoison --verify
RemainAfterExit=yes
TimeoutStartSec=90
UMask=0077
NoNewPrivileges=yes
ProtectHome=yes
ProtectSystem=full
PrivateNetwork=yes
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=sysinit.target
"""
def require(ok, text):
    if not ok:
        raise RuntimeError(text)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def topology():
    require(digest(Path('/etc/machine-id').read_bytes()) == MACHINE, 'host mismatch')
    for f, expected in [('board_name','H12DGQ-NT6'),('board_vendor','Supermicro'),('bios_version','3.6')]:
        require((Path('/sys/class/dmi/id')/f).read_text().strip()==expected, f+' changed')
    require(os.sysconf('SC_PAGE_SIZE') == 4096, 'page size changed')
    block = int((MEM/'block_size_bytes').read_text(),16)
    require(block == 0x80000000, 'memory block size changed')
    nodes = [(x.name,sorted(int(f.name[6:]) for f in x.glob('memory[0-9]*'))) for x in sorted(NODE.glob('node[0-9]*'))]
    require(digest(repr(nodes).encode())==LAYOUT, 'NUMA memory layout changed')
    targets = []
    for node,pfns in PFNS.items():
        for pfn in pfns:
            name = 'memory%d' % (pfn*4096//block)
            link = NODE/('node%d'%node)/name
            require(link.is_symlink() and link.resolve()==(MEM/name).resolve() and
                    (MEM/name/'state').read_text().strip()=='online', 'memory block unavailable '+name)
            targets.append(pfn)
    require(len(targets)==len(set(targets))==129,'PFN set mismatch')
    print('DiamondHill NUMA layout verified, 129 PFNs, boot '+BOOT.read_text().strip())
    return targets

def dimm_hash(raw):
    # Serial/location associations are hashed only. Never print serial numbers.
    selected = ('Locator','Bank Locator','Size','Type','Manufacturer','Serial Number','Part Number','Rank')
    slots = []
    for part in re.split(r'(?m)^Memory Device[ \t]*$',raw)[1:]:
        kv = {}
        for line in part.strip().splitlines():
            if line.startswith('Handle '): break
            key,sep,value = line.strip().partition(':')
            if sep and key in selected:kv[key]=value.strip()
        require(kv.get('Locator') and kv.get('Size') and 'No Module' not in kv['Size'],'missing DIMM')
        slots.append(tuple(kv.get(k,'') for k in selected))
    require(len(slots)==32 and len(set(s[:2] for s in slots))==32,'expected 32 distinct DIMM slots')
    require(any(s[5].lower() not in ('','unknown','not specified','00000000') for s in slots),
            'DIMM identity unavailable')
    return digest(repr(sorted(slots)).encode())

def fingerprint():
    text=subprocess.check_output(['/usr/sbin/dmidecode','--type','17'],text=True,timeout=10,
                                 env={'PATH':'/usr/sbin:/usr/bin:/sbin:/bin','LC_ALL':'C'})
    return (dimm_hash(text)+'\n').encode()

def check_root_path(p):
    info=p.lstat()
    require(info.st_uid==0 and stat.S_ISREG(info.st_mode) and not info.st_mode & 0o022,
            'not a trusted regular file: '+str(p))

def read_flag(fd,pfn):
    data=os.pread(fd,8,pfn*8)
    require(len(data)==8, 'incomplete kpageflags read')
    return struct.unpack('=Q',data)[0]

def retire(pfn):
    require(any(pfn in pages for pages in PFNS.values()), 'refusing out-of-scope PFN')
    message=('%#x\n'%(4096*pfn)).encode('ascii')
    with SOFT.open('wb',buffering=0) as f:
        require(f.write(message)==len(message),'incomplete sysfs write')

def process(targets,read,write=None):
    # Verify every PFN is RAM before the first request. Never use hard_offline_page.
    before={pfn:read(pfn) for pfn in targets}
    require(not any(x & NOPAGE for x in before.values()),'PFN absent in current map')
    pending=[pfn for pfn in targets if not before[pfn]&HWPOISON]
    if write and pending:
        require(not any(before[p] & (1<<17) for p in pending),'HugeTLB page in target list. No writes attempted.')
        for delay in (0,1,3):
            if delay:time.sleep(delay)
            for pfn in pending:
                flags=read(pfn)
                require(not flags & NOPAGE,'PFN no longer present')
                if flags & HWPOISON:continue
                require(not flags & (1<<17), 'Target became HugeTLB. No forced retirement.')
                try:write(pfn)
                except OSError as error:print('PFN %#x: %s'%(pfn,error),file=sys.stderr)
            pending=[p for p in pending if not read(p)&HWPOISON]
            if not pending:break
    total=0
    for p in targets:
        flags=read(p)
        ok=bool(flags & HWPOISON) and not flags & NOPAGE
        total+=ok
        print('PFN %#x physical %#x %s'%(p,p*4096,'HWPOISON' if ok else 'NOT ISOLATED'))
    print('Verified HWPOISON: %d/%d'%(total,len(targets)))
    require(total==len(targets),'incomplete isolation, inspect service journal')

def install_file(p,data,mode):
    directory=p.parent.stat()
    require(directory.st_uid==0 and not directory.st_mode&0o022,'untrusted install directory')
    if p.exists() or p.is_symlink():
        check_root_path(p)
        require(p.read_bytes()==data,'refusing to overwrite different '+str(p))
        return
    fd,temp=tempfile.mkstemp(dir=p.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(data)
            f.flush()
            os.fchmod(f.fileno(),mode)
            os.fsync(f.fileno())
        os.link(temp,p)
    finally:os.unlink(temp)
    fd=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)

def systemctl(*args):
    subprocess.run(['/usr/bin/systemctl',*args],check=True,timeout=110,
                   env={'PATH':'/usr/sbin:/usr/bin:/sbin:/bin','LC_ALL':'C','SYSTEMD_PAGER':'cat'})

def install(sig):
    if not SIGNATURE.exists():
        require(BOOT.read_text().strip()==ENROLL_BOOT,'install on newly reviewed boot only')
    source=Path(__file__).read_bytes()
    install_file(SIGNATURE,sig,0o600)
    install_file(PROGRAM,source,0o755)
    install_file(SERVICE,UNIT.encode(),0o644)
    subprocess.run(['/usr/bin/systemd-analyze','verify',str(SERVICE)],check=True,timeout=30)
    systemctl('daemon-reload')
    systemctl('enable',NAME)
    systemctl('restart',NAME)
    systemctl('is-enabled',NAME)
    systemctl('is-active',NAME)
    subprocess.run(['/usr/bin/python3','-I','-S','-B','-u',str(PROGRAM),'--verify'],check=True)

def main():
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    switch=parser.add_mutually_exclusive_group(required=True)
    for s in ('preflight','install','apply','verify'):
        switch.add_argument('--'+s,action='store_true')
    opt=parser.parse_args()
    targets=topology()
    if opt.preflight:
        print('Preflight only. No writes.')
        return
    require(os.geteuid()==0,'root required')
    sig=fingerprint()
    if opt.install:
        install(sig)
        return
    check_root_path(SIGNATURE)
    require(SIGNATURE.read_bytes()==sig,'DIMM inventory changed. Reassess addresses before any further isolation.')
    if opt.apply:
        require(Path('/proc/sys/vm/enable_soft_offline').read_text().strip()=='1','kernel soft offlining disabled')
    with FLAGS.open('rb',buffering=0) as f:
        process(targets,lambda p:read_flag(f.fileno(),p),retire if opt.apply else None)
    print(next(t for t in Path('/proc/meminfo').read_text().splitlines() if t.startswith('HardwareCorrupted:')))

if __name__=='__main__':
    try:main()
    except (OSError,RuntimeError,subprocess.SubprocessError) as ex:
        print('diamondhill-hwpoison failed:',ex,file=sys.stderr)
        raise SystemExit(1)
