"""Read-only checks. A kernel-recovered fourteenth page is valid for this boot only."""
from pathlib import Path
import subprocess as sp,hashlib,os,sys
def must(b,msg):
    if not b:raise SystemExit(msg)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def call(f,*args):sp.run(['/usr/bin/python3','-I','-S','-B',str(f),*args],check=True)
def main():
    current=sha('/usr/local/sbin/diamondhill-hwpoison')
    if current==sha('hwpoison14/diamondhill-hwpoison.py'):
        call('hwpoison14/check-host-14.py')
    else:
        # Preserve proof from the installed 13-page service and independently require
        # the exact MC0 event, a successful recovery and its page count in this boot.
        must(current=='dbdaf1c4f2a05e79f324914e73312f64c3081639c6865838ecdee10806b81e11','unexpected deployment')
        must(Path('/proc/sys/kernel/random/boot_id').read_text().strip()=='fca7475f-806a-448a-8e75-b35bd8822ffb','14-PFN service required after reboot')
        v=Path.home()/'diamondhill-hwpoison-20261216/check-installed.py'
        must(sha(v)=='42bcfae49eac4b3acfabf2af652b64c02751de84446d4c6135cfc13deb403d29' and sha(v.with_name('diamondhill-hwpoison.py'))==current,'unexpected verifier')
        call(v)
        call('hwpoison14/check-host-14.py','--events-only')
        log=sp.check_output(['/usr/bin/journalctl','-k','-b','-q','--no-pager','-o','cat'],text=True)
        for msg in ['EDAC MC0: 1 UE on mc#0csrow#2channel#1 (csrow:2 channel:1 page:0x3f04fc7 offset:0x2c0 grain:64)',
                    'Memory failure: 0x3f04fc7: Sending SIGBUS to python:242754 due to hardware memory corruption',
                    'Memory failure: 0x3f04fc7: recovery action for dirty LRU page: Recovered']:
            must(log.count(msg)==1,'missing or repeated 14th-page incident evidence')
        must(int(Path('/proc/meminfo').read_text().split('HardwareCorrupted:')[1].split()[0])==56,'unexpected hardware-corrupted memory')
        for n in range(2):
            t=Path('/sys/devices/system/node')/f'node{n}/memory_failure'
            must(int((t/'total').read_text())==int((t/'recovered').read_text())==(2 if n==0 else 0),'memory recovery changed')
        print('This boot only: 13 page flags verified by unit plus kernel recovery for PFN 0x3f04fc7. Persistent 14th page pending sudo.')
    counts=[int(f.read_text()) for f in sorted(Path('/sys/devices/system/edac/mc').glob('mc*/ue_count'))]
    if Path('/proc/sys/kernel/random/boot_id').read_text().strip()=='fca7475f-806a-448a-8e75-b35bd8822ffb':
        must(counts==[5,16],'new UE since registration')
    print('EDAC',counts,flush=True)
if __name__=='__main__':main()
