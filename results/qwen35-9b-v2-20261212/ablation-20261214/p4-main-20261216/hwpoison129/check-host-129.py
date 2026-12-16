"""Read-only deployment and machine health check. No work on GPUs or PFNs."""
from pathlib import Path
import re, subprocess, hashlib, sys
def check(ok, text):
    if not ok: raise RuntimeError(text)
def inspect(events, counts):
    # Allow exact historical controller/csrow/channel matches only. New faults still require review.
    expected={
        (0, 0, 4):{0x679c6ff},
        (0, 2, 1):{0x3f04fc3,0x3f04fc7,0x3f04fcb,0x3f04fcf,0x3f04fd3,0x3f04fd7,0x3f04fdb,0x3f04fdf},
        (0, 3, 4):{0x4844e80,0x4844e84,0x4844e88,0x4844e8c,0x4844e90,0x4844e9c},
        (1, 1, 0):{0x14dffd81,0x14dffd85,0x14dffd8d,0x14dffd91},
        (1, 1, 7):{0x13527de1,0x13527de5,0x13527de9,0x13527ded,0x13527df1,0x13527df5,0x13527df9,0x13527dfd},
    }
    pattern=r'EDAC MC(\d+): 1 UE on mc#\1csrow#(\d+)channel#(\d+) \(csrow:\2 channel:\3 page:(0x[0-9a-f]+) '
    seen=[[],[]]
    for a,b,c,pfn in re.findall(pattern,events):
        v=int(pfn,16)
        check(v in expected.get((int(a),int(b),int(c)),()),'Unreviewed UE PFN: '+pfn)
        seen[int(a)].append(pfn)
    check(list(map(len,seen))==counts,'Unaccounted EDAC errors')
    check(events.count('Deferred error, no action required.')==sum(counts),'Unexpected deferred event')
    check(not re.search(r'PCIe Bus Error|GPU reset|AER:.*(?:fatal|error)|PCI error: detected|Memory failure:.*(failed|killing)|uncorrected error',events,re.I),'Platform fault')
    print('UE counts',counts,'distinct PFNs by controller',[sorted(set(t)) for t in seen])
def main():
    check(sys.argv[1:] in ([],['--events-only']),'Unknown flag')
    if not sys.argv[1:]:
        d=Path.home()/'diamondhill-hwpoison-20261216-129'
        for name,sha in [('check-installed.py','f977b6abfec5d70f8bce75dca51807e2d32ea70d111273ff8668adc7eb910f07'),('diamondhill-hwpoison.py','f907790cdad30431f7d3ffd693e160692c84324f61da58cfe452ba9d1540b206')]:
            check(hashlib.sha256((d/name).read_bytes()).hexdigest()==sha,'Unexpected artifact '+name)
        subprocess.run(['/usr/bin/python3','-I','-S','-B',str(d/'check-installed.py')],check=True)
    events=subprocess.check_output(['/usr/bin/journalctl','-q','-k','-b','0','--no-pager','-o','cat'],text=True)
    counts=[int(p.read_text()) for p in sorted(Path('/sys/devices/system/edac/mc').glob('mc[0-9]*/ue_count'))]
    inspect(events,counts)
    for bdf in ['a0:03.1','a1:00.0','ae:00.0','b3:00.0','14:00.0']:
        dev=Path('/sys/bus/pci/devices/0000:'+bdf)
        for cls in ('fatal','nonfatal'):
            check('TOTAL_ERR_'+cls.upper()+' 0' in (dev/('aer_dev_'+cls)).read_text().splitlines(),'AER '+bdf)
        check((dev/'current_link_width').read_text().strip()=='16','link width '+bdf)
    if sys.argv[1:]:print('Log audit only. No assertion of 129-PFN persistence.')
    else:print('129-page service and platform verification passed.')
if __name__=='__main__':main()
