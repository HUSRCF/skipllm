"""Verify known isolated pages, check for new kernel or PCIe faults."""
import hashlib,re,subprocess
from pathlib import Path
def check(t,msg):
    if not t: raise RuntimeError(msg)
check_file=Path.home()/'diamondhill-hwpoison-20261215/check-installed.py'
check(hashlib.sha256(check_file.read_bytes()).hexdigest()=='056eb1d2ed0068ff4fa1efb529fefdeaee5a7f1a66d4f4a77d62d8cf562295d1','page checker integrity')
subprocess.run(['/usr/bin/python3','-I','-B','-S',str(check_file)],check=True)
counts=[int(p.read_text()) for p in sorted(Path('/sys/devices/system/edac/mc').glob('mc[0-9]*/ue_count'))]
events=subprocess.check_output(['journalctl','-q','-k','-b','0','--no-pager','-o','cat'],text=True)
pages=re.findall(r'EDAC MC1: 1 UE on mc#1csrow#1channel#7 \(csrow:1 channel:7 page:(0x[0-9a-f]+) ',events)
print('EDAC',counts,'unique UE PFNs',sorted(set(pages)))
check(counts==[0,len(pages)] and set(pages)<={hex(p) for p in range(0x13527de1,0x13527dfe,4)},'unaccounted UE')
check(events.count('Deferred error, no action required.')==len(pages),'unmatched deferred events')
check(not re.search('PCIe Bus Error|GPU reset|AER:.*(?:fatal|error)|PCI error: detected|Memory failure:.*(failed|killing)|uncorrected error',events,re.I),'new platform fault')
for bdf in ['a0:03.1','a1:00.0','ae:00.0','b3:00.0','14:00.0']:
    dev=Path('/sys/bus/pci/devices/0000:'+bdf)
    for cls in ['fatal','nonfatal']:
        check('TOTAL_ERR_'+cls.upper()+' 0' in (dev/('aer_dev_'+cls)).read_text().splitlines(),'AER '+bdf)
    check((dev/'current_link_width').read_text().strip()=='16','link width '+bdf)
