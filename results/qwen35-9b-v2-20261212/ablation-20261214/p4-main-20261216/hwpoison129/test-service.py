import runpy,contextlib,io,os,tempfile
from pathlib import Path
from unittest.mock import patch
from subprocess import run
D=Path(__file__).resolve().parent
ns=runpy.run_path(str(D/'diamondhill-hwpoison.py'))
import csv
with (D/'targets.tsv').open() as f:
    rows=list(csv.DictReader(f,delimiter='\t'))
expected={int(r['PFN'],16):int(r['node']) for r in rows}
assert len(rows)==len(expected)==129
assert {p:n for n,pages in ns['PFNS'].items() for p in pages}==expected
assert all(int(r['PFN'],16)*4096==int(r['physical_base'],16) for r in rows)
assert len(ns['PFNS'][1])==64 and len(ns['PFNS'][0])==65
assert ns['UNIT']==(D/ns['NAME']).read_text()
assert sum(int(r['prior_UE_count'])>0 for r in rows)==27
assert sum(int(r['prior_UE_count']) for r in rows)==148
pages=sum(ns['PFNS'].values(),())
hp=ns['HWPOISON']; nop=ns['NOPAGE']
s={p:0 for p in pages}
written=[]
def fake(p):
    s[p]=hp;written.append(p)
def apply(w):
    ns['process'](pages,s.__getitem__,w)
def should_fail(fn):
    try:fn()
    except RuntimeError:return
    raise AssertionError('did not fail')
with contextlib.redirect_stdout(io.StringIO()),patch('time.sleep'):
    should_fail(lambda:apply(None))
    s[pages[-1]]=nop
    should_fail(lambda:apply(fake))
    assert written==[]
    s[pages[-1]]=hp
    apply(fake);apply(None);apply(fake)
    assert written==list(pages[:-1])
    s[pages[2]]=0
    should_fail(lambda:apply(lambda x:None))
    retry=[]
    def flaky(p):
        retry.append(p)
        if len(retry)>1:fake(p)
    apply(flaky);assert retry==[pages[2]]*2
    fake_dmi=''.join('Handle 0x0000, DMI type 17, 92 bytes\nMemory Device\n\tLocator: P1-%d\n\tSize: 32 GB\n\tSerial Number: x%d\n\n'%(i,i) for i in range(32))
    a=ns['dimm_hash'](fake_dmi)
    assert a!=ns['dimm_hash'](fake_dmi.replace('x11','y11'))
    should_fail(lambda:ns['dimm_hash'](fake_dmi.split('Handle')[1]))
    assert a==ns['dimm_hash'](fake_dmi.replace('Handle 0x0000','Handle 0x0022'))
print('PASS: 129 exact PFNs, no-page rejection before write, read-only check, idempotence, retry, partial failure, DIMM identity changes')
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/ns['NAME']
    f.write_text(ns['UNIT'])
    run(['/usr/bin/systemd-analyze','verify',str(f)],check=True)
print('PASS: systemd-analyze verify')

previous={int(r['PFN'],16) for r in rows if int(r['in_16'])}
assert previous==set(range(0x3f04fc3,0x3f04fe0,4))|set(range(0x13527de1,0x13527e00,4))
old={p:hp if p in previous else 0 for p in pages}
calls=[]
def retired(p):
    calls.append(p)
    old[p]|=hp
with contextlib.redirect_stdout(io.StringIO()),patch('time.sleep'):
    ns['process'](pages,old.__getitem__,retired)
    ns['process'](pages,old.__getitem__,retired)
    ns['process'](pages,old.__getitem__)
    assert len(calls)==113 and set(calls)==set(pages)-previous
    old[pages[0]]=0
    old[pages[-1]]=1<<17
    should_fail(lambda:ns['process'](pages,old.__getitem__,retired))
    assert len(calls)==113
    should_fail(lambda:ns['retire'](0x3f04fbf))
print('PASS: 16 existing, 113 new, no unintended writes, HugeTLB and address guards')
aud=runpy.run_path(str(D/'check-host-129.py'))
def event(pfn,ch=1):
    return f'Deferred error, no action required.\\nEDAC MC0: 1 UE on mc#0csrow#2channel#{ch} (csrow:2 channel:{ch} page:{pfn:#x} offset:0x0 grain:64)'
with contextlib.redirect_stdout(io.StringIO()):
    aud['inspect'](event(0x3f04fdb),[1,0])
    should_fail(lambda:aud['inspect'](event(0x3f04fc0),[1,0]))
    should_fail(lambda:aud['inspect'](event(0x3f04fdb,3),[1,0]))
print('PASS: new UE on precautionary PFN or wrong channel flagged')
