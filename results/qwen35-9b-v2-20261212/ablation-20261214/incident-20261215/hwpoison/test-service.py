import runpy,contextlib,io,os,tempfile
from pathlib import Path
from unittest.mock import patch
from subprocess import run
D=Path(__file__).resolve().parent
ns=runpy.run_path(str(D/'diamondhill-hwpoison.py'))
old=runpy.run_path(str(D/'restore-12.py'))
assert ns['PFNS']==old['PFNS_BY_NODE']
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
print('PASS: 12 exact PFNs, no-page rejection before write, read-only check, idempotence, retry, partial failure, DIMM identity changes')
with tempfile.TemporaryDirectory() as d:
    f=Path(d)/ns['NAME']
    f.write_text(ns['UNIT'])
    run(['/usr/bin/systemd-analyze','verify',str(f)],check=True)
print('PASS: systemd-analyze verify')
