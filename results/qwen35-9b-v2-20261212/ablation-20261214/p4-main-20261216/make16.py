"""Enroll exactly one precautionary page on the reviewed 15-page DiamondHill installation."""
from pathlib import Path
import hashlib, runpy
old=Path('hwpoison15')
new=Path('hwpoison16')
new.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replace(text,before,after):
    if text.count(before)!=1:raise RuntimeError(before)
    return text.replace(before,after)
for line in (old/'SHA256SUMS').read_text().splitlines():
    h,p=line.split()
    assert sha(old/p)==h
for p in ['diamondhill-hwpoison.py','diamondhill-hwpoison.service','test-service.py','check-installed.py']:
    t=(old/p).read_text().replace('15 known DiamondHill memory page retirements','16 DiamondHill page retirements (one precautionary)')
    if p.endswith('hwpoison.py'):
        t=replace(t,'Fixed thirteen-page','Fixed sixteen-page')
        t=replace(t,'0x3f04fd7, 0x3f04fdf','0x3f04fd7, 0x3f04fdb, 0x3f04fdf')
        t=t.replace('0x3f04fc3,0x3f04fc7,0x3f04fcb,','0x3f04fc3, 0x3f04fc7, 0x3f04fcb,')
        t=replace(t,'    0: (0x3f04fc3,','    # NUMA0 PFN 0x3f04fdb is precautionary, based on spacing only.\n    0: (0x3f04fc3,')
        t=replace(t,'==15,','==16,').replace('15 PFNs','16 PFNs')
        t=replace(t,'                if flags & HWPOISON:continue','''                if flags & HWPOISON:continue
                if pfn == 0x3f04fdb:
                    require(not flags & (1 << 17), 'Precautionary PFN is backed by HugeTLB. No forced retirement.')''')
    elif p=='test-service.py':
        t=replace(t,'0x3f04fd7,0x3f04fdf','0x3f04fd7,0x3f04fdb,0x3f04fdf')
        t=replace(t,'old[0x3f04fc7]=old[0x3f04fcb]=0','old[0x3f04fdb]=0')
        t=replace(t,'assert calls==[0x3f04fc7,0x3f04fcb]','assert calls==[0x3f04fdb]')
        t=t.replace('the two newly enrolled PFNs','the single precautionary PFN').replace('15 exact','16 exact')
        t+='''
assert ns['UNIT']==(D/ns['NAME']).read_text()
old[0x3f04fdb]=1<<17
with contextlib.redirect_stdout(io.StringIO()):
    should_fail(lambda:ns['process'](pages,old.__getitem__,retired))
assert calls==[0x3f04fdb]
assert 0x3f04fdb*4096==0x3f04fdb000
print('PASS: exact address and HugeTLB refusal')
'''
    elif p=='check-installed.py':
        t=t.replace('15/15','16/16').replace('all 15 HW','all 16 HW')
    (new/p).write_text(t)
u=(old/'upgrade-15.py').read_text().replace('13/14-to-15','15-to-16')
for target,f in [('PROGRAM','diamondhill-hwpoison.py'),('UNIT','diamondhill-hwpoison.service')]:
    line=next(x for x in u.splitlines() if x.startswith(' ('+target+','))
    assert sha(old/f) in line
    u=replace(u,line,line[:line.index(',(')]+",('"+sha(old/f)+"',),'"+sha(new/f)+"',"+line[line.rindex(',0o')+1:])
# Only accept a consistent 15-page or 16-page installation.
u=replace(u,'    return prepared',"""    check(len({old==new for p,old,new,mode in prepared})==1,'inconsistent deployed pair')
    return prepared""")
(new/'upgrade-16.py').write_text(u)
s=(old/'check-host-15.py').read_text().replace('hwpoison-20261216-15','hwpoison-20261216-16').replace('15-page','16-page').replace('15-PFN','16-PFN')
# Don't silently classify an actual new UE on the precautionary PFN as an old known event.
s=replace(s,'    seen=[[],[]]',"""    seen=[[],[]]
    check(not re.search(r'page:0x0*3f04fdb\\b', events, re.I), 'First UE on precautionary PFN 0x3f04fdb requires review')""")
for f in ['check-installed.py','diamondhill-hwpoison.py']:s=s.replace(sha(old/f),sha(new/f))
(new/'check-host-16.py').write_text(s)
for f in new.glob('*.py'):compile(f.read_text(),str(f),'exec')
orig=runpy.run_path(str(old/'diamondhill-hwpoison.py'))['PFNS']
curr=runpy.run_path(str(new/'diamondhill-hwpoison.py'))['PFNS']
assert orig[1]==curr[1] and set(curr[0])==set(orig[0])|{0x3f04fdb}
(new/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(new.iterdir()) if f.name!='SHA256SUMS'))
