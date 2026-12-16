from pathlib import Path
import hashlib
old=Path('hwpoison14')
before=Path('../incident-20261216/hwpoison')
new=Path('hwpoison15')
def h(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for d in [old,before]:
    for line in (d/'SHA256SUMS').read_text().splitlines():
        x,p=line.split()
        assert h(d/p)==x
for p in ['diamondhill-hwpoison.service','diamondhill-hwpoison.py','test-service.py','check-installed.py']:
    text=(old/p).read_text().replace('0x3f04fc7,','0x3f04fc7,0x3f04fcb,').replace('==14,','==15,').replace('14 PFN','15 PFN').replace('14 known','15 known').replace('14/14','15/15').replace('all 14 HW','all 15 HW').replace('14 exact','15 exact')
    if p=='test-service.py':
        text=text.replace('old[0x3f04fc7]=0','old[0x3f04fc7]=old[0x3f04fcb]=0').replace('calls==[0x3f04fc7]', 'calls==[0x3f04fc7,0x3f04fcb]').replace('newly enrolled PFN written','two newly enrolled PFNs written')
    (new/p).write_text(text)
u=(old/'upgrade-14.py').read_text().replace('13-to-14','13/14-to-15')
for f in ['diamondhill-hwpoison.py','diamondhill-hwpoison.service']:
    pair="'"+h(before/f)+"','"+h(old/f)+"'"
    assert pair in u
    u=u.replace(pair,"("+pair+"),'"+h(new/f)+"'")
u=u.replace('sha(old) in (before,after)','sha(old) in (*before,after)')
(new/'upgrade-15.py').write_text(u)
s=(old/'check-host-14.py').read_text().replace('0x3f04fc7,','0x3f04fc7,0x3f04fcb,').replace('hwpoison-20261216-14','hwpoison-20261216-15').replace('14-page','15-page').replace('14-PFN','15-PFN')
for f in ['check-installed.py','diamondhill-hwpoison.py']:s=s.replace(h(old/f),h(new/f))
(new/'check-host-15.py').write_text(s)
(new/'SHA256SUMS').write_text(''.join(h(p)+'  '+p.name+'\n' for p in sorted(new.iterdir()) if p.name!='SHA256SUMS'))
