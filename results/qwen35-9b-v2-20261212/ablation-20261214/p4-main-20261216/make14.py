from pathlib import Path
import hashlib
old=Path('../incident-20261216/hwpoison')
new=Path('hwpoison14')
def h(f):return hashlib.sha256(f.read_bytes()).hexdigest()
for line in (old/'SHA256SUMS').read_text().splitlines():
    x,p=line.split()
    assert h(old/p)==x
for p in ['diamondhill-hwpoison.service','diamondhill-hwpoison.py','test-service.py','check-installed.py']:
    text=(old/p).read_text()
    if p=='test-service.py':text=text.replace('old[0x3f04fd3]', 'old[0x3f04fc7]').replace('calls==[0x3f04fd3]', 'calls==[0x3f04fc7]')
    text=text.replace('0x3f04fc3,', '0x3f04fc3,0x3f04fc7,').replace('==13,','==14,').replace('13 PFN','14 PFN').replace('13 known','14 known').replace('13/13','14/14').replace('all 13 HW','all 14 HW').replace('13 exact','14 exact')
    (new/p).write_text(text)
p='upgrade-13.py'
u=(old/p).read_text().replace('12-to-13','13-to-14')
for f,before in [('diamondhill-hwpoison.py','b9a070af23063a18c61cee93669bcb7994073cec136ef43e1a706ee6e8c56126'),('diamondhill-hwpoison.service','00aef5ea0c5094cf41255688888515e48a2e60db0397182eef82a6aeae338bf5')]:
    u=u.replace(h(old/f),h(new/f)).replace(before,h(old/f))
(new/'upgrade-14.py').write_text(u)
s=Path('check-host-13.py').read_text().replace('0x3f04fc3,','0x3f04fc3,0x3f04fc7,').replace('hwpoison-20261216','hwpoison-20261216-14').replace('13-page','14-page').replace('13-PFN','14-PFN')
for f in ['check-installed.py','diamondhill-hwpoison.py']:s=s.replace(h(old/f),h(new/f))
(new/'check-host-14.py').write_text(s)
(new/'SHA256SUMS').write_text(''.join(h(p)+'  '+p.name+'\n' for p in sorted(new.iterdir()) if p.name!='SHA256SUMS'))
