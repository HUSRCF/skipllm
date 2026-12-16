"""Build the requested DiamondHill-only 129-page replacement from the deployed 16-page kit."""
import hashlib, csv, json, runpy
from collections import defaultdict
from pathlib import Path
old=Path('hwpoison16')
new=Path('hwpoison129')
new.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def replace(s,a,b):
    if s.count(a)!=1:raise ValueError(a)
    return s.replace(a,b)
for line in (old/'SHA256SUMS').read_text().splitlines():
    h,p=line.split()
    if sha(old/p)!=h:raise ValueError(p)
source=Path('memory-history-20261216/pages.tsv')
assert sha(source)=='4d608d2b7d6722d8d7f030818edc6ec2341e39e9a2c7e414c2b648ff5ca4ba92'
old_pfns=runpy.run_path(str(old/'diamondhill-hwpoison.py'))['PFNS']
known=defaultdict(set)
history={}
for item in csv.DictReader(source.open(),delimiter='\t'):
    p=int(item['PFN'],16)
    k=tuple(int(item[n]) for n in ('MC','csrow','channel'))
    known[k].add(p)
    history[p]=int(item['UE'])
assert sum(history.values())==148 and len(history)==27
areas=[(0,0x3f04fc0,32),(0,0x4844e80,32),(0,0x679c6ff,1),(1,0x13527de0,32),(1,0x14dffd80,32)]
all_pages={p:n for n,first,size in areas for p in range(first,first+size)}
assert all(start%32==0 for n,start,size in areas if size==32)
assert len(all_pages)==129 and set(history)<=set(all_pages)
assert all(all_pages[p]==k[0] for k,values in known.items() for p in values)
assert all(all_pages[p]==n for n,vs in old_pfns.items() for p in vs)
assert all(p in history for pages in old_pfns.values() for p in pages)
plan='node\tPFN\tphysical_base\tin_16\tprior_UE_count\n'
for p,n in sorted(all_pages.items()):
    plan+=f'{n}\t{p:#x}\t{p*4096:#x}\t{int(p in old_pfns[n])}\t{history.get(p,0)}\n'
(new/'targets.tsv').write_text(plan)
desc='Reapply and verify 129 DiamondHill pages (27 historical UE, 102 precautionary)'
prev='Reapply and verify 16 DiamondHill page retirements (one precautionary)'
service='diamondhill-hwpoison.service'
prog='diamondhill-hwpoison.py'
(new/service).write_text(replace((old/service).read_text(),prev,desc))
s=(old/prog).read_text()
s=s[:s.index('PFNS = ')] + '''# Fixed 4 KiB PFNs. Each inclusive 32-page range is 128 KiB.
PFNS = {
    0: (*range(0x3f04fc0,0x3f04fe0), *range(0x4844e80,0x4844ea0), 0x679c6ff),
    1: (*range(0x13527de0,0x13527e00), *range(0x14dffd80,0x14dffda0)),
}
''' + s[s.index('MACHINE = '):]
s=s.replace('sixteen-page','129-page').replace(prev,desc).replace('==16,','==129,').replace('16 PFNs','129 PFNs')
s=replace(s,'    if write and pending:', '''    if write and pending:
        require(not any(before[p] & (1<<17) for p in pending),'HugeTLB page in target list. No writes attempted.')''')
s=replace(s,'''                if pfn == 0x3f04fdb:
                    require(not flags & (1 << 17), 'Precautionary PFN is backed by HugeTLB. No forced retirement.')''',"""                require(not flags & (1<<17), 'Target became HugeTLB. No forced retirement.')""")
s=replace(s,"    message=('%#x\\n'%(4096*pfn)).encode('ascii')",'''    require(any(pfn in pages for pages in PFNS.values()), 'refusing out-of-scope PFN')
    message=('%#x\\n'%(4096*pfn)).encode('ascii')''')
(new/prog).write_text(s)
s=(old/'upgrade-16.py').read_text().replace('15-to-16','16-to-129')
for target,f in [('PROGRAM',prog),('UNIT',service)]:
    line=next(x for x in s.splitlines() if x.startswith(' ('+target+','))
    assert sha(old/f) in line
    s=replace(s,line,line[:line.index(',(')]+",('"+sha(old/f)+"',),'"+sha(new/f)+"',"+line[line.rindex(',0o')+1:])
s=replace(s,"def invoke(action):\n    run('/usr/bin/python3','-I','-S','-B','-u',str(PROGRAM),action)",'''def invoke(action):
    cmd=['/usr/bin/python3','-I','-S','-B','-u',str(PROGRAM),action]
    result=subprocess.run(cmd,env=ENV,timeout=130,stdout=subprocess.PIPE,text=True)
    for line in result.stdout.splitlines():
        if not line.startswith('PFN ') or not line.endswith(' HWPOISON'):print(line)
    result.check_returncode()''')
s=replace(s,'        except BaseException:',"""        except BaseException:
            print('Service update failed. See journalctl -b -u diamondhill-hwpoison.service. Existing HWPOISON flags will not be cleared.')""")
(new/'upgrade-129.py').write_text(s)
s=(old/'check-installed.py').read_text().replace('16/16','129/129').replace('all 16 HW','all 129 HW')
s=replace(s,"wanted=set(service['topology']())","""wanted=set(service['topology']())
from collections import Counter
verify(Counter(entries)==Counter((hex(p),hex(p*4096)) for p in list(wanted)*2),'Expected each PFN exactly twice in this invocation')""")
(new/'check-installed.py').write_text(s)
s=(old/'check-host-16.py').read_text()
expect='    # Allow exact historical controller/csrow/channel matches only. New faults still require review.\n    expected={\n'
for k,values in sorted(known.items()):expect+='        '+str(k)+':{'+','.join(hex(p) for p in sorted(values))+'},\n'
expect+='    }\n'
s=s[:s.index('    expected=')]+expect+s[s.index('    pattern='):]
s='\n'.join(l for l in s.splitlines() if 'First UE on precautionary' not in l)+'\n'
s=s.replace('hwpoison-20261216-16','hwpoison-20261216-129').replace('16-PFN','129-PFN').replace('16-page','129-page')
for f in ['check-installed.py',prog]:s=s.replace(sha(old/f),sha(new/f))
(new/'check-host-129.py').write_text(s)
s=(old/'test-service.py').read_text()
s=s[:s.index("assert ns['PFNS']")]+'''import csv
with (D/'targets.tsv').open() as f:
    rows=list(csv.DictReader(f,delimiter='\\t'))
expected={int(r['PFN'],16):int(r['node']) for r in rows}
assert len(rows)==len(expected)==129
assert {p:n for n,pages in ns['PFNS'].items() for p in pages}==expected
assert all(int(r['PFN'],16)*4096==int(r['physical_base'],16) for r in rows)
assert len(ns['PFNS'][1])==64 and len(ns['PFNS'][0])==65
assert ns['UNIT']==(D/ns['NAME']).read_text()
assert sum(int(r['prior_UE_count'])>0 for r in rows)==27
assert sum(int(r['prior_UE_count']) for r in rows)==148
''' +s[s.index('pages=sum'):]
s=s.replace('16 exact','129 exact')
s=s[:s.index('old={p:hp for p in pages}')]+'''previous={int(r['PFN'],16) for r in rows if int(r['in_16'])}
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
    return f'Deferred error, no action required.\\\\nEDAC MC0: 1 UE on mc#0csrow#2channel#{ch} (csrow:2 channel:{ch} page:{pfn:#x} offset:0x0 grain:64)'
with contextlib.redirect_stdout(io.StringIO()):
    aud['inspect'](event(0x3f04fdb),[1,0])
    should_fail(lambda:aud['inspect'](event(0x3f04fc0),[1,0]))
    should_fail(lambda:aud['inspect'](event(0x3f04fdb,3),[1,0]))
print('PASS: new UE on precautionary PFN or wrong channel flagged')
'''
(new/'test-service.py').write_text(s)
for f in new.glob('*.py'):compile(f.read_text(),str(f),'exec')
(new/'SHA256SUMS').write_text(''.join(sha(f)+'  '+f.name+'\n' for f in sorted(new.iterdir()) if f.name!='SHA256SUMS'))
