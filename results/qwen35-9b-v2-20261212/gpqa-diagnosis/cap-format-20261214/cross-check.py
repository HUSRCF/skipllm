"""Join the independent Sol tags with locked item-level diagnostics by exact ID."""
from inputs import *
from collections import Counter, defaultdict
import csv
review=D/'sol-review'
with (review/'per-item.csv').open() as f:
    records=list(csv.DictReader(f))
with (P/'items.csv').open() as f:
    x={(r['arm'],r['id']):r for r in csv.DictReader(f)}
check(len(records)==len(set(r['id'] for r in records))==61,'coverage')
ids={r['id'] for r in roster()}
check(set(x)=={(a,i) for a in arms for i in ids},'results')
base={k:raw(k) for k in ['four-v1','four-v2']}
def direction(i):
    a=x['four-v1',i];b=x['four-v2',i]
    if a['512_official']>b['512_official']:return '退步'
    if a['512_official']<b['512_official']:return '改善'
    if b['512_state']=='non_letter':return '其他非字母'
check({r['id'] for r in records}=={i for i in ids if direction(i)},'roster')
by=defaultdict(Counter)
for r in records:
    i=r['id'];check(direction(i)==r['方向'],'direction')
    for k in ('v1','v2'):
        check(base['four-'+k][i]['finish_reason']==r[k+'_finish_reason'],'stop')
    a='four-v1' if direction(i)=='改善' else 'four-v2'
    row=x[a,i]
    check(row['512_official']=='0','selected failed side')
    by[(direction(i),r['類別'])].update(n=1,letter512=int(row['512_letter']),forced512=int(row['512_deadline']),
       free1024=int(row['1024_official']),letter1024=int(row['1024_letter']),forced1024=int(row['1024_deadline']),
       still_running=int(row['1024_state']=='length'))
data=[{'group':k[0],'tag':k[1],**dict(v)} for k,v in by.items()]
write(P/'joint-audit.json',dict(sol_sha=sha(review/'per-item.csv'),items_sha=sha(P/'items.csv'),rows=data))
report=['# Sol 逐題標註與 GPU 結果交叉核對','',
'先以 GPT-6.2 Sol 獨立判讀 512 上限的原始回答，未看追加生成或限制字母的結果。再按題目 ID 對齊 61 份標註及兩次實測。標註反映單一模型的語義判讀，有誤判可能。','',
'表內每列追蹤原來失分的一方。退步與其他非字母列看四檔 v2，改善列看四檔 v1。每欄是獨立計分的答對數，不能相加。「收尾」包含已正常停止的字母約束以及對未停止回答強制補上末行。','',
'| 方向 | 原始標註 | 題數 | 512 限字母 | 512 收尾 | 1024 自然 | 1024 限字母 | 1024 收尾 | 1024 仍截斷 |',
'|---|---|---:|---:|---:|---:|---:|---:|---:|']
for y in sorted(data,key=lambda r:(['退步','改善','其他非字母'].index(r['group']),-r['n'])):
    report.append('| '+' | '.join(str(y[k]) for k in ['group','tag','n','letter512','forced512','free1024','letter1024','forced1024','still_running'])+' |')
report+=['','原始標註見 [Sol 核查](../sol-review/README.md)。整體統計見 [GPU 複查](README.md)。','']
(P/'joint-audit.md').write_text('\n'.join(report))
