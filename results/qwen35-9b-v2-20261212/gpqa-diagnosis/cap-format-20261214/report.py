from inputs import *
import csv
from collections import Counter
A=read(P/'summary.json')
check(A['script_sha256']==sha(P/'score-diagnostic.py') and A['plan_sha256']==sha(P/'plan.json'),'analysis version')
B=A['all'];Z=B['arms']
names={'four-v1':'四檔 v1','four-v2':'四檔 v2','native-v1':'Native32 v1','native-v2':'Native32 v2'}
def pct(n,m=198):return f'{100*n/m:.2f}%'
def point(n):return f'{n}（{pct(n)}）'
def gap(x):
    lo,hi=x['ci95_pp']
    return f"{x['delta']:+d} 題，{x['delta_pp']:+.2f} pp，95% CI [{lo:+.2f}, {hi:+.2f}]"
def win(x):
    return f"{x['gain']} / {x['loss']}"
r=[]
def add(*x): r.extend(x)
add('# GPQA-Diamond 全深診斷','',
    '原始分數、權重與題目順序全部保留。四組均為 Qwen3.5-9B、32 層、RTX 4090、單題貪心生成、BF16、關閉思考。v1 四檔以 4090 複測值為起點。以下結果只供事後診斷，不能作為未接觸測試集的模型選擇依據。','',
    '## 主要結果','',
    '每格顯示 198 題中答對的題數及百分比。自然生成沿用正式判分器。限制字母只在模型已自行結束、且已寫出答案標記時介入。強制收尾另對仍截斷的回答保留最後三個 token 寫入換行、標記及 A–D 中最高分的字母，可能猜對。','',
    '| 模型 | 512 自然 | 1024 自然 | 512 限字母 | 1024 限字母 | 512 限字母並收尾 | 1024 限字母並收尾 |',
    '|---|---:|---:|---:|---:|---:|---:|')
for k in names:
    row=[point(Z[k][cap]['scores'][m]) for m in ('official','letter','deadline') for cap in ('512','1024')]
    add('| '+names[k]+' | '+' | '.join(row)+' |')
add('','## 生成長度','',
    '| 模型 | 原截斷 | 續寫後正常停止 | 仍截斷 | 續寫新增答對 | 新增正確率（原截斷題） | 新增 token 合計 |',
    '|---|---:|---:|---:|---:|---:|---:|')
for k in names:
    a=Z[k];n=a['512']['counts']['length'];b=a['recoveries']['official']
    add(f"| {names[k]} | {n} | {a['newly_ended']} | {a['1024']['counts'].get('length',0)} | {b} | {pct(b,n)} | {a['extra_tokens']:,} |")
add('','## 末行選項','',
    '「正解文字」要求原末行與唯一正確選項內容逐字相等，只移除兩端空白。此標籤只供事後統計。選字母時模型看不到解答，依自身四個字母的 logits 決定。','',
    '| 模型 | 上限 | 已停但非字母 | 其中原為正解文字 | 其中改對字母 | 全部限字母淨增 | 截斷強制收尾額外淨增 |',
    '|---|---:|---:|---:|---:|---:|---:|')
for k in names:
    for c in ['512','1024']:
        x=Z[k][c]
        add(f"| {names[k]} | {c} | {x['non_letter']} | {x['correct_option_text']} | {x['literal_and_letter_correct']} | {x['format_effect']['delta']:+d} | {x['deadline_effect_on_top_of_format']['delta']:+d} |")
add('','## 配對檢查','',
    '後者減前者，按題目 ID 配對。95% 區間以 50,000 次配對 bootstrap 估計。雙側精確 McNemar 檢定未做多重比較校正。各條件的 198 題相同。','',
    '| 試驗條件 | 比較 | 得分 / 失分 | 淨變化 | McNemar p |',
    '|---|---|---:|---:|---:|')
for m,what in [('official','自然'),('letter','限字母'),('deadline','限字母並收尾')]:
    for c in ['512','1024']:
        for label,x in B['paired'][c+'_'+m].items():
            f,t=label.split('__')
            add(f"| {c} {what} | {names[f]} → {names[t]} | {win(x)} | {gap(x)} | {x['p']:.4g} |")
add('','## 依原提示長度分層','',
    '依原報告的 218.5 token 中位數切成兩組，各 99 題。只有提示長度資訊，無法由此判定題目難度或學科。','',
    '| 提示 | 模型 | 512 答對 | 1024 答對 | 1024 限字母答對 | 512 截斷 | 1024 截斷 |',
    '|---|---|---:|---:|---:|---:|---:|')
for sl,lab in [('short','短'),('long','長')]:
    for k in names:
        a=A[sl]['arms'][k]
        add(f"| {lab} | {names[k]} | {a['512']['scores']['official']} | {a['1024']['scores']['official']} | {a['1024']['scores']['letter']} | {a['512']['counts'].get('length',0)} | {a['1024']['counts'].get('length',0)} |")
add('','## 完整性與複現','',
    '計分器已重新核對全部 792 個原始分數。保留原始合法輸出的 586 筆，因其貪心選出的字母已是允許集合的最大值。對其餘 206 筆逐 token 重建快取，保留原答題前綴，只有 181 筆長度停止的輸出會續寫。達 1024 時仍未停止者沿用截斷零分。','',
    f"重播時共有 {sum(a['changed_prefix_rows'] for a in Z.values())} 筆前綴出現首選 token 不同，合計 {sum(a['total_argmax_mismatches'] for a in Z.values())} 個位置。回答內容與金標未寫入本報告或逐題 CSV。",'',
    '1. [封存設定](plan.json) 與 [權重及分片 SHA256](inventory.json)。',
    '2. [完整統計](summary.json) 與 [逐題結果](items.csv)。CSV 的 official 欄使用原評分規則，letter 與 deadline 欄為附加診斷。',
    '3. 可在本目錄用 `bash score.sh && python -B report.py` 由已落盤的診斷輸出重建彙總，不需 GPU。','')
temp=P/'README.tmp'
temp.write_text('\n'.join(r));temp.replace(P/'README.md')
