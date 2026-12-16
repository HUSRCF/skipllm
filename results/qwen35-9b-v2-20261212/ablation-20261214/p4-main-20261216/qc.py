from pathlib import Path
from collections import Counter
import json,re,random,sys
D=Path('../development')
def rows(f):return [json.loads(x) for x in f.open()]
files=[D/'p4-amd-20261215/science-amd.review.jsonl',D/'p4-rocm-20261215/science-mcq.screened.review.jsonl',D/'zh-amd/review-v2/zh-aligned.review.jsonl']
data={r['source_id']:r for f in files for r in rows(f)}
if __name__=='__main__':
 for f in files:
    a=rows(f)
    print(f.parent.name,len(a),Counter(t['category'] for t in a).most_common(8))
    for t in random.Random(3417).sample(a,3):
        print(t['source_id'],t['stem'][:70].replace('\n',' '),t['completion'][:150].replace('\n',' '))
 flags={}
 for i,t in data.items():
    s=t['completion'];b=s.split('####')[0].replace('*','')
    if t['dataset']=='science_mcq':
        v=re.findall(r'\b(?:option|choice|answer is|answer is option)\s*\(?([A-D])\b',b)
        if v and v[-1]!=s.strip()[-1]:flags[i]='letter'
        if re.search(r'\b(?:no (?:given|listed|correct|provided)|none (?:matches|of)|not (?:given|present|listed|included|among)|closest (?:value|match|answer|option)|would be correct|typo|insufficient|conflict|incorrectly|not enough information|ambiguous|inconsistent|assume that|not match|no option|not exact|no exact)\b',b,re.I):flags[i]='ambiguity'
    if re.search(r'正确答案应|应该是|有误|不合理|错误|没有解|不成立|题目有|题意不|矛盾|不一致|不能确定',b):flags[i]='zh'
 print('flags',Counter(flags.values()))
 Path('attention.json').write_text(json.dumps(flags,indent=2))
