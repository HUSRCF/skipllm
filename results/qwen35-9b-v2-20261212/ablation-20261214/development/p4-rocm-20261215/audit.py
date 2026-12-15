"""Independent offline check of P4 review pools, with first-failure attribution."""
from collections import Counter, defaultdict
from hashlib import sha256
import json, os, re
from pathlib import Path

L = Path(__file__).resolve().parent
D = L.parent
Z = D / 'zh-amd/review-v2'
F = D / 'p4'
def records(path):
    return [json.loads(s) for s in path.read_text().split('\n') if s]
def read(path):
    return json.loads(path.read_bytes())
def sha(path):
    return sha256(path.read_bytes()).hexdigest()
def norm(stem):
    return ''.join(stem.casefold().split())
def classify(x, key):
    if x['finish_reason'] != 'stop':
        return 'truncated'
    b, sep, s = x['text'].strip().rpartition('\n')
    if not sep or not re.fullmatch('#### [A-D]', s.strip()):
        return 'format'
    if s.strip()[-1] != key:
        return 'wrong_letter'
    if not 24 <= len(b.strip()) <= 1000 or len(b.splitlines()) > 10:
        return 'body_length'
    if re.search(r'####|</?think>|\b(wait|actually|oops|alternatively|hold on|reconsider)\b|\x00|\u2028|\u2029', b, re.I):
        return 'body_filter'
    return 'ok'

def report():
    import sys
    sys.path.insert(0, str(D))
    import p4
    tok = p4.load_tokens()
    cfg = p4.inputs()
    profile = read(L/'done.json')
    assert profile['review_only'] and profile['merged'] is False
    raw = {}
    for i in range(8):
        path = L/'returned'/f'shard-{i}'
        assert sha(path/'raw.jsonl') == read(path/'shard-meta.json')['raw_sha256']
        r = records(path/'raw.jsonl')
        assert len(r) == 949
        for x in r:
            assert x['id'] not in raw
            raw[x['id']] = x
    prompts = {r['id']: r['messages'] for r in records(F/'prompts.jsonl')}
    assert raw.keys() == prompts.keys() and len(raw) == 7592
    questions = {r['id']: r for r in records(F/'questions.jsonl')}
    assert len(questions) == 3796
    groups = defaultdict(Counter)
    subjects = defaultdict(Counter)
    passed = []
    for k, q in questions.items():
        sub = q['subject']
        g = sub if sub.startswith('ARC-') else 'WebInstruct'
        labels = [q['answer'], q['rotated']]
        assert labels[0] != labels[1]
        good = q['options']['ABCD'.index(labels[0])]
        err = None
        for j, label in enumerate(labels):
            rid = f'{k}/{j}'
            text = prompts[rid][0]['content']
            assert '\n'+label+') '+good+'\n' in text
            cause = classify(raw[rid], label)
            assert (cause == 'ok') == p4.valid(dict(text=raw[rid]['text'],reason=raw[rid]['finish_reason']),label)
            if err is None and cause != 'ok':
                err = ['orig_', 'rot_'][j]+cause
        if err is None:
            n = len(tok.encode(raw[k+'/0']['text'].strip(), add_special_tokens=False))+1
            if 18 <= n <= 220:
                passed.append(k)
            else:
                err = 'compactness'
        for c in (groups[g], subjects[sub]):
            c['candidates'] += 1
            c[err or 'passed'] += 1
    def order(k):
        return questions[k]['subject']=='ARC-Easy', sha256(('3417|patch|'+k).encode()).hexdigest()
    science = L/'science-mcq.review.jsonl'
    assert sha(science) == profile['review_sha256'] and sha(F/'science-mcq.verified.jsonl') == profile['sha256']
    rows = records(science)
    assert len(passed) == profile['passed'] and [r['id'] for r in rows] == sorted(passed,key=order)[:cfg['targets']['science_mcq']]
    assert len(rows)==profile['kept']
    examples = {}
    for x in rows:
        k = x['id']
        q = questions[k]
        assert x['messages'] == prompts[k+'/0'] and x['completion'] == raw[k+'/0']['text'].strip()
        assert x['source_id'] == q['origin'] and x['category'] == q['subject']
        sub = x['category']
        g = sub if sub.startswith('ARC-') else 'WebInstruct'
        groups[g]['selected'] += 1
        subjects[sub]['selected'] += 1
        examples.setdefault(sub, []).append(k)
    for sub, c in subjects.items():
        assert c['selected']==profile['counts'].get(sub,0)
        if sub != 'ARC-Easy':
            assert c['selected']==c['passed']
    zfile = Z/'zh-aligned.review.jsonl'
    zver = read(Z/'verified.json')
    assert zver['manifest_sha256']==sha(Z/'manifest.json')
    for name, h in read(Z/'manifest.json')['sha256'].items():
        assert sha(Z/name)==h
    zh = records(zfile)
    banned = records(Z/'ape-consensus-block.jsonl')
    dev = records(D/'p1-prompts.jsonl')
    assert len(zh)==zver['exact_answers_checked']==2598 and len(banned)==52 and len(dev)==256
    assert all(re.search('[\u4e00-\u9fff]', x['completion']) for x in zh)
    joint = rows+zh
    for x in joint:
        assert x['requires_manual_review'] and x['training_eligible'] is False and x['merged'] is False and x['partition']=='train'
    for key in ('id','source_id','stem'):
        def value(x):
            if key == 'stem':
                return norm(questions[x['id']]['stem'] if x['id'] in questions else x['stem'])
            return x[key]
        seen = {value(x) for x in joint}
        assert len(seen) == len(joint) and seen.isdisjoint(map(value,banned))
        if key=='source_id':
            assert seen.isdisjoint(x['origin'] for x in dev)
    files = [science, L/'done.json', L/'collect.py', L/'prepare_rocm.py', L/'bundle/BUNDLE.SHA256',
             Path(__file__).resolve(), F/'completed.json', F/'rocm-source.json', F/'plan.json', zfile,
             Z/'verified.json', Z/'ape-consensus-block.jsonl', Z/'manifest.json', D/'p1-prompts.jsonl']
    return dict(merged=False, training_eligible=False, requires_manual_review=True,
        scope='Original then rotated, first failure per question. No check of scientific reasoning or automatic approval.',
        review_paths=[str(p.relative_to(D)) for p in (zfile,science)], review_counts=dict(zh=len(zh), science=len(rows)),
        mcq_by_source=dict(groups), mcq_by_subject=dict(subjects), mcq_review_ids_by_subject={s:ks[:4] for s,ks in examples.items()},
        excluded_ape=len(banned), p1_origin_hits=0, duplicate_source_ids=0, duplicate_stems=0,
        files_sha256={str(p.relative_to(D)):sha(p) for p in files})

if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    os.umask(0o077)
    result = report()
    out = L/'review-manifest.json'
    if out.exists():
        assert read(out) == result
    else:
        tmp = out.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n')
        tmp.replace(out)
    print(result['review_counts'], result['mcq_by_source'])
