"""Manual review aid only. Detect possible dependencies on omitted context or non-unique options."""
from audit import *
pattern = r'\b(figure|diagram|graphs?|plots?|maps?|table|circuits?|drawing|shown|image|photograph|picture|this list|passage|photo|schematic|image|photos|brainliest|attachment|attached|illustration|sketch|neither of these|both of these|which pair of these|choices above|options above)\b|[�]|\[asy\]|(?:https?://)'
def flag(q):
    reasons=[]
    if len({norm(x) for x in q['options']}) != 4:
        reasons.append('equivalent option text')
    reasons.extend(sorted({m.group().lower() for m in re.finditer(pattern,q['question'],re.I)}))
    return reasons
def risks():
    raw={x['id']:x for path in sorted((L/'returned').glob('shard-*/batch-*.jsonl')) for x in records(path)}
    for i,q in enumerate(records(F/'questions.jsonl')):
        if not flag(q):continue
        if all(q['id']+'/'+str(j) in raw and classify(raw[q['id']+'/'+str(j)],a)=='ok' for j,a in enumerate((q['answer'],q['rotated']))):
            yield i,q
if __name__=='__main__':
    for i,q in risks():
        print(i,q['origin'],','.join(flag(q)),re.sub(r'\s+', ' ', q['stem'])[:125])

def review_flags():
    """Inspect only the original bank and the frozen review list. No examples are changed."""
    candidates=records(F/'questions.jsonl')
    chosen={r['id']:r for r in records(L/'science-mcq.review.jsonl')}
    review=[]
    for n,q in enumerate(candidates):
        if q['id'] not in chosen:
            continue
        x=chosen[q['id']]
        reasons=[]
        if len({norm(o) for o in q['options']})!=4:
            reasons.append('same normalized option')
        if any(re.search(r'(?i)\b(?:both|neither|none|all) of (?:these|them|the above)\b', o) for o in q['options']):
            reasons.append('option references other options')
        if re.search(r'(?i)\b(?:drawing|figure|diagram|graph|shown|passage|illustration|sketch|image|photo|photograph|picture|brainliest|attachment)\b|https?://|\ufffd',q['stem']):
            reasons.append('check for missing context')
        body=x['completion'].rpartition('\n')[0].replace('*','')
        if re.search(r'(?i)\b(?:no correct (?:choice|answer|option)|none of the (?:provided|given)|does not match any|not among (?:the|these) options|cannot be determined from|without (?:the|a) (?:graph|diagram))\b',body):
            reasons.append('possible answer ambiguity')
        if reasons:
            review.append(dict(id=q['id'],source_id=q['origin'],bank_line=n+1,flags=reasons))
    report=dict(policy='Screening hints only. Inspect prompt, options and both generations. No automatic removals or additions.',
        source_sha256=sha(L/'science-mcq.review.jsonl'),merged=False,training_eligible=False,flagged=review)
    out=L/'context-check.json'
    if out.is_file():
        assert read(out)==report
    else:
        out.write_text(json.dumps(report,indent=2)+'\n')
    for row in review:
        q=candidates[row['bank_line']-1]
        print(row['bank_line'],row['source_id'],row['flags'],q['stem'][:165].replace('\n',' '))

if __name__=='__main__' and (L/'done.json').is_file():
    review_flags()
