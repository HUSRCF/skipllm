"""Build a separate review roster from original P4 results. Keep the signed automatic selection unchanged."""
from audit import *
import sys
sys.path.insert(0,str(D))
import p4
from find_risks import flag

holds = {
    'webinstruct:1286239': 'Missing skydiver graph. The answer assumes a terminal-velocity segment.',
    'webinstruct:1057127': 'Missing displacement plot. The answer assumes endpoint coordinates.',
    'webinstruct:1032396': 'The referenced silver reaction equation is missing. The answer assumes the side of the equation.',
    'webinstruct:90302': 'The reaction is unspecified and a choice includes an extraneous elimination marker.',
    'webinstruct:556351': 'An option ends with the extraneous word Eliminate, providing a cue.',
    'webinstruct:89687': 'Both of these and Neither of these have ambiguous referents after permutation.'
}
def main():
    os.umask(0o077)
    manifest = read(L/'review-manifest.json')
    for path,signature in manifest['files_sha256'].items():
        assert sha(D/path)==signature
    cfg=p4.inputs()
    chosen=records(L/'science-mcq.review.jsonl')
    assert {r['source_id'] for r in chosen} >= holds.keys()
    bank=records(F/'questions.jsonl')
    prompts={x['id']:x for x in records(F/'prompts.jsonl')}
    raw={}
    for i in range(8):
        src=L/'returned'/f'shard-{i}'/'raw.jsonl'
        assert sha(src)==read(F/'rocm-source.json')['shards'][str(i)]['raw_sha256']
        raw.update({x['id']:x for x in records(src)})
    assert len(raw)==7592
    tok=p4.load_tokens()
    existing={x['id']:x for x in chosen}
    order=sorted(bank,key=lambda q:(q['subject']=='ARC-Easy',p4.rank(q['id'])))
    selected=[];added=[];passed=0
    for q in order:
        k=q['id']
        if any(classify(raw[k+'/'+str(j)],letter)!='ok' for j,letter in enumerate((q['answer'],q['rotated']))):
            continue
        text=raw[k+'/0']['text'].strip()
        if not 18<=len(tok.encode(text,add_special_tokens=False))+1<=220:
            continue
        passed+=1
        if q['origin'] in holds or len(selected)==cfg['targets']['science_mcq']:
            continue
        if k in existing:
            row=existing[k]
            assert row['completion']==text
        else:
            assert q['subject']=='ARC-Easy' and not flag(q)
            base=p4.training(tok,q,prompts[k+'/0']['messages'][0]['content'],text)
            row=dict(**base,verification='original and rotated letter match',teacher=str(p4.MODEL),
                     requires_manual_review=True,training_eligible=False,merged=False)
            added.append(q['origin'])
        selected.append(row)
    assert len(selected)==1949 and passed==2641 and len(added)==len(holds)
    zh=records(Z/'zh-aligned.review.jsonl')
    all_rows=selected+zh
    assert all(x['merged'] is False and x['training_eligible'] is False and x['requires_manual_review'] and x['partition']=='train' for x in all_rows)
    assert len(all_rows)==len({x['id'] for x in all_rows})==len({x['source_id'] for x in all_rows})==4547
    stems={x['id']:norm(x['stem']) for x in bank+zh}
    excluded=records(Z/'ape-consensus-block.jsonl')
    assert len({stems[x['id']] for x in all_rows})==len(all_rows)
    assert not ({stems[x['id']] for x in all_rows}&{norm(x['stem']) for x in excluded})
    assert not ({x['source_id'] for x in all_rows}&(set(holds)|{x['source_id'] for x in excluded}|{x['origin'] for x in records(D/'p1-prompts.jsonl')}))
    output=L/'science-mcq.screened.review.jsonl'
    p4.commit(output,selected)
    p4.commit(L/'science-holds.jsonl',[dict(id=x['id'],source_id=x['source_id'],reason=holds[x['source_id']],training_eligible=False) for x in chosen if x['source_id'] in holds])
    files=[output,L/'science-holds.jsonl',Z/'zh-aligned.review.jsonl',L/'review-manifest.json',L/'context-check.json',Path(__file__).resolve(),L/'find_risks.py']
    summary=dict(review_only=True,merged=False,training_eligible=False,requires_manual_review=True,
        decision='Post-hoc review only. Exclude six flagged cases and take next eligible originals in the registered order. No model generations or key changes.',
        review_paths=[str(p.relative_to(D)) for p in (Z/'zh-aligned.review.jsonl',output)],
        files_sha256={str(f.relative_to(D)):sha(f) for f in files},held=holds,added=added,
        p1_origin_hits=0,duplicate_source_ids=0,duplicate_stems=0,excluded_ape=52,
        science_categories=dict(Counter(x['category'] for x in selected)),
        candidates=dict(zh_math=len(zh),science_mcq=len(selected)),
        supervised_tokens=dict(zh_math=sum(x['completion_tokens'] for x in zh),science_mcq=sum(x['completion_tokens'] for x in selected)))
    p4.seal(L/'screened-manifest.json',summary)
    print(summary['science_categories'],summary['supervised_tokens'],added)
if __name__=='__main__':
    if not __debug__: raise SystemExit('Assertions required')
    main()
