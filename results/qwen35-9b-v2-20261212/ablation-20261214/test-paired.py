"""Smoke-test the final aggregator on existing sweep outputs in a throwaway folder."""
from pathlib import Path
import tempfile,hashlib,json
D=Path(__file__).resolve().parent
script=D/'paired-quota.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x))
with tempfile.TemporaryDirectory() as tmp:
    t=Path(tmp);old=D.parent/'eval-9b/25.2'
    x=json.loads((old/'plan.json').read_bytes())
    x['baseline_plan']=sha(D.parent/'evaluation-v2/arms/four-gear-online/evaluation-plan.json')
    write(t/'plan.json',x)
    for p in old.glob('shard-*.jsonl'):
        (t/p.name).symlink_to(p)
        receipt=p.with_suffix('.done.json')
        write(t/receipt.name,{**json.loads(receipt.read_bytes()),'spec_sha256':sha(t/'plan.json')})
    (t/'audit.jsonl').symlink_to(old/'audit.jsonl')
    write(t/'summary.json',{**json.loads((old/'summary.json').read_bytes()),'spec_sha256':sha(t/'plan.json')})
    source=script.read_text().replace("P=D/'middle-quota'",f'P=Path({str(t)!r})')
    exec(compile(source,str(script),'exec'),{'__file__':str(script),'__name__':'__main__'})
    summary=json.loads((t/'complete.json').read_bytes())['primary']
    assert summary['new_minus_v2_locked']['delta']==146 and summary['new_minus_v1_25.2']['delta']==0
    print('Paired analysis recovered the signed 146-question contrast.')
