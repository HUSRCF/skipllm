import os,hashlib,json,collections
from pathlib import Path
CODE=Path(__file__).resolve().parent
import sys
REPO=CODE.parents[2]
sys.path.insert(0,str(REPO))
EXT=REPO/'results/qwen35-v3-external-baselines-20261218'
HERE=Path(os.getenv("SKIPLLM_AUDIT_OUT", EXT/"hardtrunc18-review"))
HERE.mkdir(exist_ok=True, parents=True)
REF=REPO/'results/qwen35-v3-registered-v2-final-test'
END=REPO/'results/qwen35-08b-v3-endgame'
REG=Path(os.environ['SKIPLLM_REGISTERED_V2'])
ARMS={'hard':EXT/'08b/eval-test/hardtrunc18-fixed', 'dyn':REF/'08b/dynamic-online','static':REF/'08b/static18','full':REF/'08b/dynamic-full','native':REF/'08b/native24'}
SFT={'hard':EXT/'08b/sft/hardtrunc18','dyn':END/'sft/dyn15_24_cot_warmup','static':END/'sft/static18','native':END/'sft/native24'}
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,d):
    p=HERE/p
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    t.replace(p)
def rows(p):
    return [json.loads(line) for line in p.open()]
def index(rr):
    ret={r['id']:r for r in rr}
    assert len(rr)==len(ret)
    return ret
