#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
py=/data/zhuoxu/miniconda3/envs/aris-vllm/bin/python
for source in finemath-4plus fineweb-edu; do
  until test -s "replay-sources/$source/receipt.json"; do
    if ! tmux has-session -t "=skipllm-v2-$source" 2>/dev/null; then
      test -s "replay-sources/$source/receipt.json" && break
      echo "Replay worker $source exited without a receipt. See prepare-$source.log."
      exit 1
    fi
    sleep 20
  done
done
if ! test -s gsm1k/plan.json; then
  echo "GSM1k holdout seal is missing."
  exit 1
fi
if ! test -s replay/replay-manifest.json; then
  "$py" -u prepare-data.py assemble
fi
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= "$py" - <<'PY'
import json
from pathlib import Path

p=Path("replay/replay-manifest.json")
m=json.loads(p.read_text())
s=json.loads(Path("schedule-staged/schedule.json").read_text())
if s["replay_bank_shape"] != {key:m.get(key) for key in s["replay_bank_shape"]}:
    raise ValueError("Replay bank shape does not match the frozen schedule")
rows=[i for stage in ("seam","sft") for update in s[stage]["replay"] for i in update]
if (len(set(rows))!=len(rows) or len(rows)!=18064
        or not (0<=min(rows)<=max(rows)<m["fineweb_train_rows"])):
    raise ValueError("The registered replay schedule repeats or exceeds the bank")
print("2400 seam + 15664 SFT windows, all distinct",flush=True)
PY
remote=/media/P4501/skipllm-runs/qwen35-9b-v2-20261212
ssh -T -o BatchMode=yes DiamondHill "mkdir -p '$remote/replay-staged'"
rsync -a --partial replay/ DiamondHill:"$remote/replay-staged/"
rsync -a gsm1k/plan.json DiamondHill:"$remote/gsm1k-seal.json"
ssh -T -o BatchMode=yes DiamondHill "cd '$remote' && /home/pc/anaconda3/envs/gemma4-cpu/bin/python -I -" <<'PY'
import hashlib
import json
from pathlib import Path
import tempfile

BASE = Path("/media/PM4500/skipllm/results/qwen35-9b-sft-ready-code-final-20261208/tokenized")
EXPECTED = "1c632e1d688901c11dd25c36b8903b2cf708646b5f59a037ea3f31dfde214db3"
ROOT = Path.cwd()
REPLAY = ROOT/"replay-staged"
DATA = ROOT/"data"

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()

if sha(BASE/"sft-data-manifest.json") != EXPECTED:
    raise ValueError("Base SFT manifest differs")
m=json.loads((BASE/"sft-data-manifest.json").read_text())
r=json.loads((REPLAY/"replay-manifest.json").read_text())
g=json.loads((ROOT/"gsm1k-seal.json").read_text())
if r["gsm1k_source_sha256"] != g["source_sha256"] or not g["sealed_questions"]:
    raise ValueError("Replay and held-out GSM1k source seals differ")
for name,digest in r["sha256"].items():
    if sha(REPLAY/name) != digest:
        raise ValueError(f"Replay readback failed: {name}")
for name in ("math-train-grouped.pt","math-subval-300.pt"):
    if sha(BASE/name) != m["sha256"][name]:
        raise ValueError(f"Changed tokenized supervision: {name}")
m.update({k:r[k] for k in ("context","row_width","replay_sources","fineweb_train_rows","fineweb_dev_rows","replay_fineweb_period")})
m["replay_bank_meta_sha256"]=sha(REPLAY/"replay-manifest.json")
m["gsm1k_seal_sha256"]=sha(ROOT/"gsm1k-seal.json")
m["sha256"].update(r["sha256"])
if not DATA.is_dir():
    with tempfile.TemporaryDirectory(dir=ROOT) as temp:
        dst=Path(temp)/"data"
        dst.mkdir()
        for name in ("math-train-grouped.pt","math-subval-300.pt"):
            (dst/name).symlink_to(BASE/name)
        for name in r["sha256"]:
            (dst/name).symlink_to(REPLAY/name)
        (dst/"sft-data-manifest.json").write_text(json.dumps(m,indent=2)+"\n")
        dst.rename(DATA)
if json.loads((DATA/"sft-data-manifest.json").read_text()) != m:
    raise ValueError("Previously published data manifest differs from these inputs")
files=["gsm1k-seal.json","data/sft-data-manifest.json","replay-staged/replay-manifest.json","code/SHA256SUMS"]
proof=ROOT/"final-inputs.SHA256"
text="".join(f"{sha(ROOT/name)}  {name}\n" for name in files)
if proof.is_file() and proof.read_text() != text:
    raise ValueError("The existing final input seal differs")
if not proof.is_file():
    target=proof.with_suffix(".tmp")
    target.write_text(text)
    target.replace(proof)
print("Verified and published DiamondHill data manifest",sha(DATA/"sft-data-manifest.json"),flush=True)
PY
rsync -a DiamondHill:"$remote/final-inputs.SHA256" ./final-inputs.SHA256
