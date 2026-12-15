#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out="$PWD"
cd ../registered-optimized
sha256sum --strict -c --quiet INPUTS.SHA256
(cd code && sha256sum --strict -c --quiet SHA256SUMS)
(cd checkpoint-io-retry && sha256sum --strict -c --quiet SHA256SUMS)
test "$(sha256sum "$out/candidate-shortest-only.json"|cut -d' ' -f1)" = 70e43e4bd531fa217fb26b7fb71d64c09e53a8fb655d9a8761108de80070cf08
python3 -I - "$out" <<'PY'
from pathlib import Path
import sys,json
d=Path(sys.argv[1])
a=json.loads(Path('schedule.json').read_bytes())
b=json.loads((d/'candidate-shortest-only.json').read_bytes())
assert a['seam']==b['seam'] and a['sft']['replay']==b['sft']['replay']
s,t=(x['sft']['supervision'] for x in (a,b))
assert len(s)==len(t)==3916 and s[:1958]==t[:1958]
assert all(i==k and l==0 for p,q in zip(s,t,strict=True) for (i,j),(k,l) in zip(p,q,strict=True))
assert sum(j==1 for p in s for _,j in p)==72131
assert json.loads(Path('dynamic-seam/done.json').read_bytes())['total_steps']==600
(d/'data.SHA256').write_text(''.join(v+'  data/'+k+'\n' for k,v in json.loads(Path('data/sft-data-manifest.json').read_bytes())['sha256'].items()))
PY
sha256sum --strict -c "$out/data.SHA256"
sha256sum dynamic-seam/final.pt schedule.json code/SHA256SUMS data/sft-data-manifest.json checkpoint-io-retry/SHA256SUMS >"$out/sealed-inputs.tmp"
mv "$out/sealed-inputs.tmp" "$out/sealed-inputs.SHA256"
date -Is
