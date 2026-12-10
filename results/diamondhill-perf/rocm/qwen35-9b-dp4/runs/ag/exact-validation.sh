set -e
cd "/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206/dp4-hard-ce-exact-20261207ag"
trap 'rc=$?; printf "%s\n" "$rc" > exact-validation.exit' EXIT
export PYTHONPATH="/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206/dp4-hard-ce-exact-20261207ag:/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206/code"
py=/home/pc/anaconda3/envs/gemma4-cpu/bin/python
reference=gpu-tiled-save-math-projection-pipeline
candidate=gpu-tiled-save-math-projection-pipeline-compact-ce-gold-fma
common=(--pinned-states --accumulation 2 --gemm-table "/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206/dp4-sft-gemm-20261206i/scan/tuned.csv")
test "$(cat gold-fma-head.exit)" = 0
"$py" - <<'PY'
import json
x=json.load(open("gold-fma-head.json"))
tests=[r for r in x["checks"] if r["mode"] == [2048,"gold-fma"]]
assert len(tests)==12 and all(r["gradient_value_differences"]==r["ce_bit_differences"]==0 for r in tests)
assert len(x["projection"])==12
assert all(r["losses_equal"] and r["gradient_bit_differences"]==[0,0] for r in x["projection"])
PY
"$py" -u probe.py --out "/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206/dp4-hard-ce-exact-20261207ag/exact-shadow" --steps 1 --warmup 0 "${common[@]}" --arms "${candidate}-audit" > exact-shadow.log 2>&1
"$py" - <<'PY'
from pathlib import Path
import json
path,=Path("exact-shadow").glob("01-*")
summary={}
for batch in ("math","replay"):
    rows=[row for rank in range(4) for row in
          json.loads((path/f"sft-probe-rank{rank}.json").read_text())["compact_ce_audit"][batch]]
    assert len(rows)==128
    summary[batch]={key:sum(r[key] for r in rows) for key in
                    ("elements","bit_changes","value_changes","native_bit_changes")}
    assert summary[batch]["bit_changes"]==summary[batch]["native_bit_changes"]==0, summary
Path("exact-shadow-audit.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary), flush=True)
PY
"$py" -u probe.py --out "/media/PM4500/skipllm/results/qwen35-9b-native-probe-20261206/dp4-hard-ce-exact-20261207ag/exact-paired" --steps 7 --warmup 2 "${common[@]}" --audit-final-state --audit-tail-routes --arms "$reference" "$candidate" "$reference" > exact-paired.log 2>&1
