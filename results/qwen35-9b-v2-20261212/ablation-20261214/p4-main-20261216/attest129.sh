#!/bin/bash
# Check the same training output under the 129-page deployment. Never run training here.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
verify_bundle() {
    sha256sum --strict --quiet -c ACCEPT129.SHA256
    sha256sum --strict --quiet -c RUN.SHA256
    (cd hwpoison129; sha256sum --strict --quiet -c SHA256SUMS)
}
verify_bundle
if [[ "$1" == preflight ]];then
    /usr/bin/python3 -I -S -B hwpoison129/check-host-129.py --events-only
    /usr/bin/python3 -I -S -B verify-run.py
    exit 0
fi
exec 6>attest129.lock
flock -n 6
if [[ "$1" == follow ]];then
    date -Is
    echo "Waiting for primary job and 15/16-page verifiers."
    while tmux has-session -t =skipllm-9b-p4-main-1216 2>/dev/null || tmux has-session -t =skipllm-p4-15-accept-1216 2>/dev/null || tmux has-session -t =skipllm-p4-16-accept-1216 2>/dev/null; do sleep 45; done
fi
verify_bundle
exec 7>attest.lock
flock -n 7
exec 8>p4.lock
flock -n 8
date -Is
if [[ -s complete.json ]];then echo 'Prior receipt exists. No change.';exit 0;fi
[[ -s train/done.json && -s train/final.pt ]] || { echo "No final checkpoint";exit 2; }
grep -q 'Traceback.*' controller.log && grep -q 'platform.py' controller.log || { echo "Check original controller exit first";exit 3; }
if grep -Ei 'Traceback|ChildFailedError|SIGBUS|segmentation fault|illegal memory access|out of memory' train/train.log >/dev/null ;then echo 'Inspect training logs';exit 4;fi
/usr/bin/python3 -I -S -B hwpoison129/check-host-129.py
/usr/bin/python3 -I -S -B verify-run.py --complete
sha256sum --strict --quiet -c TRAIN.SHA256
if [[ -s OUTPUTS-15.SHA256 ]];then
    sha256sum --strict --quiet -c OUTPUTS-15.SHA256
fi
if [[ -s OUTPUTS-16.SHA256 ]];then
    sha256sum --strict --quiet -c OUTPUTS-16.SHA256
fi
sha256sum train/step-2035.pt train/final.pt train/done.json train/curve.jsonl > OUTPUTS-129.SHA256.tmp
mv OUTPUTS-129.SHA256.tmp OUTPUTS-129.SHA256
sha256sum --strict --quiet -c OUTPUTS-129.SHA256
/usr/bin/python3 -I -S -B hwpoison129/check-host-129.py
/usr/bin/python3 -I -S -B finish.py
date -Is
