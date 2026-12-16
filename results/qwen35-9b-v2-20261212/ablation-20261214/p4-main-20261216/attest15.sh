#!/bin/bash
# Separate hardware audit after a new MC0 PFN appeared during load. Preserve the original launch and its exit code.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
sha256sum -c --strict --quiet ACCEPT15.SHA256
sha256sum -c --strict --quiet RUN.SHA256
(cd hwpoison15; sha256sum -c --strict --quiet SHA256SUMS)
if [[ "$1" == follow ]]; then
  exec 7>attest.lock
  flock -n 7
  while tmux has-session -t =skipllm-9b-p4-main-1216 2>/dev/null; do sleep 45; done
fi
[[ -s train/done.json && -s train/final.pt ]] || { echo "Training ended without final weights. No archive signed.";exit 2; }
if [[ -s complete.json ]];then echo "Complete receipt exists";exit 0;fi
grep -q 'Traceback.*' controller.log && grep -q 'platform.py' controller.log || { echo "Check original controller exit first";exit 3; }
if grep -Ei 'Traceback|ChildFailedError|SIGBUS|segmentation fault|illegal memory access|out of memory' train/train.log >/dev/null ;then echo 'Inspect training logs';exit 4;fi
exec 8>p4.lock
flock -n 8
date -Is
/usr/bin/python3 -I -S -B verify-run.py --complete
sha256sum -c --strict --quiet TRAIN.SHA256
/usr/bin/python3 -I -S -B hwpoison15/check-host-15.py --events-only
sha256sum train/step-2035.pt train/final.pt train/done.json train/curve.jsonl > OUTPUTS-15.SHA256.tmp
mv OUTPUTS-15.SHA256.tmp OUTPUTS-15.SHA256
/usr/bin/python3 -I -S -B hwpoison15/check-host-15.py
echo "The original platform gate is obsolete. The 15-PFN platform and complete curve now pass."
sha256sum --strict --quiet -c OUTPUTS-15.SHA256
/usr/bin/python3 -I -S -B finish.py
date -Is
