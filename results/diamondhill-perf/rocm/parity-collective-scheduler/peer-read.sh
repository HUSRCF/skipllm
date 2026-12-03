#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /media/PM4500/skipllm/diamondhill-perf
root=runs/parity-collective-scheduler
rocm=/opt/rocm/core-10.1
case "$1" in
  build)
    /usr/bin/hipcc -std=c++17 -O3 -fno-fast-math --offload-arch=gfx90a -I"$rocm/include" -L"$rocm/lib" \
      -Wl,-rpath,"$rocm/lib" code/collective-scheduler/peer_read_collectives.cc -lrccl -lrocblas -o "$root/peer_read_collectives"
    ldd "$root/peer_read_collectives" > "$root/peer-build-libraries.log"
    exit ;;
  package) hip=0,1; smi=(2 3) ;;
  cross-package) hip=0,2; smi=(2 3 0 1) ;;
  four) hip=2,3,4,5; smi=(0 1 6 7) ;;
  *) exit 2 ;;
esac
amd-smi process -g "${smi[@]}" --json | python3 -c 'import json,sys; x=json.load(sys.stdin); assert len(x)==int(sys.argv[1]) and not any(isinstance(p["process_info"],dict) for d in x for p in d["process_list"])' "${#smi[@]}"
export ROCR_VISIBLE_DEVICES="$hip" HSA_NO_SCRATCH_RECLAIM=1 OMP_NUM_THREADS=1
timeout --signal=TERM --kill-after=10s 80s env -u NCCL_ALGO -u NCCL_PROTO -u NCCL_P2P_READ_ENABLE -u NCCL_CUMEM_ENABLE \
  "$root/peer_read_collectives" > "$root/peer-$1.csv" 2> "$root/peer-$1.log"
