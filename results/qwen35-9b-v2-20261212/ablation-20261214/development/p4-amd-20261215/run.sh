#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source ../env.sh
exec "$py" -B -u p4-amd-20261215/retry.py "$1"
