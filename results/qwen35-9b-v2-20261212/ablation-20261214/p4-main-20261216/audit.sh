#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
here="$PWD"
source ../development/env.sh
exec "$py" -B -u "$here/audit-p4.py"
