#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
here=$PWD
source ../env.sh
"$py" -B -u "$here/driver.py" "$1"
if [[ $1 == send ]];then "$py" -B -u "$here/check.py";fi
