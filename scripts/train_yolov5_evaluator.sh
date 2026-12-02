#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -lt 3 ]; then
  echo "Usage: $0 YOLOV5_REPO DATA_YAML INITIAL_WEIGHTS [extra train.py args]"
  exit 1
fi
REPO=$1
DATA=$2
WEIGHTS=$3
shift 3
python "$REPO/train.py" --data "$DATA" --weights "$WEIGHTS" "$@"
