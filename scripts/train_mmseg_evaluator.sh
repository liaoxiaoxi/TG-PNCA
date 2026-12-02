#!/usr/bin/env bash
set -euo pipefail
# Generic wrapper for visible-image SegFormer / DeepLabV3+ / Mask2Former training.
# The supplied MMSeg config must point to the visible-only img_dir/ann_dir prepared by
# prepare_visible_evaluator_data.py. Extra configuration overrides can be appended.
if [ "$#" -lt 2 ]; then
  echo "Usage: $0 CONFIG.py WORK_DIR [MMSeg cfg-options ...]"
  exit 1
fi
CONFIG=$1
WORK_DIR=$2
shift 2
mim train mmseg "$CONFIG" --work-dir "$WORK_DIR" "$@"
