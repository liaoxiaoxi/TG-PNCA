#!/usr/bin/env bash
set -euo pipefail
# Minimal paper-aligned pipeline. Set all paths before running.
: "${MSRS_TRAIN:?Set MSRS_TRAIN}"
: "${M3FD_TRAIN:?Set M3FD_TRAIN}"
: "${TARGET_TRAIN:?Set TARGET_TRAIN}"
: "${TARGET_TEST:?Set TARGET_TEST}"
: "${YOLOV8_SPEC:?Set YOLOV8_SPEC}"
: "${YOLOV5_SPEC:?Set YOLOV5_SPEC}"

python stage0_pretrain_nca_aaai.py \
  --train_roots "$MSRS_TRAIN" "$M3FD_TRAIN" \
  --phase full --output_dir outputs/stage0_full --K 6 --T 8 --M 4 --amp

python stage1_collect_programs_aaai.py \
  --task detection --data_root "$TARGET_TRAIN" \
  --fusion_checkpoint outputs/stage0_full/stage0_final.pt \
  --base_program outputs/stage0_full/base_program_final.json \
  --evaluator_specs "$YOLOV8_SPEC" "$YOLOV5_SPEC" \
  --output outputs/target/epe.json \
  --iterations 11 --candidates 300 --elite_fraction 0.2 --archive_size 60 --amp

python stage2_train_policy_prog_fixed_aaai.py \
  --data_root "$TARGET_TRAIN" --epe_json outputs/target/epe.json \
  --phase full --output_dir outputs/target/ppl --epochs 1000 --archive_size 60

python oneshot_eval_prog_aaai.py \
  --data_root "$TARGET_TEST" \
  --fusion_checkpoint outputs/stage0_full/stage0_final.pt \
  --mode ppl --ppl_checkpoint outputs/target/ppl/ppl_final.pt \
  --output_dir outputs/target/fused
