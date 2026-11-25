#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
stage="${1:-medical}"
if (( $# > 0 )); then shift; fi
launcher=(torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}")
common=(--loss-reduction sum --microbatch-size 1 --swanlab-mode online)
case "$stage" in
  sft)
    "${launcher[@]}" experiments/medical-opd/local/train_sft_verl.py \
      --num-epochs 3 --batch-size 16 --max-length 2048 \
      --output-dir outputs/medical-sft-verl "${common[@]}" "$@" ;;
  medical)
    "${launcher[@]}" experiments/medical-opd/local/train_verl.py --stage medical --mode async \
      --teacher-model-path "${SFT_ADAPTER:?请设置 SFT_ADAPTER 为医疗 SFT adapter 目录}" \
      --teacher-device "${TEACHER_DEVICE:-cuda:1}" \
      --steps 300 --batch-size 4 --group-size 4 --sample-size 0 \
      --max-tokens 2048 --learning-rate 4e-5 --save-every-steps 300 \
      --output-dir outputs/medical-opd-verl "${common[@]}" "$@" ;;
  ceval)
    "${launcher[@]}" experiments/medical-opd/local/train_verl.py --stage ceval \
      --student-state-path "${STUDENT_STATE:?请设置 STUDENT_STATE 为 Medical OPD checkpoint 目录}" \
      --steps 300 --batch-size 4 --group-size 4 --sample-size 0 \
      --max-tokens 2048 --learning-rate 5e-6 --save-every-steps 50 \
      --output-dir outputs/medical-ceval-verl "${common[@]}" "$@" ;;
  multi)
    "${launcher[@]}" experiments/medical-opd/local/train_verl.py --stage multi \
      --medical-teacher-model-path "${SFT_ADAPTER:?请设置 SFT_ADAPTER 为医疗 SFT adapter 目录}" \
      --teacher-device "${TEACHER_DEVICE:-cuda:1}" \
      --steps 600 --medical-steps-per-cycle 1 --ceval-steps-per-cycle 1 \
      --batch-size 4 --group-size 4 --max-tokens 2048 \
      --learning-rate 1e-5 --save-every-steps 50 \
      --output-dir outputs/medical-multi-verl "${common[@]}" "$@" ;;
  *) printf '%s\n' '用法：bash experiments/medical-opd/local/run_verl.sh {sft|medical|ceval|multi} [参数]' >&2; exit 2 ;;
esac
