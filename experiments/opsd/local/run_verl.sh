#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
torchrun --standalone --nproc_per_node="${NPROC_PER_NODE:-1}" \
  experiments/opsd/local/train_verl.py \
  --mode async --steps 100 --batch-size 32 --group-size 1 \
  --max-tokens 1024 --sample-size 0 --save-every-steps 25 \
  --max-concurrency 32 --loss-reduction sum --microbatch-size 1 \
  --swanlab-mode online --output-dir outputs/opsd-verl "$@"
