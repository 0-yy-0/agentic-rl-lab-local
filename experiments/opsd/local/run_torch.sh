#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
python experiments/opsd/local/train_torch.py \
  --mode async --steps 100 --batch-size 32 --group-size 1 \
  --max-tokens 1024 --sample-size 0 --save-every-steps 25 \
  --max-concurrency 32 --loss-reduction sum --microbatch-size 1 \
  --swanlab-mode online --output-dir outputs/opsd-torch "$@"
