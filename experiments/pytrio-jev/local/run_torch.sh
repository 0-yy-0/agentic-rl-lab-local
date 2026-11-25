#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")/../../.."
python experiments/pytrio-jev/local/train_torch.py \
  --epochs 2 --batch-size 16 --save-every 60 \
  --loss-reduction sum --microbatch-size 1 \
  --swanlab-mode online --output-dir outputs/pytrio-jev-torch "$@"
