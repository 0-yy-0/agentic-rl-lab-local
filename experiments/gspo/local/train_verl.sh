#!/usr/bin/env bash
# 在任意工作目录启动本章的原生 verl 配置；后续参数原样交给 Hydra。
set -euo pipefail

chapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TUTORIAL_ROOT="$(cd -- "${chapter_dir}/../../.." && pwd)"
export PYTHONPATH="${TUTORIAL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_USE_EXTERNAL_MODULES=experiments.gspo.local.verl_extensions
export VERL_USE_EXTERNAL_PLUGINS=none
export SWANLAB_MODE="${SWANLAB_MODE:-online}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${TUTORIAL_ROOT}/outputs/gspo-verl/swanlog}"

cd -- "${TUTORIAL_ROOT}"
exec python -m verl.trainer.main_ppo \
  --config-dir "${chapter_dir}" --config-name verl "$@"
