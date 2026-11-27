#!/usr/bin/env bash
# 本章只有 verl 自带算法这一份配置（verl_native.yaml），CONFIG_NAME 默认就用它。
# 在任意工作目录启动 DAPO 的原生 verl 配置；后续参数原样交给 Hydra。
# 与六章的 train_ppo.sh 形状相同，但没有任何自定义注册：
#   - 不设 VERL_USE_EXTERNAL_MODULES（本章在 verl 侧就是纯配置，无 local 模块可载）
#   - 不覆盖 trainer.v1.trainer_mode（用 verl 内置的 sync，而不是教程的 tutorial_sync）
# 例：bash train_ppo.sh trainer.total_training_steps=20
set -euo pipefail

chapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TUTORIAL_ROOT="$(cd -- "${chapter_dir}/../../.." && pwd)"
export PYTHONPATH="${TUTORIAL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_USE_EXTERNAL_PLUGINS=none
export SWANLAB_MODE="${SWANLAB_MODE:-online}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${TUTORIAL_ROOT}/outputs/dapo-verl-native/swanlog}"

# 上面导出的环境变量与 PYTHONPATH 会被本地 ray.init() 的 worker 继承（driver 的环境和
# sys.path 都带过去），因此不必再写进 ray 的 runtime_env；实机对照见 local/README.md。
cd -- "${TUTORIAL_ROOT}"
exec python -m verl.trainer.main_ppo \
  --config-dir "${chapter_dir}" --config-name "${CONFIG_NAME:-verl_native}" \
  "$@"
