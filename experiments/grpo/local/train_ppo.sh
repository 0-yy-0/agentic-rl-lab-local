#!/usr/bin/env bash
# CONFIG_NAME 默认读本章主配置（verl.yaml）；CONFIG_NAME=verl_native 读与 verl 自带算法对照的配置。
# 在任意工作目录启动本章的原生 verl 配置；后续参数原样交给 Hydra。
set -euo pipefail

chapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TUTORIAL_ROOT="$(cd -- "${chapter_dir}/../../.." && pwd)"
export PYTHONPATH="${TUTORIAL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_USE_EXTERNAL_MODULES=experiments.grpo.local.verl_registry
export VERL_USE_EXTERNAL_PLUGINS=none
export SWANLAB_MODE="${SWANLAB_MODE:-online}"
export SWANLAB_LOG_DIR="${SWANLAB_LOG_DIR:-${TUTORIAL_ROOT}/outputs/grpo-verl/swanlog}"

# 上面导出的环境变量与 PYTHONPATH 会被本地 ray.init() 的 worker 继承（driver 的环境和
# sys.path 都带过去），因此不必再写进 ray 的 runtime_env；实机对照见 local/README.md。
cd -- "${TUTORIAL_ROOT}"
exec python -m verl.trainer.main_ppo \
  --config-dir "${chapter_dir}" --config-name "${CONFIG_NAME:-verl}" \
  "$@"
