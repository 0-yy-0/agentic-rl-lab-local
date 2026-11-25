#!/usr/bin/env bash
set -euo pipefail
chapter_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export TUTORIAL_ROOT="$(cd -- "${chapter_dir}/../../.." && pwd)"
export PYTHONPATH="${TUTORIAL_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export VERL_USE_EXTERNAL_MODULES=experiments.tournament-grpo.local.verl_extensions
export VERL_USE_EXTERNAL_PLUGINS=none
export SWANLAB_MODE="${SWANLAB_MODE:-online}"
cd -- "${TUTORIAL_ROOT}"
exec python -m verl.trainer.main_ppo --config-dir "${chapter_dir}" --config-name verl "$@"
