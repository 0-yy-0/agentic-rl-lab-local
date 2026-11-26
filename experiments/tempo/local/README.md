# TEMPO（warm-up + TD 两阶段）

**运行条件**：不需要外部服务与 PyTRIO 账号；ALFWorld 文本环境在训练进程里运行。需要自备一张 CUDA GPU、Qwen3.5-4B 的 Hugging Face 快照，并在 `experiments/tempo/` 下用 `uv run --extra alfworld alfworld-download --data-dir "$PWD/datasets/alfworld"` 准备数据；verl 后端另需原生 verl 与 vLLM。

## 本章跑什么

TEMPO 把一次更新拆成两段宏步（macro-step），两段共用同一个语言模型：

1. **warm-up**：采完整轨迹、用 Monte Carlo 目标，只更新 critic 侧。
2. **TD**：从 StateStore 取非终局起点、按 `branches` 展开，联合更新 actor 与 critic。

`task.py` 只负责两个阶段的数据收集（Datum + 指标），参数更新由两个入口显式完成；
原章 `experiments/tempo/train.py` 的 `RolloutConfig`、环境与奖励逻辑保持不动。

## 环境要求

- Python 3.12，一张 CUDA GPU。
- 依赖见 `local/requirements-torch.txt`；verl 后端另需原生 verl 与 vLLM，
  且必须用 `torchrun` 启动（`LOCAL_RANK` 是 worker 的硬要求）。
- 数据根目录默认指向 `experiments/tempo/datasets/alfworld`，可用 `--data-root` 覆盖。

## 入口命令

```bash
# Torch 后端（--loss-reduction 是原章必填项）
python experiments/tempo/local/train_torch.py --loss-reduction sum --warmup-updates 4 --td-updates 40

# verl 后端
torchrun --standalone --nproc_per_node=1 experiments/tempo/local/train_verl.py \
  --loss-reduction sum --warmup-updates 4 --td-updates 40

# 评测：按 ALFWorld 相同协议统计完整游戏成功率
python experiments/tempo/local/eval.py --model-path <adapter 目录> --output eval-results.jsonl
```

## 公开超参来源

`--warmup-updates`、`--td-updates`、`--branches`、`--macro-rounds`、
`--max-episode-steps`、`--max-trajectory-tokens`、`--environment-asynchronous`
等全部来自原章 `experiments/tempo/train.py` 的 `parse_args`；本目录只补设备、
dtype、LoRA、microbatch、logprob 分块与损失归约这些执行选项。

## 适配层文件

| 文件 | 作用 |
|---|---|
| `task.py` | 两个阶段的 collector：warm-up 的 MC 目标、TD 的起点仓库与展开 |
| `train_torch.py` | Torch 反传与 Adam 更新（含梯度裁剪） |
| `train_verl.py` | verl 原生 worker 上的同一轮更新 |
| `eval.py` | 评测入口，转发到 `experiments/alfworld/local/eval.py` 的同一套协议 |

## 注意事项

- `--critic-samples` 必须 ≥ 2。取 1 时组内估值退化，`train/batch_size` 会变成 0，
  训练静默不更新；这不是慢，而是没有任何参数更新。
- 设置 `CUDA_VISIBLE_DEVICES=1` 时，可见设备被重编号为 0，必须写 `--device cuda:0`；
  写 `cuda:1` 会越界。

- TD 阶段采到的终点要等参数更新完成后才写入 StateStore，下一轮从这里取起点；读 [task.py](task.py) 时注意写入位置在更新之后，否则会以为起点来自本轮之前的权重。
