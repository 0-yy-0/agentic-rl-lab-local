torch_verified: verified
verl_verified: verified
external_service: none（本地 Torch/verl 采样；pytrio 只提供 Datum 与 ModelInput 类型，不建 ServiceClient）
notes: 双后端各一个入口；轨迹→Datum 由 trajectory.py 承担，长度超限直接报错

# 在本地 GPU 上运行 ALFWorld

本章把[原章 ALFWorld](../readme.md)的完整工具轨迹训练下沉到本地 GPU：Torch 入口用显式反向传播更新 LoRA，verl 入口用原生 `TrainingWorker` 执行 FSDP2 更新。两种后端共用同一份 `task.py`，因此采集到的轨迹、奖励与 Datum 完全一致。

## 本章跑什么

- 数据：原章 `train.py` 的 `shuffled_games` 按 `--data-root` 读取 ALFWorld 的 `train` split，每轮取 `--games-per-batch` 局，每局 `--group-size` 条分支。
- 采集：原章 `rollout_batch` 在环境里执行工具动作，得到完整轨迹；组内奖励减去均值得到 advantage。
- Datum：[trajectory.py](trajectory.py) 把每条轨迹拼成一条右移对齐的序列。每轮 prompt 相对上一轮只增加 assistant 闭合符与 tool observation，这些环境 token 的旧 logprob 与 advantage 记为 0，只有 assistant 位置参与训练；序列超过 `--max-trajectory-tokens` 时直接抛错，不静默截断。
- 更新：`train_torch.py` 逐条轨迹累积梯度后统一做一次 Adam 更新；`train_verl.py` 把同一批 Datum 交给 `TrainingWorker`，由 FSDP2 完成前向、反向、梯度裁剪与更新。

## 环境要求

- 一张支持 bf16 的 GPU；Torch 后端依赖 `transformers`、`peft`、`swanlab` 与 PyTorch，见[环境安装](../../../local/README.md)。
- ALFWorld 环境依赖：`textworld`（原章 `environment.py` 直接 import）与 ALFWorld 数据集，通过 `--data-root` 指向 `json_2.1.1` 目录或其父目录。
- `pytrio` 只在类型与 Datum 构造处使用（`trio.Datum`、`trio.ModelInput`），装包即可，不需要账号，也不会发起网络请求。
- verl 后端还需要 verl 运行时；`train_verl.py` 通过 `torch.distributed` 取 rank，必须用 `torchrun` 启动。

## 入口命令

Torch 后端：

```bash
python experiments/alfworld/local/train_torch.py \
  --data-root experiments/alfworld/datasets/alfworld \
  --base-model Qwen/Qwen3.5-4B \
  --device cuda:0 --output-dir outputs/alfworld-torch \
  --swanlab-mode offline
```

verl 后端：

```bash
torchrun --standalone --nproc_per_node=1 experiments/alfworld/local/train_verl.py \
  --data-root experiments/alfworld/datasets/alfworld \
  --base-model Qwen/Qwen3.5-4B --output-dir outputs/alfworld-verl \
  --swanlab-mode offline
```

评测（`--split all` 依次跑 `valid_seen` 与 `valid_unseen`）：

```bash
python experiments/alfworld/local/eval.py \
  --data-root experiments/alfworld/datasets/alfworld \
  --split all --base-model Qwen/Qwen3.5-4B \
  --model-path outputs/alfworld-torch/final \
  --output outputs/alfworld-eval/results.jsonl \
  --swanlab-mode offline
```

`--swanlab-mode` 的原章默认值是 `online`，需要先 `swanlab login`；不想上报时显式传 `offline`（记录仍写入本地文件）。

## 公开超参来源

所有实验超参的默认值都由原章 `train.py` 的 argparse 提供，本地层只增加设备、精度、LoRA、输出目录与生成批次选项：`--games-per-batch`、`--group-size`、`--max-episode-steps`、`--max-trajectory-tokens`、`--max-assistant-tokens`、`--temperature`、`--top-p`、`--learning-rate`、`--ppo-clip-low`、`--ppo-clip-high` 等，含义与原章一致。`--loss-reduction` 决定整轮损失按 token 求平均还是求和，Torch 后端还会校验 `--microbatch-size` 必须为 1，因为本章按完整轨迹逐条累积梯度。

## 适配层文件

本次迁入的 5 个文件全部是入口或共享件，没有为裁剪而特殊保留的文件：

| 文件 | 作用 |
| --- | --- |
| [train_torch.py](train_torch.py) | Torch 入口：采集、PPO 损失、Adam 更新、保存 |
| [train_verl.py](train_verl.py) | verl 入口：同一批 Datum 交给 `TrainingWorker` |
| [eval.py](eval.py) | seen/unseen 评测，逐条写 JSONL 并汇总指标 |
| [task.py](task.py) | 原章 `shuffled_games` / `rollout_batch` / `rollout_metrics` 的编排 |
| [trajectory.py](trajectory.py) | 轨迹 → Datum：前缀扩展与长度校验 |

原章脚本由 `local/upstream.py` 的 `load_module` 按文件路径读取，仓库里的 `experiments/alfworld/*.py` 不需要任何改动；`load_module` 导入原章时仍要求 `pytrio` 可导入。
