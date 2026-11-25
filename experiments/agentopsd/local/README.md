torch_verified: verified
verl_verified: not-verified
external_service: none（本地 Torch 采样；pytrio 只提供 Datum 类型，不建 ServiceClient）
notes: Torch 后端可用；verl 后端为未验收路径，失败时按“未验收”处理

# 在本地 GPU 上运行 AgentOPSD

本章把[原章 AgentOPSD](../readme.md)的「学生轨迹 → 同策略技能教师 → 逐轮 credit」流程下沉到本地 GPU：学生采样出的轨迹交给固定技能库的教师重新打分，教材式地得到每轮 credit，再用 PPO 更新同一个策略。

## 本章跑什么

- 数据：原章 `shuffled_games` 按 `--data-root` 读取 ALFWorld `train` split，每个 step 取 `--tasks-per-update` 局、每局 `--group-size` 条分支。
- 学生采样：原章 `rollout_batch` 在环境里执行工具动作，记录每轮 assistant token 的旧 logprob。
- 教师打分：`task.py:collect` 用原章 `score_trajectories_async` 对同一批轨迹追加技能提示后重新打分；教师与学生共用同一个采样器与更新前的权重，所以教师不是独立模型。`--teacher-concurrency` 控制并发。
- 逐轮 credit：原章 `assign_agentopsd_advantages` 按 `--gamma`、`--reshape-lambda`、`--weight-bound`、`--epsilon` 把轨迹级奖励摊到每轮。
- Datum：`build_training_datums` 在保留原 Datum 的同时补一列 `action_mask`，只有 assistant 动作位置参与训练；零 logprob 与零优势也是合法 token，不会被当作 padding 丢掉。
- 更新：`train_torch.py` 逐条轨迹累积梯度后统一做一次 Adam 更新；`train_verl.py` 是同一步骤的 verl `TrainingWorker` 版本，本次未验收。

## 环境要求

- 一张支持 bf16 的 GPU；依赖 `transformers`、`peft`、`swanlab` 与 PyTorch，见[环境安装](../../../local/README.md)。
- ALFWorld 环境依赖：`textworld`（原章 `environment.py` 直接 import）与 ALFWorld 数据集，`--data-root` 指向 `json_2.1.1` 目录或其父目录。
- 教师需要固定的技能库目录 `--skills-dir`（原章默认 `DEFAULT_SKILLS_DIR`），该目录必须存在。
- `pytrio` 只在 Datum 构造处使用（`trio.Datum`），装包即可，不需要账号，也不会发起网络请求。`run_config.json` 里的 `pytrio_version` 由 `installed_version` 读取，包不在当前环境时记为 `unknown`，不中断训练。
- `train_verl.py` 通过 `torch.distributed` 取 rank，必须用 `torchrun` 启动，且需要 verl 运行时。

## 入口命令

Torch 后端：

```bash
python experiments/agentopsd/local/train_torch.py \
  --data-root experiments/agentopsd/datasets/alfworld \
  --base-model Qwen/Qwen3.5-4B \
  --device cuda:0 --output-dir outputs/agentopsd-torch \
  --swanlab-mode offline
```

评测（`--split all` 依次跑 `valid_seen` 与 `valid_unseen`）：

```bash
python experiments/agentopsd/local/eval.py \
  --data-root experiments/agentopsd/datasets/alfworld \
  --split all --base-model Qwen/Qwen3.5-4B \
  --model-path outputs/agentopsd-torch/final \
  --output outputs/agentopsd-eval/results.jsonl \
  --swanlab-mode offline
```

verl 后端（未验收，仅为保留入口）：

```bash
torchrun --standalone --nproc_per_node=1 experiments/agentopsd/local/train_verl.py \
  --data-root experiments/agentopsd/datasets/alfworld \
  --base-model Qwen/Qwen3.5-4B --output-dir outputs/agentopsd-verl \
  --swanlab-mode offline
```

`--swanlab-mode` 的原章默认值是 `online`，需要先 `swanlab login`；不想上报时显式传 `offline`（记录仍写入本地文件）。

## 公开超参来源

所有实验超参的默认值都由原章 `train.py` 的 argparse 提供，本地层只增加设备、精度、LoRA、输出目录与生成批次选项：`--tasks-per-update`、`--group-size`、`--max-turns`、`--max-action-tokens`、`--max-trajectory-tokens`、`--teacher-concurrency`、`--gamma`、`--reshape-lambda`、`--weight-bound`、`--epsilon`、`--loss-mode`、`--ppo-clip-low`、`--ppo-clip-high`、`--skills-dir` 等，含义与原章一致。`--loss-reduction` 决定整轮损失按 token 求平均还是求和，Torch 后端还会校验 `--microbatch-size` 必须为 1，因为本章按完整轨迹逐条累积梯度。

## 适配层文件

本次迁入的 4 个文件全部是入口或共享件，没有为裁剪而特殊保留的文件：

| 文件 | 作用 |
| --- | --- |
| [train_torch.py](train_torch.py) | Torch 入口：采集、教师打分、PPO 损失、Adam 更新、保存 |
| [train_verl.py](train_verl.py) | verl 入口：同一步骤交给 `TrainingWorker`（未验收） |
| [eval.py](eval.py) | seen/unseen 评测，逐条写 JSONL 并汇总指标 |
| [task.py](task.py) | 原章 `rollout_batch` / `score_trajectories_async` / credit 与 Datum 的编排 |

原章脚本由 `local/upstream.py` 的 `load_module` 按文件路径读取，仓库里的 `experiments/agentopsd/*.py` 不需要任何改动；`load_module` 导入原章时仍要求 `pytrio` 可导入。
