# 在本地 GPU 上运行 AgentOPSD

用单张 GPU 和 Qwen3.5-4B 跑 AgentOPSD：学生先在 ALFWorld 里走完一局，同一个权重加上技能提示再给这条轨迹逐轮打分，分数折成逐轮 credit 后做 PPO。先[安装环境](../../../local/README.md)。

## 本章跑什么

每个 step 取 `--tasks-per-update` 局，每局 `--group-size` 条轨迹。学生轨迹由章节的 `rollout_batch` 在环境里采出，记录每轮 assistant token 的旧 logprob。教师不是另一个模型：`task.py` 的 `collect` 用章节的 `score_trajectories_async` 给同一条轨迹追加技能提示后重新打分，权重与采样时相同，`--teacher-concurrency` 控制并发。`assign_agentopsd_advantages` 再按 `--gamma`、`--reshape-lambda`、`--weight-bound`、`--epsilon` 把轨迹级奖励摊到每轮；`build_training_datums` 补一列 `action_mask`，只有 assistant 动作位置参与训练。

## 入口命令

以下命令从仓库根目录运行。数据默认在 `experiments/agentopsd/datasets/alfworld`：

```bash
uv sync --extra alfworld
uv run --extra alfworld alfworld-download \
    --data-dir "$PWD/experiments/agentopsd/datasets/alfworld"
```

教师读取 `--skills-dir` 的固定技能库，默认是 `experiments/agentopsd/skills/alfworld`，一般不用改。Torch 后端冒烟：

```bash
python experiments/agentopsd/local/train_torch.py \
  --max-steps 1 --tasks-per-update 1 --group-size 4 --max-turns 20 \
  --teacher-concurrency 4 --loss-reduction sum \
  --swanlab-mode offline --output-dir outputs/agentopsd-smoke
```

一个游戏的 4 条轨迹可能全成功或全失败，此时整组 advantage 都是 0，这一步没有训练信号；想稳定看到损失变化，把 `--tasks-per-update` 调大。

verl 后端：

```bash
torchrun --standalone --nproc_per_node=1 experiments/agentopsd/local/train_verl.py \
  --max-steps 1 --tasks-per-update 1 --group-size 4 --max-turns 20 \
  --teacher-concurrency 4 --loss-reduction sum \
  --swanlab-mode offline --output-dir outputs/agentopsd-verl-smoke
```

`--loss-reduction` 两个后端都必填：`sum` 直接求和，`token_mean` 除以有训练信号的 token 数。

## 输出

Torch 后端写 `--output-dir/final` 的 adapter 与 tokenizer，verl 后端写 `final/actor`。评测：

```bash
python experiments/agentopsd/local/eval_torch.py \
  --split all --model-path outputs/agentopsd-smoke/final \
  --output outputs/agentopsd-eval/results.jsonl --swanlab-mode offline
```

`--split all` 先跑 `valid_seen` 再跑 `valid_unseen`，JSONL 末尾是 `"type": "summary"` 的汇总。

## 与章节脚本的差别

`experiments/agentopsd/train.py` 把采样、LoRA 前向反向和 Adam 更新交给 PyTRIO 远端；这里换成单卡 HF 模型加 PEFT，教师打分与 credit 计算仍调用章节函数。逐轮 credit 两边都由 `assign_agentopsd_advantages` 算好写进 advantages：Torch 侧在 [train_torch.py](train_torch.py) 里逐条反向，verl 侧把同一批 Datum 交给 `TrainingWorker`，`--loss-reduction` 只决定整轮分母。

## 本章文件

| 文件 | 作用 |
| --- | --- |
| [train_torch.py](train_torch.py) | Torch 入口：采集、教师打分、PPO、Adam、保存 |
| [train_verl.py](train_verl.py) | verl 入口：同一步骤交给 `TrainingWorker` |
| [eval_torch.py](eval_torch.py) | seen/unseen 评测 |
| [task.py](task.py) | rollout、教师打分、credit 与 Datum 的编排 |
