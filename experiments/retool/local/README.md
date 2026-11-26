# 在本地 GPU 上学习 ReTool

**运行条件**：不需要外部服务与账号；代码在训练进程内的本地 Python 子进程里执行，判分用本地 `math_verify`。需要自备一张单卡 GPU、Qwen3.5-4B 的 Hugging Face 快照，并先用原章 `prepare_data.py` 生成数据（`prepare_verl.py` 再把它转成 verl 可读的 JSONL）。

用单张 GPU 和 Qwen3.5-4B 运行[原章 ReTool](../readme.md)：模型在回答里写 Python，代码在本地沙箱执行，执行结果拼回上下文继续生成，最终用 Math-Verify 判分。先[安装环境](../../../local/README.md)。

## 本章跑什么

一条轨迹最多 4 次代码调用、6 个 assistant 回合，整条轨迹上限 8192 token。训练奖励沿用原章的 ±1 规则（答案数学等价为 `+1`，错误或格式非法为 `−1`），组内优势用「奖励减去同题组平均」；论文对组内 reward 除以标准差，本文按原章只减均值。代码执行走 `sandbox.py` 的本地 Python 子进程，不调用任何云服务；判分用 `math_verify` 本地库，也不需要账号。

## 与原章的差异

原章把生成与更新放在 PyTRIO；本地版用 HF 采样器加 PEFT，代码执行仍是本地 Python 子进程，奖励仍是 ±1，round 预算（4 次调用、6 回合、8192 token）不变。数据先用原章 `prepare_data.py` 生成，verl 侧再由 `prepare_verl.py` 转格式。

## torch 与 verl 的差异

torch 侧在本地 rollout 里直接判分，并按 0.8/1.28 手写 PPO 裁剪，分母是整轮轨迹数。verl 侧把判分移到原生 reward worker 的主线程（`math_verify` 用 `signal.alarm`，只能主线程跑），策略损失走注册的 `tutorial_retool`，分母由 worker 的整批信息给出。

## 环境要求

- 单卡 GPU；Torch 侧依赖见 [`local/requirements-torch.txt`](../../../local/requirements-torch.txt)，verl 侧另装固定版本 verl 与 vLLM。
- 训练数据先用原章 `prepare_data.py` 生成，本章 `prepare_verl.py` 再把它转成 verl 可读的 JSONL。
- 本章 `local/` 不 import `pytrio`：所有 `trio.*` 类型已由共用层替代。

## 入口命令

```bash
# 1. Torch 侧训练（GPU）
python experiments/retool/local/train_torch.py --max-steps 10

# 2. 生成 verl 训练集
python experiments/retool/local/prepare_verl.py --max-steps 10

# 3. verl 侧训练（原生 PPO 主循环 + 本章注册的 advantage / loss）
bash experiments/retool/local/train_verl.sh trainer.total_training_steps=10

# 4. verl checkpoint 评测
bash experiments/retool/local/eval_verl.sh outputs/retool-verl/global_step_10/actor --val-n 4
```

## 公开超参来源

`verl.yaml` 与 `config.py` 的默认值取自原章 `train.py`：每题 8 条回答、每轮 8 题、温度 1.0、top-p 1.0、学习率 4e-5、LoRA rank 32、每 25 步保存。`verl.yaml` 的 `tutorial.*` 段是本章 rollout 预算（代码调用次数、回合数、各段 token 上限），与原章 `RolloutConfig` 一一对应。

`data.train_files` 指向 `prepare_verl.py` 的产物；`actor_rollout_ref.rollout.agent.agent_loop_config_path` 指向本章 `agent.yaml`，它把 `tutorial_retool` 注册成 `ReToolAgentLoop`。

## 适配层

| 文件 | 作用 |
| --- | --- |
| `verl_agent.py` | 把原章 `rollout.py` 的多轮代码交织接进原生 AgentLoop；文件内的 `compute_score` 是原生 reward hook |
| `verl_extensions.py` | 注册原章的组内优势与策略损失（`tutorial_retool`） |
| `prepare_verl.py` | 原章数据 → verl JSONL |
| `config.py` | 在原章超参上补本地执行参数 |
| `eval_torch.py` | AIME25 评测，复用本地沙箱 |

## 奖励通路说明（§四.1）

Math-Verify 的解析与比较用 `signal.alarm` 限时，只能在主线程运行。异步 rollout actor 的工作线程一调用就抛 `ValueError`，原章 `score_answer` 的兜底会把它当成「答案不等价」，正确回答因此被判成 `−1`。所以 `verl_agent.py` **不在 actor 内评分**：`reward_score` 留空，交给 verl 原生 reward worker（`verl.yaml` 里 `reward.reward_manager.name: remote`、`num_workers: 1`）在同步进程的主线程里调用 `compute_score`，评分口径仍是原章 `reward.py` 的 `+1 / −1`。

本地对照（真实 `math_verify`，8 条已知正确回答）：旧路径在主线程之外评分为「正确 0/8」，改后为「正确 8/8」。这组数字来自 CPU 上的机制对照，说明的是评分线程问题，不代表训练的收敛表现。
