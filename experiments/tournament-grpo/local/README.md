# Tournament-GRPO 本地执行层（experiments/tournament-grpo/local）

**运行条件**：需要自备两个外部服务——裁判与检索，配置项见下面「环境要求」，本仓不附带它们的实现。训练数据先用原章 `prepare_data.py` 生成；模型用 Qwen3.5-4B 的 Hugging Face 快照。

## 本章跑什么

Tournament-GRPO 让同一道研究题的多条轨迹先互相比赛（RACE 裁判打分），再用组内相对
分数做 PPO。本目录不重写原章（`experiments/tournament-grpo/*.py` 一个字节都不改），
只提供两个后端入口：

- **Torch 后端**：`train_torch.py` 用本地 HF 基模 + PEFT LoRA 采样原章的搜索/裁判轨迹，
  按原章 `ppo_objective` 做一次 Adam 更新，并支持从 `checkpoint-step-N.json` 续训
  （恢复权重、优化器与数据位置）；`eval_torch.py` 分 `generate` / `score` 两段，
  分别生成长报告与请裁判按 RACE 维度打分。
- **verl 后端**：`train_verl.sh` 以原生 verl PPO 启动，`verl_extensions.py` 注册本章的
  优势估计与策略损失，`verl_worker.py` 覆盖 `load_checkpoint`，让续训保留 Adam 动量
  并沿用本次命令的超参；`verl_agent.py` 把原章 rollout 接进 verl 的 AgentLoop，
  `eval_verl.sh` 走 `local.verl_export` 把训练权重交给本地评测。
- `prepare_verl.py` 按原章的问题批次顺序导出 verl 可读 JSONL。

两条链路的 PPO old 概率都来自训练端当前前向的 detach 值（`custom_forward_detached`），
不额外乘 rollout correction；这一口径与 `verl_extensions.py` 里对 `rollout_is_weights`
的显式拒绝一致。

## 与原章的差异

原章把采样与更新放在远端；本地版用本地 HF 模型，裁判与检索仍要外部服务。PPO 的 old 概率取训练端当前前向的 detach 值，不额外乘 rollout correction，两个后端都是这个口径。

## torch 与 verl 的差异

torch 侧直接调用原章 `ppo_objective`（token 平均、clip 0.2、dual clip 3），每批只更新一次。verl 侧把优势与损失注册成 `tutorial_tournament_grpo`，`verl_worker.py` 覆盖 `load_checkpoint` 让续训保留 Adam 动量，并在损失入口显式拒绝 `rollout_is_weights`，保证与 torch 侧同一口径。

## 环境要求

- Torch 后端：`torch`、`transformers`、`peft`、`datasets`、`swanlab`；一张能跑
  Qwen3.5-4B 的 CUDA 卡。
- verl 后端：原生 `verl` + `vllm`，按上游 wheel 安装；`SWANLAB_MODE` 可用环境变量覆盖。
- 外部服务（未接通，读者需自备）：
  - 裁判：`TOURNAMENT_JUDGE_BACKEND` / `TOURNAMENT_JUDGE_API_URL` /
    `TOURNAMENT_JUDGE_MODEL_NAME` / `TOURNAMENT_JUDGE_API_KEY`。
  - 检索：`DEEPSEEK_API_KEY`、`JINA_API_KEY`（`experiments/tournament-grpo/.env`）。
- 数据：先跑原章 `experiments/tournament-grpo/prepare_data.py`，产物落在
  `experiments/tournament-grpo/datasets/`（`train.jsonl`、`dev.jsonl` 与
  `deep_research_bench/`，该目录不入库）。

## 入口命令

```bash
# Torch 训练（--resume 指向 checkpoint-step-N.json 时续训）
python experiments/tournament-grpo/local/train_torch.py --max-steps 2 \
    --questions-per-batch 8 --group-size 4

# Torch 评测：先生成、后评分
python experiments/tournament-grpo/local/eval_torch.py generate --limit 5
python experiments/tournament-grpo/local/eval_torch.py score

# verl 训练 / 评测
bash experiments/tournament-grpo/local/train_verl.sh
bash experiments/tournament-grpo/local/eval_verl.sh <actor checkpoint 或 adapter 目录>
```

命令行默认值的完整清单见 `config.py`（训练）与 `eval_torch.py`（评测）；
公共执行参数（`--device`、`--dtype`、`--logprob-chunk-size` 等）由
`local/tool_training.add_local_args` 统一注入。

## 公开超参来源

- 轨迹预算、比赛维度与裁判协议：原章 `readme.md`、`race.py`、`rollout.py`。
- verl 侧批量、裁剪与长度：本目录 `verl.yaml`（`clip_ratio: 0.2`、`n: 8`、
  `max_prompt_length` / `max_response_length`）。
- 本地执行超参（LoRA rank、学习率 `4e-5`、logprob 分块）为本地跑通所需，
  不是论文超参；原章全参训练用 `1e-6`，`config.py` 里已注明差异。

## 适配层文件

| 文件 | 作用 |
|---|---|
| `__init__.py` | 让 `experiments.tournament-grpo.local` 成为可导入包（`agent.yaml` 的 `_target_` 依赖它） |
| `config.py` | 原章训练参数 + 本地执行参数，供 `train_torch.py` 使用 |
| `train_torch.py` | Torch 训练入口（含续训） |
| `eval_torch.py` | Torch 评测入口（`generate` / `score`） |
| `prepare_verl.py` | 导出 verl 可读数据 |
| `verl.yaml` / `agent.yaml` | verl 主配置与 AgentLoop 注册 |
| `verl_agent.py` / `verl_extensions.py` | verl AgentLoop 与 adv/loss 注册 |
| `verl_worker.py` | 续训保留 Adam 动量的 ActorWorker 覆盖 |
| `train_verl.sh` / `eval_verl.sh` | verl 训练与评测启动脚本 |
