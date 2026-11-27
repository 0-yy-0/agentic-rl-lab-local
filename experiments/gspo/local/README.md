# GSPO（序列级重要性比率裁剪）

在单卡上用 Qwen3.5-4B 跑 GSPO：一次采齐 `groups_per_step × group_size` 条回答，不做补采，按整条回答的序列比率裁剪。数据用 `experiments/gspo/prepare_data.py` 生成到 `experiments/gspo/datasets/train.jsonl`。环境见[本地运行环境](../../../local/README.md)。

## 入口命令

```bash
# Torch 后端
python experiments/gspo/local/train_torch.py --max-steps 30

# verl 后端：先转数据，再启动
python -m experiments.gspo.local.prepare_verl
bash experiments/gspo/local/train_ppo.sh trainer.total_training_steps=30

# 评测
python experiments/gspo/local/eval_torch.py --model-path <adapter 目录> --output eval-results.jsonl
bash experiments/gspo/local/eval_verl.sh <actor checkpoint> --output eval-results.jsonl
```

`--max-steps` 与 `trainer.total_training_steps` 都要显式给。`eval_verl.sh` 接收原生 checkpoint 或已导出的 adapter，先 merge/导出，再交给 `eval_torch.py`。

## 输出

Torch 后端写到 `outputs/gspo-torch-<时间>/final`（中途是 `step-N`）；verl 后端按 `save_freq: 20` 保存原生 checkpoint。日志里有奖励、退化组数与裁剪统计。

## 目标定义

`loss.py` 定义唯一的 GSPO 目标和裁剪宽度（`CLIP_LOW` / `CLIP_HIGH`）：整条回答算一个序列比率；分母是过滤前的原始回答数，退化组只把目标置 0，仍占分母。torch 与 verl 共用这一个 `gspo_loss`。

## 与 experiments/gspo/train.py 的差别

远端训练客户端换成本机单卡 HF 模型，目标写进 `loss.py`，采样调度写进 `task.py`；一次采齐、不补采、分母取过滤前回答数这些口径不变。torch 侧逐 microbatch 累积贡献，一次 `optimizer.step()`，裁剪统计由 `metrics.py` 汇总。

verl 侧把同一目标注册成 `tutorial_gspo` 的优势估计与策略损失。`verl.yaml` 的 `clip_ratio_low/high` 必须与 `loss.py` 同值，`loss_agg_mode` 必须是 `seq-mean-token-mean`，否则 `verl_registry.py` 在注册阶段直接报错。

## 与 verl 原生默认的差别

- 策略损失：`compute_policy_loss_vanilla` 的 token 级 ratio → 整条回答的序列 ratio
- 损失聚合：`token-mean` → `seq-mean-token-mean`
- 损失分母：实际进入目标的回答数 → 过滤前回答数，退化组置 0 仍占分母
- 评分进程：默认评分 worker → `reward_manager: remote` + `reward.num_workers: 1`
- 输出层 LoRA：同样不含 `lm_head`，原因见 [`local/README.md`](../../../local/README.md)

## 用 verl 自带算法做对照

`verl_native.yaml` 把算法换成 verl 自带的 `grpo` 优势估计与 `gspo` 序列损失，裁剪宽度与 `loss.py` 一致，判分同样走 `remote`：

```bash
CONFIG_NAME=verl_native bash experiments/gspo/local/train_ppo.sh trainer.total_training_steps=10
```

它与本章主配置只在归一化统计量和零优势轮是否跳过上有差别。

## 为什么判分要离开 AgentLoop

`experiments/gspo/reward.py` 用 `math_verify` 判分，它靠主线程的 `signal` 给解析设超时。verl 的 AgentLoop 跑在 rollout 工作线程里，在那里调用 `parse` 会抛 `ValueError: signal only works in main thread`，而 `answers_equivalent` 自己有一个 `except Exception: return False`，于是异常变成「答案不对」：每条回答都是 0 分，整轮没有组内优势，`tutorial_sync` 按设计跳过优化器，训练看着在跑、其实一步没更新。

所以本章的 AgentLoop 只生成、不判分（`reward_score` 留空），判分交给 verl 自带的 `remote` reward manager，在独立进程里调用 `local/verl_runtime.py` 的 `compute_score`，评分规则仍是 `reward.py` 的 0/1。GRPO 章不受影响，它的 `grade_answer` 是纯字符串比较，判分留在 AgentLoop 里。

单卡 A100、默认 4096 token、4 题 × 8 条回答跑 1 步的实测：`accuracy 0.5`、`base_mean 0.5`、`degenerate_groups 1/4`、`skipped_zero_signal 0`、`datums 24`，`update_actor 79.7 s`。把 AgentLoop 改回内联判分、只保留 yaml 里的 `remote`，同一台机器、同一份数据再跑 1 步：`accuracy 0.0`、`base_mean 0.0`、`degenerate_groups 4/4`、`skipped_zero_signal 1.0`、`datums 0`、`update_actor 0.02 s`，而 `format_rate` 仍有 0.65、回答平均长度 3165 token——生成的回答没变，变的只是判分：工作线程里那次解析全部失败，被当成 0 分。两处改动缺一不可：yaml 决定评分进程，AgentLoop 决定要不要走它。

## 本章文件

- `task.py`：题面、N−1 组内标准化、数据游标
- `loss.py`：GSPO 目标与裁剪宽度的唯一定义
- `metrics.py`：rollout 指标与序列裁剪统计
- `verl_registry.py`：`tutorial_gspo` 优势估计与策略损失注册
- `verl.yaml` / `verl_native.yaml`：本章配置与框架原生对照配置
- `prepare_verl.py`：`datasets/train.jsonl` → verl 可读 JSONL
- `eval_torch.py` / `eval_verl.sh`：评测入口，后者负责 merge 与导出
