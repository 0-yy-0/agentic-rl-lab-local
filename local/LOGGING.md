# 查看 GRPO 训练记录

本节说明**GRPO 章**写出的指标口径；其它章的 `reward`、是否有 `frac_degenerate`、每轮更新几次都可能不同，不要照搬。

训练把每条记录同时写进输出目录的 `metrics.jsonl` 和 stdout。启用 SwanLab 后还可在看板查看；默认项目名为 `agentic-rl-lab-grpo`，选择 `03-grpo.py` 时沿用 `agentic-rl-lab-grpo-tashan`。

| 指标 | 产生位置 | 含义 |
| --- | --- | --- |
| `reward` | `metrics.rollout_metrics` | 对每题组内奖励取平均，再对本轮各题取平均。 |
| `frac_degenerate` | `metrics.rollout_metrics` | 本轮组内所有回答奖励相同的题目比例。 |
| `rollout/avg_gen_len` | `metrics.rollout_metrics` | 所有回答的平均 token 数。 |
| `datums` / `train_tokens` | `metrics.rollout_metrics` | 优势非零的回答数 / 这些回答的 token 数。优势为 0 的回答仍然参与前向，只是贡献零梯度，不计入这两个数。 |
| `torch/loss` | `train_torch.main` | 本轮各微批损失之和，量纲依赖 `--reduction`，见下。 |
| `torch/backward_calls` | `train_torch.update_policy` | 本轮调用了多少次 `loss.backward()`，等于微批个数。 |
| `train/update_skipped` | `train_torch.main` | 本轮没有更新时为 1。 |
| `train/optimizer_updates` | `train_torch.main` | 从启动起已经执行的优化器更新次数。 |
| `train/data_cursor_consumed` | `train_torch.main` | 已经从数据集取走的题目数（含重复取用）。 |
| `cispo/*` | `metrics.loss_metrics` | 只有 `--loss-fn cispo` 才写出，见下。 |
| `loss_mean` | `metrics.loss_metrics` | 只有 `--loss-fn cispo` 才写出；展示用口径，见下。 |

`tutorial/step` 从 0 开始。最终 LoRA 权重和训练状态写入 `final/`。

## 两处容易读错的口径

**`torch/loss` 的量纲随 `--reduction` 变化。** 选 `sum` 时它是本轮的 token 损失求和，选 `token_mean` 时它是求和除以整轮有效 token 数。因此不要跨越不同 reduction 比较 `torch/loss`，也不要把 IS/PPO 的 `torch/loss` 与 CISPO 的 `loss_mean` 画在同一条曲线上。

**`loss_mean` 的分母包含提示词的右移占位。** 它沿用原章展示指标的口径（`len(prompt_tokens) - 1 + 回答 token 数`），只用于展示，不参与反向传播；实际反向用的是回答 token 的求和目标。同一目录下的 `cispo/train_tokens` 才是纯回答 token 数。

## 阶段计时与显存

`performance/*` 由 `start_phase_measurement` / `finish_phase_measurement` 写入。每次测量开始时都会 `reset_peak_memory_stats`，所以 `cuda_peak_allocated_bytes` 只代表**该阶段内部**的峰值，不能跨阶段取最大值当成整轮峰值。

## 保存产物

`final/` 与 `step-N/` 里都有 PEFT 适配器、tokenizer 和 `training_state.pt`（优化器状态与 RNG 状态）。当前仓库没有读取 `training_state.pt` 的续训入口，它只是落盘的训练状态，不能当作“支持断点续训”的证据。最后一轮如果正好命中 `--save-every`，会同时写出 `step-N` 和 `final` 两份相同权重。
