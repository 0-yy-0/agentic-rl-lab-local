# 查看 GRPO 训练记录

下表只对 GRPO 章成立，其它章的键与更新次数都可能不同。记录都会打印到 stdout，启用 SwanLab 后在看板里也能看到；默认项目名 `agentic-rl-lab-grpo`，`--source-script 03-grpo.py` 时用 `agentic-rl-lab-grpo-tashan`。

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

**`torch/loss` 的量纲随 `--reduction` 变化。** `sum` 是本轮 token 损失求和，`token_mean` 是求和除以整轮有效 token 数。IS/PPO 的 `torch/loss` 与 CISPO 的 `loss_mean` 也是两种量纲，不能画在一条曲线上。

**`loss_mean` 的分母包含提示词的右移占位。** 分母是 `len(prompt_tokens) - 1 + 回答 token 数`，沿用 `experiments/grpo/03-grpo.py` 的展示口径，不参与反向传播；反向用的是回答 token 的求和目标。`cispo/train_tokens` 才是纯回答 token 数。

## 保存产物

`final/` 与 `step-N/` 里都有 PEFT 适配器、tokenizer 和 `training_state.pt`（优化器状态与 RNG 状态）。仓库里没有读取 `training_state.pt` 的续训入口。最后一轮如果正好命中 `--save-every`，会同时写出 `step-N` 和 `final` 两份相同权重。
