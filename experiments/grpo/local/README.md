# 在本地 GPU 上学习 GRPO

用单张 GPU 和 Qwen3.5-4B 跑 [GRPO](../readme.md) 的本地版，不连 PyTRIO。环境见[本地运行环境](../../../local/README.md)，之后选一个后端：

- [用 PyTorch 运行](torch.md)：生成、反向传播和参数更新都在 [train_torch.py](train_torch.py) 里。
- 用 verl 运行：先 `prepare_verl.py` 转数据，再由 [train_ppo.sh](train_ppo.sh) 启动，参数放在 [verl.yaml](verl.yaml)。

| 示例 | 轮数 | 每轮题数 | 每题回答数 | 每条 token 上限 |
| --- | ---: | ---: | ---: | ---: |
| 管线检查 | 1 | 2 | 2 | 64 |
| 快速运行 | 10 | 4 | 4 | 1024 |
| 比较 IS、PPO、CISPO | 各 30 | 4 | 4 | 1024 |

默认每轮 4 道题、每题 4 条回答、每条最多 1024 token；管线检查缩到 2 × 2 × 64，只验证数据、生成与保存流程。两个后端读同一组参数。

## 入口命令

```bash
# PyTorch 后端
python -m experiments.grpo.local.train_torch --source-script 01-demo-sync.py

# verl 后端：先把 GSM8K 按源脚本顺序写成 JSONL，再启动原生 verl
python -m experiments.grpo.local.prepare_verl --source-script 01-demo-sync.py
bash experiments/grpo/local/train_ppo.sh
```

`--source-script` 决定题面后缀与 SwanLab 项目名，两个后端共用。`trainer.n_gpus_per_node` 默认单卡（`local/verl_base.yaml`），多卡时在命令行覆盖。源脚本的 `--all-data` 对应 verl 的 `tutorial_all_data=true`，最后一轮按剩余题数更新。

## 用 verl 自带算法做对照

`verl_native.yaml` 用同一份数据、prompt、组数与步数，只把算法换成 verl 自带的 `adv_estimator: grpo`（减组均值、不除标准差）与 `policy_loss: vanilla`（ε=0.2 对称裁剪）。它不走 `tutorial_sync`：每轮仍只有一次更新，但不跳过零优势轮。

```bash
CONFIG_NAME=verl_native bash experiments/grpo/local/train_ppo.sh trainer.total_training_steps=10
```

这是对照入口，本章结论以 `verl.yaml` 的结果为准。

## 和 01-demo-sync.py、02-demo-async.py 的采样调度差别

`01-demo-sync.py` 逐题等待采样，`02-demo-async.py` 把本轮题目一次性提交后再汇总。本章是第三种调度：先把本轮所有题目的回答拼成一个批次提交给 GPU，收齐后同步等待全部返回，没有提交与回传的重叠，也不是逐题等待。

三者都在收齐本轮回答之后才更新策略，但退化轮不更新：整轮所有题组奖励相同时不存在组内优势，`update_policy` 直接返回，`train/optimizer_updates` 不增加。verl 后端由 `tutorial_sync` 训练器做同样的跳过。

`--source-script` 同时选题面和 SwanLab 项目名。`01-demo-sync.py` 与 `02-demo-async.py` 在本章走同一支提示词和同一项目名；`03-grpo.py` 不同（答题后缀没有前导空格，项目名 `agentic-rl-lab-grpo-tashan`）。

## 和 experiments/grpo/03-grpo.py 的差别

`03-grpo.py` 把 LoRA 前向反向、优化器与采样都交给 PyTRIO；这里用单卡 HF 模型加 PEFT，采样在训练进程内完成，LoRA rank 沿用 32。默认目标模块见 `local/torch_runtime.py` 的 `TARGET_MODULES`（注意力 + MLP，不含 `lm_head`），原因见 [local/README.md](../../../local/README.md)。

## torch 与 verl 的差异

torch 侧把采样、组优势、损失和 `optimizer.step()` 摊在 `train_torch.py` 里。verl 侧把同一份 [loss.py](loss.py) 和 [task.py](task.py) 的组优势注册成 `tutorial_grpo` 的优势估计与 `tutorial_grpo_is` 策略损失，采样、权重同步、多卡和保存由 verl 执行。

两个后端都要显式选 reduction：`token-mean` 分母只数有训练信号的生成 token，`token-sum` 直接求和。

## 与 verl 原生默认的差异

| 环节 | verl 默认 | 本章 |
|---|---|---|
| 优势估计 | `compute_grpo_outcome_advantage`：(r−mean)/std | 只减组均值，不除 std（`task.py` 的 `group_advantages`） |
| 训练循环 | 补采失败的题组（`sync_refill_failed_groups`） | 一批拿满，不补采；题组不齐直接报错 |
| 优化器更新 | 按 `ppo_epochs` 与 `ppo_mini_batch_size` 分块更新 | 每轮只更新一次，整轮零优势时跳过 |
| 保存 | 按 `save_freq` 周期保存 | `save_freq: 10`，10 轮以内只在结束存一次 |

## 代码路线

从 [train_torch.py](train_torch.py) 的 `main` 开始阅读。`collect_rollouts` 生成回答、评分并计算组内优势。`update_policy` 使用生成时保存的旧 logprob 和带梯度的当前 logprob 计算[损失](loss.py)，再更新一次策略。

例如，同一道题的两个回答得到奖励 `[1, 0]`，组内平均奖励为 `0.5`，优势为 `+0.5` 和 `−0.5`。两条回答各有 3 个和 5 个有效 token 时，示例命令对这 8 个 token 的损失求和。提示词、填充位置和整组零优势样本不计入训练目标。

训练输出与 CISPO 展示指标见[日志说明](../../../local/LOGGING.md)。

## 适配层文件

| 文件 | 作用 |
|---|---|
| `task.py` | 复用 `--source-script` 选中脚本的题面、few-shot、判分与组内优势公式 |
| `loss.py` | IS / PPO / CISPO 目标的唯一定义，两个后端共用 |
| `metrics.py` | rollout 指标与 CISPO 裁剪统计 |
| `train_torch.py` | torch 入口：采样 → 组优势 → 损失 → 反向 → step |
| `prepare_verl.py` | GSM8K → verl 可读 JSONL，保留源脚本顺序与脚本名 |
| `verl_registry.py` | verl 侧的 `tutorial_grpo` 优势估计与三种策略损失注册 |
| `verl.yaml` | 原生 verl 配置；`defaults` 引用共享层 `verl_base` |
| `train_ppo.sh` | verl 启动脚本，导出 `TUTORIAL_ROOT` 后交给 Hydra |

改写损失函数时先改 `loss.py`，两个后端会同时生效；`verl.yaml` 里只放数值和模式名。
