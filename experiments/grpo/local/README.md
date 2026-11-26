# 在本地 GPU 上学习 GRPO

用单张 GPU 和 Qwen3.5-4B 运行[原章 GRPO](../readme.md)。先[安装环境](../../../local/README.md)，再选择：

- [用 PyTorch 运行](torch.md)：在 [train_torch.py](train_torch.py) 中查看生成、反向传播和参数更新。
- 用 verl 运行：先 `prepare_verl.py` 转数据，再由 [train_verl.sh](train_verl.sh) 启动，参数放在 [verl.yaml](verl.yaml)。

| 原章示例 | 轮数 | 每轮题数 | 每题回答数 | 每条 token 上限 |
| --- | ---: | ---: | ---: | ---: |
| 管线检查 | 1 | 2 | 2 | 64 |
| 快速运行 | 10 | 4 | 8 | 512 |
| 比较 IS、PPO、CISPO | 各 30 | 4 | 8 | 512 |

两个入口读取同一组参数，上表三行是同一实验的三组取值。管线检查用缩小配置只验证数据、生成与保存流程；三组损失示例各跑 30 轮，曲线不足以判断算法优劣。

## 入口命令

```bash
# PyTorch 后端
python -m experiments.grpo.local.train_torch --source-script 01-demo-sync.py

# verl 后端：先把 GSM8K 按原章顺序写成 JSONL，再启动原生 verl
python -m experiments.grpo.local.prepare_verl --source-script 01-demo-sync.py
bash experiments/grpo/local/train_verl.sh trainer.n_gpus_per_node=1
```

`--source-script` 决定题面后缀与 SwanLab 项目名，两个后端共用；`trainer.n_gpus_per_node` 必须显式给出。原章 `--all-data` 对应 verl 的 `tutorial_all_data=true`，最后一轮按剩余题数更新。

## 与原章采样的关系

原章的同步示例逐题等待采样，异步示例把本轮题目一次性提交后再汇总。本章的实现是第三种调度：先把本轮所有题目的回答拼成一个批次提交给 GPU，收齐后同步等待全部返回，没有原异步示例那种提交与回传的重叠，也不是逐题等待。

三者都会在收齐本轮回答之后才更新策略，但**退化轮不更新**：整轮所有题组奖励相同时不存在组内优势，`update_policy` 直接返回，`train/optimizer_updates` 不增加。verl 后端由 `tutorial_sync` 训练器做同样的跳过。

`--source-script` 选择原脚本对应的提示词与 SwanLab 项目名。`01-demo-sync.py` 与 `02-demo-async.py` 在本章走同一支提示词和同一项目名，选它们得到的行为相同；只有 `03-grpo.py` 不同（答题后缀没有前导空格，项目名用 `agentic-rl-lab-grpo-tashan`）。

## 与原章的差异

原章把 LoRA 前向反向、优化器与采样都交给 PyTRIO；这里用单卡 HF 模型加 PEFT，采样在训练进程内完成。模型与 LoRA rank 沿用原章默认值（32），但目标模块要自己用 `--target-modules` 指定（含 `lm_head`），温度与 top-p 只能取 1，否则旧 logprob 与采样分布对不上。

## torch 与 verl 的差异

torch 侧把采样、组优势、损失和 `optimizer.step()` 摊在 `train_torch.py` 里。verl 侧把同一份 [loss.py](loss.py) 和 [task.py](task.py) 的组优势注册成 `tutorial_grpo` 的优势估计与 `tutorial_grpo_is` 策略损失，采样、权重同步、多卡和保存由 verl 执行。

损失的服务端 reduction 未从原脚本核实，所以两个后端都要显式选择：`token-mean` 分母只数有训练信号的生成 token，`token-sum` 直接求和。这是本地公开选择，不声称等同未公开的 PyTRIO 服务端口径。

## 代码路线

从 [train_torch.py](train_torch.py) 的 `main` 开始阅读。`collect_rollouts` 生成回答、评分并计算组内优势。`update_policy` 使用生成时保存的旧 logprob 和带梯度的当前 logprob 计算[损失](loss.py)，再更新一次策略。

例如，同一道题的两个回答得到奖励 `[1, 0]`，组内平均奖励为 `0.5`，优势为 `+0.5` 和 `−0.5`。两条回答各有 3 个和 5 个有效 token 时，示例命令对这 8 个 token 的损失求和。提示词、填充位置和整组零优势样本不计入训练目标。

训练输出与 CISPO 展示指标见[日志说明](../../../local/LOGGING.md)。

## 适配层文件

| 文件 | 作用 |
|---|---|
| `task.py` | 复用原章的题面、few-shot、判分与组内优势公式 |
| `loss.py` | IS / PPO / CISPO 目标的唯一定义，两个后端共用 |
| `metrics.py` | rollout 指标与 CISPO 裁剪统计 |
| `train_torch.py` | torch 入口：采样 → 组优势 → 损失 → 反向 → step |
| `prepare_verl.py` | GSM8K → verl 可读 JSONL，保留原章顺序与脚本名 |
| `verl_extensions.py` | verl 侧的 `tutorial_grpo` 优势估计与三种策略损失注册 |
| `verl.yaml` | 原生 verl 配置；`defaults` 引用共享层 `verl_base` |
| `train_verl.sh` | verl 启动脚本，导出 `TUTORIAL_ROOT` 后交给 Hydra |

改写损失函数时先改 `loss.py`，两个后端会同时生效；`verl.yaml` 里只放数值和模式名。
