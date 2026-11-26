# 在本地跑 general-opd（DeepMath OPD）

**运行条件**：不需要外部服务与 PyTRIO 账号；student 与 teacher 都是本机加载的 HF 权重，教师打分也走本地前向。需要自备 Qwen3.5-4B 基座、教师权重（默认 `Qwen/Qwen3.8-27B`，占另一张卡或额外显存）和 DeepMath-103K 数据（原章从 ModelScope 取数，落在 `experiments/general-opd/datasets/`）。

## 本章跑什么

student 用当前策略对 DeepMath 的 `question` 采样 completion 并保存逐 token 旧 logprob；teacher 不重新生成答案，只对同一条 `prompt + completion` 计算逐 token logprob。两者相减得到 `reverse_kl = student_logprob - teacher_logprob`，取 `-kl_penalty_coef * reverse_kl` 作为 advantage，用 importance sampling 更新 student。数据只读 `question`，不使用标准答案，因此没有正确率指标，日志看 `opd/reverse_kl_mean`。

## 与原章的差异

原章的 student 与 teacher 都是远端 LoRA client；本地版是两份本地权重，教师需要自己准备（默认 `Qwen/Qwen3.8-27B`），放不下时可以换更小的同词表模型，或指向已训练好的 adapter。数据只读 `question`，没有正确率指标，日志看 `opd/reverse_kl_mean`。

## torch 与 verl 的差异

torch 侧在循环里逐题采样、逐 token 求 teacher 与 student 的差，再对微批累积梯度。verl 侧数据收集相同，只是把 Datum 交给 `TrainingWorker`，用 `loss_kind="importance_sampling"` 更新，`token_mean` 的分母是 completion token 数。reverse KL 的定义两个后端共用 `common.py`。

## 环境要求

- 先装共享层，见 [local/README.md](../../../local/README.md)。torch 路径按 [local/requirements-torch.txt](../../../local/requirements-torch.txt)，verl 路径另需 verl 与 FSDP2。
- student 与 teacher 必须词表一致：OPD 直接在相同 token ID 上作差，词表不同无法对齐。
- 教师模型是本机权重，不是外部 API；`--teacher-model-path` 可指向已训练好的 LoRA adapter，不传就用 `--teacher-base-model`。
- teacher 显存由 `TEACHER_DEVICE`（默认 `cuda:1`）和 `--teacher-max-memory` 控制。

## 入口命令

```bash
bash experiments/general-opd/local/run_torch.sh
bash experiments/general-opd/local/run_verl.sh
```

两个脚本都先 `cd` 到仓库根，再调对应入口；额外参数用 `"$@"` 透传，例如 `--mode async`、`--steps 1`。verl 路径的 rank 数由 `NPROC_PER_NODE` 控制（默认 1）。`--mode sync` 逐题等待采样，`--mode async` 用 `asyncio.gather` 并发提交本轮全部题目。

## 公开超参来源

下表取自原章 [readme.md](../readme.md) 与 `01-demo-sync.py`、`02-demo-async.py` 的 argparse 默认值，两个 `run_*.sh` 用的是快速运行那一档：

| 参数 | 值 |
| --- | ---: |
| 轮数 `--steps` | 10 |
| 每轮题数 `--batch-size` | 4 |
| 每题回答数 `--group-size` | 4 |
| 每条 completion token 上限 `--max-tokens` | 512 |
| 采样题目数 `--sample-size` | 100 |
| 学习率 `--learning-rate` | 1e-5（原章默认） |
| 采样刷新间隔 `--sampler-refresh-steps` | 1（严格 on-policy） |

教师默认 `Qwen/Qwen3.8-27B`，与 [common.py](common.py) 的 `TEACHER_BASE_MODEL` 一致；显式传 `--teacher-base-model` 时以命令行为准。

## 适配层文件（可跳过）

| 文件 | 作用 |
| --- | --- |
| [common.py](common.py) | 原章参数装配（`--mode` 选 01/02 脚本）、采样参数、同步/异步采集、指标口径 |
| [train_torch.py](train_torch.py) | PyTorch 后端：微批累加梯度，整轮一次 `optimizer.step()` |
| [train_verl.py](train_verl.py) | verl 后端：原生 FSDP2 `TrainingWorker` 执行同一批 Datum |
| [run_torch.sh](run_torch.sh) | torch 固定参数入口 |
| [run_verl.sh](run_verl.sh) | verl 固定参数入口（`torchrun`） |
