# opsd / local

**运行条件**：需要从 Hugging Face 下载 Qwen3.5-4B 基座与 AIME25 数据（原章 `00-datasets.py`）；`pytrio` 只用于 `SamplingParams` / `ModelInput` 数据类型，不调用云训练服务。teacher 不需要另外的权重文件：它就是同一个模型在关掉 LoRA adapter 时的前向。

On-Policy Self-Distillation：student 只看题目生成轨迹，固定 base teacher 额外看到特权参考解答，
用 teacher 与 student 的逐 token 差构造 reverse-KL 目标。本目录是 `01-opsd-{sync,async}.py` 的
本地执行层，原章脚本零改动复用。

两个入口共用 `common.py` 的数据收集，差别只在更新那一步由谁执行。

## 与原章的差异

原章的 student 与 teacher 是两个远端 client；本地版只有一个模型：teacher 用 `disable_adapter()` 做 base 前向，不额外占一份显存，也不需要教师权重文件。AIME25 数据仍由原章 `00-datasets.py` 准备，rollout 与指标口径取原章。

## torch 与 verl 的差异

torch 侧手写逐 token 的 `student_logprob - teacher_logprob` 目标与梯度累积。verl 侧只换更新：同一批 Datum 走 `loss_kind="importance_sampling"`，`token_mean` 的分母是 completion token 数；teacher 打分仍在采样循环里完成。

## 环境

- Python 3.10+、`torch`（bf16 需要 CUDA GPU）、`peft`、`transformers`、`datasets`、`numpy`、`swanlab`。
- verl 后端另需 `verl` 与 `torchrun`。
- 依赖里的 `pytrio`（[`local/requirements-torch.txt`](../../../local/requirements-torch.txt)）只为两个数据类型；不登录、不创建 `ServiceClient`。

## 入口

```bash
bash experiments/opsd/local/run_verl.sh                                  # verl 后端
NPROC_PER_NODE=2 bash experiments/opsd/local/run_verl.sh                 # 多 rank
bash experiments/opsd/local/run_torch.sh                                 # torch 后端
python experiments/opsd/local/eval.py --model-path outputs/opsd-verl/step000100/adapter
```

`eval.py` 跑 AIME25 的 Average@N / Pass@N，指标口径来自原章 `00-eval-aime25.py`。

## 超参来源

`--steps` `--batch-size` `--group-size` `--max-tokens` `--max-concurrency` `--kl-penalty-coef` 等
全部沿用原章 `01-opsd-*.py` 的默认值与校验（`common.py:arguments` 经 `source_args` 装配），
`run_*.sh` 里的是推荐起点，可覆盖。

## teacher 打分接口

原章以 `teacher_client.completion_logprobs*` 调用 teacher，而 PyTRIO SDK 0.2.9 的客户端只有
`compute_logprobs*`；`common.py` 的 `PromptCompletionTeacher` 因此把 `compute_logprobs*` 作为
真实入口，并保留旧名作为别名，两个后端都经 `make_teacher` 构造，语义一致。

## 文件

| 文件 | 作用 |
|---|---|
| `common.py` | 参数装配、采样参数、并发 rollout、teacher 适配器、指标与 checkpoint 日志 |
| `train_torch.py` | torch 后端 |
| `train_verl.py` | verl 后端 |
| `eval.py` | AIME25 本地评测 |

适配层：`common.py` 内的 `PromptCompletionTeacher` / `make_teacher` 是本章唯一的私有适配层，
用于对齐 SDK 0.2.9 的 logprob 命名；其余全部走 `local/` 共享包。
