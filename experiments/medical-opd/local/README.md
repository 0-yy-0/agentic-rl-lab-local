# medical-opd / local

**运行条件**：需要从 Hugging Face 下载 Qwen3.5-4B 基座与 MedQA-zh / C-Eval 数据集；`pytrio` 只用于 `SamplingParams` / `ModelInput` 数据类型，不调用云训练服务。OPD 阶段的教师是另装的本地权重（`--teacher-base-model` / `--teacher-model-path`，设备由 `--teacher-devices` 指定），SFT 阶段不需要教师。

四阶段医疗蒸馏的本地执行层：`02-medical-sft`（masked SFT）→ `03-medical-opd-*`（医疗 OPD）
→ `04-ceval-opd-async`（C-Eval 续训）→ `05-interleaved-multi-teacher-opd`（多教师交替）。

本目录只做编排：原章脚本（`experiments/medical-opd/*.py`）一个字节都不改，数据加载、prompt、
任务调度、指标口径全部经 `load_module` 直接复用；本地新增的只有参数装配、teacher 路由和
torch / verl 两套后端的最小差异。

## 与原章的差异

原章每个阶段都新建远端 LoRA client；本地版用本地权重，四个阶段靠 adapter 目录串联，SFT 的 assistant-only mask 与 OPD 的逐 token 目标都取原章实现。教师是本地权重，按 `--teacher-devices` 分卡；多教师阶段按任务路由到对应教师。

## torch 与 verl 的差异

torch 侧各阶段自己完成反向与 Adam 更新。verl 侧 `train_verl.py` 只把阶段采到的 Datum 交给 `TrainingWorker`：SFT 用 `cross_entropy` 加 weights，OPD 用 `importance_sampling`，`token_mean` 时以 completion token 数作分母。教师打分在采样循环里完成，与用哪个后端更新无关。

## 环境

- Python 3.10+、`torch`（bf16 需要 CUDA GPU）、`peft`、`transformers`、`datasets`、`numpy`、`swanlab`。
- verl 后端另需 `verl` 与 `torchrun`。
- 依赖里的 `pytrio`（[`local/requirements-torch.txt`](../../../local/requirements-torch.txt)）只为拿到 `trio.SamplingParams` / `trio.ModelInput` 两个数据类型；
  不需要登录，也不会创建 `ServiceClient`。

## 入口

```bash
bash experiments/medical-opd/local/run_torch.sh sft                 # SFT
SFT_ADAPTER=outputs/medical-sft-torch bash experiments/medical-opd/local/run_torch.sh medical
STUDENT_STATE=outputs/medical-opd-torch bash experiments/medical-opd/local/run_torch.sh ceval
bash experiments/medical-opd/local/run_verl.sh  <同上四个阶段>       # verl 后端
python experiments/medical-opd/local/eval.py --suite medical          # MedQA-zh / C-Eval 评测
```

`run_verl.sh` 用 `NPROC_PER_NODE`（默认 1）启动 torchrun；多 rank 时请自行确认
`batch-size` 与每 rank 的 `--teacher-devices` 分配（`load_teacher` 会校验数量）。

## 超参来源

`--batch-size` / `--group-size` / `--max-tokens` / `--learning-rate` / `--save-every-steps` 等
全部沿用原章脚本的默认值与校验（见 `common.py:arguments` 里的 `source_args`），
`run_*.sh` 里写的只是四阶段的推荐起点，可用命令行覆盖。

## 文件

| 文件 | 作用 |
|---|---|
| `common.py` | 参数装配、teacher 路由、rollout 调度、指标与 checkpoint 日志 |
| `sft_common.py` | SFT 阶段的参数与指标 |
| `train_sft_torch.py` / `train_sft_verl.py` | assistant-only masked SFT，两后端 |
| `train_torch.py` / `train_verl.py` | OPD / C-Eval / 多教师三阶段的 torch 与 verl 后端 |
| `eval.py` | MedQA-zh 与 C-Eval 本地评测 |

适配层：只保留 `local/` 共享包（`upstream` / `distillation_ops` / `sampling` / `verl_worker` /
`torch_runtime` / `tracking`）与上述 9 个文件，本章没有额外的私有适配模块。
