torch_verified: verified
verl_verified: verified
external_service: 需要 Hugging Face 下载 Qwen3.5-4B 基座；训练/评测数据来自 `00-prepare-data.py` 生成的本地 JSONL，不调用云训练服务
notes: §四 pytrio-jev 轮数锁已修（epochs × 每 epoch 完整批，不再写死 270）

# pytrio-jev / local

JEV（joint evidence verification）式的受限 softmax SFT：把含 marker 骨架的完整 prompt 一次前向，
在每个 marker 位置读「下一个 token」的 top-k 分布，过滤到该字段候选符号后归一化，用温度校准
（原章 `experiments/pytrio-jev/calibrate.py`，本目录不重复实现）后的分布做决策与指标
（`eval.py` 的五个 suite）。

本目录是原章 `train.py` / `inference.py` / `eval.py` / `calibrate.py` 的本地执行层，原章脚本零改动复用：
数据编码、marker 位置、候选符号、五项指标口径全部来自原章。

## 环境

- Python 3.10+、`torch`（bf16 需要 CUDA GPU）、`peft`、`transformers`、`numpy`、`swanlab`。
- verl 后端另需 `verl` 与 `torch.distributed.run`；本章两个后端都已验收，但都按单 rank 单 GPU 组织。
- 本目录不需要 `pytrio` 包：`SamplingParams` / `ModelInput` 只在原章脚本的类型注解里出现，
  本地实现走 `local/sampling.py` 的 `TorchSampler`。

## 入口

```bash
python experiments/pytrio-jev/00-prepare-data.py                 # 先生成训练/评测 JSONL
bash experiments/pytrio-jev/local/run_torch.sh                   # torch 后端
bash experiments/pytrio-jev/local/run_verl.sh                    # verl 后端
python experiments/pytrio-jev/local/inference.py --weights outputs/pytrio-jev-torch/<tag>/adapter
python experiments/pytrio-jev/local/eval.py --weights outputs/pytrio-jev-torch/<tag>/adapter --suite all
```

说明：

- `run_*.sh` 里写的是 `--swanlab-mode online`，没有 SwanLab 账号时在命令末尾追加
  `--swanlab-mode offline` 覆盖即可（参数按顺序生效）。
- `run_verl.sh` 固定单 rank（`nproc_per_node=1`），并要求 `JEV_PYTHON` 指向可执行解释器，
  用于锁定本次验收使用的运行时；其他环境把它设成 `$(which python)` 即可。
- `inference.py` 不传 `--input` 时使用内置的一条小样例（同一 schema：`id` / `state` / `questions`）。

## 超参来源

`--epochs` `--batch-size` `--save-every` `--loss-reduction` `--microbatch-size` `--max-samples`
全部沿用原章 `train.py` 的默认值与校验（`common.py:training_arguments` 经 `source_args` 装配）。

## 文件

| 文件 | 作用 |
|---|---|
| `common.py` | 训练/推理参数装配，PEFT adapter 与采样器加载 |
| `train_torch.py` | torch 后端 masked SFT（已验收） |
| `train_verl.py` | verl 后端 masked SFT（已验收） |
| `inference.py` | 单条记录的候选分布与决策输出 |
| `eval.py` | 五个 suite 的 accuracy / ECE / Brier |
| `run_torch.sh` / `run_verl.sh` | 两个后端的推荐启动命令 |

适配层：本章没有私有适配模块，全部走 `local/` 共享包（`upstream` / `distillation_ops` /
`sampling` / `verl_worker` / `torch_runtime` / `tracking`）。
