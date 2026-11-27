# pytrio-jev：marker 位置的受限 softmax SFT

在本机跑 `experiments/pytrio-jev/train.py` 的 JEV 训练：把含 marker 骨架的整段 prompt 一次前向，只在这些 marker 位置读下一个 token 的 top-k 分布，过滤到该字段的候选符号后归一化，用校准温度算决策与指标。数据由 `experiments/pytrio-jev/00-prepare-data.py` 下到 `experiments/pytrio-jev/datasets/`。环境见[本地运行环境](../../../local/README.md)，本目录不 import `pytrio`。

## 入口命令

```bash
python experiments/pytrio-jev/00-prepare-data.py

bash experiments/pytrio-jev/local/run_torch.sh
JEV_PYTHON="$(which python)" bash experiments/pytrio-jev/local/run_verl.sh

python experiments/pytrio-jev/local/inference.py --weights outputs/pytrio-jev-torch/pytrio-jev-qwen35-4b-step-<N>
python experiments/pytrio-jev/local/eval_torch.py --weights outputs/pytrio-jev-torch/pytrio-jev-qwen35-4b-step-<N> --suite all
```

两个 `run_*.sh` 默认 `--swanlab-mode online`，没有账号时在末尾追加 `--swanlab-mode offline`。`run_verl.sh` 强制单 rank，并要求 `JEV_PYTHON` 指向可执行解释器，训练进程就是它启动的。`inference.py` 不传 `--input` 时跑内置的一条样例。

## 输出

Torch 写到 `outputs/pytrio-jev-torch/<weights-name>-step-<N>`，verl 写到 `outputs/pytrio-jev-verl/<weights-name>-step-<N>`。`<weights-name>` 默认 `pytrio-jev-qwen35-4b`，来自 `--base-model` 的 slug；每 60 步存一次，结束时无论是否整除都再存一次。torch 的 checkpoint 目录本身就是 adapter，verl 目录里另有 `adapter/`。`eval_torch.py` 把结果写到 `experiments/pytrio-jev/outputs/eval-<tag>.json`。

## 目标定义

`common.py` 复用 `experiments/pytrio-jev/train.py` 的编码、marker 位置、候选符号和五项指标；本地只替换训练循环。损失是 marker 位置上的受限交叉熵：非 marker 位置的权重为 0，不参与梯度。步数按 `--epochs` 与完整批算出，最后一个不满批丢弃，与脚本一致。

## torch 与 verl

torch 侧对 `weights != 0` 的位置手写交叉熵，按 `--microbatch-size` 累积梯度，每凑满一个 `--batch-size` 做一次 `optimizer.step()`。verl 侧把同一份 Datum 交给 `TrainingWorker`，用 `loss_kind="cross_entropy"` 与 `--loss-reduction` 更新。两边都是单 rank 单卡，没有数据并行。

## 与 experiments/pytrio-jev/train.py 的差别

远端 LoRA client 换成本地 PEFT；`SamplingParams` / `ModelInput` 只出现在原脚本的类型注解里，本地采样走 `local/sampling.py` 的 `TorchSampler`。温度校准仍用 `experiments/pytrio-jev/calibrate.py` 产出的 `calibration.json`，经 `--calibration` 传给 `eval_torch.py`，本目录不重复实现。

## 本章文件

- `common.py`：训练/推理参数装配、adapter 与采样器加载
- `train_torch.py` / `train_verl.py`：masked 受限 softmax SFT 两后端
- `inference.py`：单条记录的候选分布与决策
- `eval_torch.py`：五个 suite 的 accuracy / ECE / Brier
- `run_torch.sh` / `run_verl.sh`：两个后端的启动脚本
