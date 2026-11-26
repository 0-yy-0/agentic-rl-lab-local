# DAPO / GRPO 对照（本地执行）

**运行条件**：不需要外部服务与 PyTRIO 账号；模型、采样与更新都在本机，不调用云训练。需要自备一张 CUDA GPU、Qwen3.5-4B 的 Hugging Face 快照，并用原章 `prepare_data.py` 生成 `experiments/dapo/datasets/` 下的训练数据（该目录不入库）。

## 本章跑什么

把原章 `experiments/dapo/train.py` 的采样、补采（Dynamic Sampling）、奖励和
PPO/GRPO 目标原样搬到一个本地模型上跑，两处后端各一份入口：

- Torch 后端自己写显式反向传播与 Adam 更新，`microbatch` 只影响显存，不改整轮分母。
- verl 后端用原生 `TrainingWorker`（FSDP2）执行同一次更新，损失函数由本章注册。

算法开关仍只有原章的 `--algorithm grpo|dapo` 一个变量：GRPO 是回答等权、
DAPO 是 token 等权 + 补采 + Soft Overlong。

## 与原章的差异

原章在 PyTRIO 上做远端采样与训练；本地版把同一套 `train.py` 函数接到 HF 模型加 PEFT 上，补采与 Soft Overlong 仍由原章函数决定。算法开关仍只有 `--algorithm`，超参默认值全部来自原章 parser。采样器按 CUDA 批量生成组织，CPU 上会退回逐条生成。

## torch 与 verl 的差异

torch 侧直接调用原章 `make_ppo_loss_fn`，再按 `--reduction` 给每批加权（token 等权按 token 数，回答等权按条数）后累积，整轮一次 `optimizer.step()`，microbatch 只影响显存。verl 侧把本章 `dapo_loss` 注册成策略损失，整轮分母经 `loss_normalizer` 传进框架；补采仍在章节循环里完成，verl 只负责这一次更新。

## 环境要求

- Python 3.12，一张 CUDA GPU。本地采样器按批量生成组织；CPU 上只能逐条生成（`--generation-physical-batch-size` 传非 1 会直接报错）。
- 依赖见 `local/requirements-torch.txt`（transformers / peft / swanlab 等）；
  verl 后端另需原生 verl 与 vLLM。
- 采样器是本地实现，但它的请求/数据类型来自 `pytrio`（已包含在 [`local/requirements-torch.txt`](../../../local/requirements-torch.txt) 里）；
  这里只用它的类型，不连接任何服务端。

## 入口命令

```bash
# Torch 后端
python experiments/dapo/local/train_torch.py --algorithm dapo --max-steps 20

# verl 后端（torchrun 启动，NPROC_PER_NODE 控制卡数）
NPROC_PER_NODE=1 bash experiments/dapo/local/train_verl.sh --algorithm dapo --max-steps 20

# AIME25 评测（复用原章 prompt / 采样参数 / 汇总函数）
python experiments/dapo/local/eval_torch.py --model-path <adapter 目录> --output eval-results.jsonl
```

`--algorithm` 与 `--max-steps` 是原章必填项，其余默认值沿用原章。

## 公开超参来源

全部来自原章 `experiments/dapo/train.py` 的 `parse_args` 与 `PRESETS`
（clip 0.8/1.2 与 0.8/1.28、`reduction`、`dynamic_sampling`、`soft_overlong`、
`max_candidate_multiplier` 等）。本目录只补设备、dtype、LoRA、microbatch、
logprob 分块与生成物理批这些执行选项，不复制算法超参。

## 适配层文件

| 文件 | 作用 |
|---|---|
| `common.py` | 原章加载、补采流程、reward/advantage 转换、指标与 `run_config` 落盘 |
| `eval_torch.py` | 评测入口壳，转发到共享 `local.eval_runtime.run_aime` |
| `train_torch.py` | Torch 反传与 Adam 更新 |
| `train_verl.py` | verl 原生 worker + 本章 `dapo_loss` |
| `train_verl.sh` | `torchrun` 启动脚本 |
