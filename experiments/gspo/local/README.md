# GSPO（序列级重要性比率裁剪）

**运行条件**：不需要外部服务与 PyTRIO 账号；模型与采样都在本机，不调用云训练。需要自备一张 CUDA GPU、Qwen3.5-4B 的 Hugging Face 快照，并用原章 `prepare_data.py` 生成 `experiments/gspo/datasets/` 下的训练数据；verl 后端另需原生 verl 与 vLLM。

## 本章跑什么

原章 `experiments/gspo/train.py` 一次采齐 `groups_per_step × group_size` 个回答、
不做补采，按「整条回答的序列比率」做裁剪。两处后端共用同一份目标：

- `loss.py` 定义唯一的 GSPO 目标与裁剪宽度（`CLIP_LOW` / `CLIP_HIGH`），
  分母是**过滤前**的原始回答数（组数 × `group_size`），退化组只把目标置 0。
- Torch 后端逐 microbatch 累积贡献，一次 `optimizer.step()`；
  verl 后端把同一目标注册成 `tutorial_gspo` 的策略损失与优势估计。

## 与原章的差异

原章在远端训练客户端执行同一个序列级目标；本地版把它写进 `task.py` 与 `loss.py`，采样在单卡上完成。一次采齐 `groups_per_step × group_size` 个回答、不做补采，分母是过滤前的回答数，退化组目标置 0 但仍占分母——这些口径都照原章，本地没有另外归一化。

## torch 与 verl 的差异

torch 侧逐 microbatch 累积贡献，一次 `optimizer.step()`，裁剪统计由 `metrics.py` 汇总。verl 侧把同一目标注册成 `tutorial_gspo` 的优势估计与策略损失；`verl.yaml` 的 `clip_ratio_low/high` 必须与 `loss.py` 同值，否则注册阶段直接报错。

## 环境要求

- Python 3.12，一张 CUDA GPU。本地采样器按批量生成组织；CPU 上只能逐条生成。
- 依赖见 `local/requirements-torch.txt`；verl 后端另需原生 verl 与 vLLM。
- 采样器只用 `pytrio` 的请求/数据类型（已包含在 [`local/requirements-torch.txt`](../../../local/requirements-torch.txt) 里），不连接服务端。

## 入口命令

```bash
# Torch 后端
python experiments/gspo/local/train_torch.py --max-steps 30

# verl 后端（Hydra 覆盖原章必填的轮数）
bash experiments/gspo/local/train_verl.sh trainer.total_training_steps=30

# AIME25 评测
python experiments/gspo/local/eval_torch.py --model-path <adapter 目录> --output eval-results.jsonl
# 从 verl checkpoint 评测（自动 merge/导出后再走同一评测入口）
bash experiments/gspo/local/eval_verl.sh <actor checkpoint> --output eval-results.jsonl
```

`--max-steps`（Torch）与 `trainer.total_training_steps`（verl）必须显式给出。

## 公开超参来源

`groups_per_step=4`、`group_size=8`、`max_tokens=4096` 等默认值来自原章
`experiments/gspo/train.py` 的 `parse_args`；verl 侧同一组数值写在 `verl.yaml`。
裁剪宽度只在 `loss.py` 定义一次，`verl.yaml` 的 `clip_ratio_low/high` 必须写成
同一组数值，否则 `verl_extensions.py` 在注册阶段直接报错。

## 适配层文件

| 文件 | 作用 |
|---|---|
| `task.py` | 原章 data/reward 的适配：prompt、N−1 组内标准化、数据游标 |
| `loss.py` | GSPO 目标与裁剪宽度（`CLIP_LOW`/`CLIP_HIGH`）的唯一定义 |
| `metrics.py` | rollout 指标与序列裁剪统计，两处后端共用 |
| `verl_extensions.py` | verl 侧的 `tutorial_gspo` 优势估计与策略损失注册 |
| `verl.yaml` | 原生 verl 配置；`defaults` 引用共享层 `verl_base`，`hydra.searchpath` 指向 `local/` |
| `eval_torch.py` / `eval_verl.sh` | 评测入口；`eval_verl.sh` 负责把原生 checkpoint merge 并导出成 adapter |
