# Search-R1 本地执行层（experiments/search-r1/local）

**运行条件**：需要网络和一个可用的检索后端：`wikipedia` 走公开 Wikipedia API，无需密钥但速率受限；`deepseek` 需要 `DEEPSEEK_API_KEY`（写在 `experiments/search-r1/.env` 或环境变量里）。训练数据先用原章 `prepare_data.py` 生成，模型用 Qwen3.5-4B 的 Hugging Face 快照；verl 后端另需原生 verl 与 vLLM。

## 本章跑什么

Search-R1 让模型在推理中反复发出检索调用，答案与检索结果交织。本目录不重写原章
（`experiments/search-r1/*.py` 一个字节都不改），只提供两个后端入口：

- **Torch 后端**：`train_torch.py` 用本地 HF 基模 + PEFT LoRA 采样原章的多轮检索轨迹，
  按原章 `rollout_metrics` 计分后做一次 Adam 更新；`eval_torch.py` 用同一套轨迹协议评测。
- **verl 后端**：`train_verl.sh` 以原生 verl PPO 启动，`verl_extensions.py` 注册本章的
  优势估计与策略损失，`verl_agent.py` 把原章 rollout 接进 verl 的 AgentLoop，
  `eval_verl.sh` 走 `local.verl_export` 把训练权重交给本地评测。
- `prepare_verl.py` 按原章的数据顺序导出 verl 可读 JSONL。

检索调用通过原章 `search.py` 发出，后端由 `--search-backend` 选择：

- `deepseek`：需要 `DEEPSEEK_API_KEY`（`experiments/search-r1/.env` 或环境变量）。
- `wikipedia`：走公开 Wikipedia API，无需密钥，速率受限。

检索出错时原章返回 `SearchResult(ok=False)` 并计入 `search/error_rate`，不再当成
「成功的零结果」参与奖励，因此服务不可用时指标会直接变差而不是静默变好。

## 与原章的差异

原章在远端采样与更新；本地版把模型、检索与训练都放在本机。检索仍由原章 `search.py` 发出，`deepseek` 需要密钥，`wikipedia` 不需要但速率受限；检索失败记为 `ok=False` 并计入 `search/error_rate`，不当作成功的零结果。

## torch 与 verl 的差异

torch 侧在循环里跑完整 rollout，用原章 `assign_group_advantages`（只减均值）算优势，再手写 importance sampling 目标，分母是整轮轨迹数。verl 侧把同一 rollout 接进原生 AgentLoop，优势与损失由 `tutorial_search_r1` 注册；old logprob 用训练端前向，不额外乘 rollout correction。

## 环境要求

- Torch 后端：`torch`、`transformers`、`peft`、`datasets`；一张能跑 Qwen3.5-4B 的 CUDA 卡。
- verl 后端：原生 `verl` + `vllm`，按上游 wheel 安装；`SWANLAB_MODE` 可用环境变量覆盖。
- 数据：先跑原章 `experiments/search-r1/prepare_data.py`，产物落在
  `experiments/search-r1/datasets/{train,dev,test}.jsonl`（该目录不入库）。

## 入口命令

```bash
# Torch 训练
python experiments/search-r1/local/train_torch.py --max-steps 2 --group-size 8 \
    --questions-per-batch 8 --search-backend wikipedia

# Torch 评测（--model-path 指向本地 PEFT 目录，留空则评测基模）
python experiments/search-r1/local/eval_torch.py --limit 20 --search-backend wikipedia

# verl 训练 / 评测
bash experiments/search-r1/local/train_verl.sh
bash experiments/search-r1/local/eval_verl.sh <actor checkpoint 或 adapter 目录>
```

命令行默认值的完整清单见 `config.py`（训练）与 `eval_torch.py`（评测）；
公共执行参数（`--device`、`--dtype`、`--logprob-chunk-size`、`--output-dir` 等）
由 `local/tool_training.add_local_args` 统一注入。

## 公开超参来源

- 轨迹预算与采样参数：原章 `readme.md` 与 `rollout.py`（`RolloutConfig`）。
- verl 侧批量、裁剪与长度：本目录 `verl.yaml`（`clip_ratio: 0.2`、`n: 8`、
  `max_prompt_length` / `max_response_length`），与原章公开配方一致。
- 本地执行超参（LoRA rank、学习率、logprob 分块）为本地跑通所需，不是论文超参。

## 适配层文件

| 文件 | 作用 |
|---|---|
| `__init__.py` | 让 `experiments.search-r1.local` 成为可导入包（`agent.yaml` 的 `_target_` 依赖它） |
| `config.py` | 原章训练参数 + 本地执行参数，供 `train_torch.py` 使用 |
| `train_torch.py` | Torch 训练入口 |
| `eval_torch.py` | Torch 评测入口 |
| `prepare_verl.py` | 导出 verl 可读数据 |
| `verl.yaml` / `agent.yaml` | verl 主配置与 AgentLoop 注册 |
| `verl_agent.py` / `verl_extensions.py` | verl AgentLoop 与 adv/loss 注册 |
| `train_verl.sh` / `eval_verl.sh` | verl 训练与评测启动脚本 |
