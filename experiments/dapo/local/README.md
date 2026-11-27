# DAPO / GRPO 对照（本地执行）

在单卡上用 Qwen3.5-4B 跑 `experiments/dapo/train.py` 的采样、补采、奖励和 PPO/GRPO 目标，Torch 与 verl 各一份入口。环境见[本地运行环境](../../../local/README.md)；训练数据先用 `experiments/dapo/prepare_data.py` 生成到 `experiments/dapo/datasets/train.jsonl`（该目录不入库）。

## 入口命令

```bash
# Torch 后端
python experiments/dapo/local/train_torch.py --algorithm dapo --max-steps 20

# verl 后端（NPROC_PER_NODE 控制卡数）
NPROC_PER_NODE=1 bash experiments/dapo/local/run_verl.sh --algorithm dapo --max-steps 20

# AIME25 评测
python experiments/dapo/local/eval_torch.py --model-path outputs/dapo-torch/final --output eval-results.jsonl
```

`--algorithm grpo|dapo` 与 `--max-steps` 是必填项。`--algorithm` 一档同时决定回答等权还是 token 等权、补采和 Soft Overlong 是否打开，没有别的算法开关。

## 输出

Torch 后端写到 `outputs/dapo-torch/final`（中途是 `step-N`），目录里是 adapter、tokenizer 和 `training_state.pt`。verl 后端写到 `outputs/dapo-verl/final/actor`，除原生 checkpoint 外多一个可直接交给 PEFT 的 `adapter/`。SwanLab 里看奖励、组内退化统计和每步用时。

## 与 experiments/dapo/train.py 的差别

采样、补采、奖励和损失都还是 `train.py` 的函数，`common.py` 只负责把它们接起来；远端 client 换成本机 HF 模型加 PEFT，采样器按 GPU 批量生成组织。Torch 侧直接调 `make_ppo_loss_fn`，按预设的 reduction 给每批加权后累积，整轮一次 `optimizer.step()`，microbatch 只影响显存。

verl 侧把 `dapo_loss` 注册成策略损失，整轮分母经 `loss_normalizer` 传进框架；补采和判分仍在章节循环里，verl 只执行这一次更新。

## 用 verl 自带的 DAPO 配置跑

`verl_native.yaml` 不注册任何自定义模块，DAPO 的四个要素都落在 verl 原生键上：

- clip-higher：`actor.clip_ratio_low` / `actor.clip_ratio_high`
- Dynamic Sampling：`algorithm.filter_groups.enable`
- token 等权损失：`actor.loss_agg_mode: token-mean`
- Soft Overlong：`reward.reward_manager.name: dapo`

```bash
# 先把 datasets/train.jsonl 转成 verl 可读的 local/data/train.jsonl
python -m experiments.dapo.local.prepare_verl
bash experiments/dapo/local/train_ppo.sh trainer.total_training_steps=20
```

它与 `run_verl.sh` 的区别：判分换成 verl 自带的 `math_dapo` 规则，补采交给 `filter_groups`、不跳过全零组，也没有本章注册的损失。

## 本章文件

- `common.py`：参数装配、补采流程、reward/advantage 转换、指标与 `run_config`
- `train_torch.py` / `train_verl.py`：Torch 反传与 verl 原生 worker
- `run_verl.sh` / `train_ppo.sh`：torchrun 与 Hydra 两个启动脚本
- `prepare_verl.py` / `verl_native.yaml`：原生对照用的数据与配置
- `eval_torch.py`：评测入口，转发到共享 `local.eval_runtime.run_aime`
