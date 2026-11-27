# Spec-o3：先 SFT 再 RL 的光谱工具任务

在单卡上跑 `experiments/spec-o3/train_sft.py` → `train_rl.py` 这条线：模型看光谱图、调工具读数值，最后给出 YES/NO。Torch 与 verl 两个后端都分 SFT、RL 两段，RL 从 SFT 的 adapter 续训。数据用 `experiments/spec-o3/prepare_data.py` 准备：先 `sft` 再 `bench`，bench 会排除 SFT 里出现过的光谱对象。环境见[本地运行环境](../../../local/README.md)。

```bash
cd experiments/spec-o3
uv run python prepare_data.py sft     # -> datasets/sft/
uv run python prepare_data.py bench   # -> datasets/rl/
cd ../..
```

## 入口命令

Torch 后端（单卡，无 `torchrun`）：

```bash
python experiments/spec-o3/local/train_sft_torch.py \
  --output-dir outputs/spec-o3-sft --swanlab-mode disabled

python experiments/spec-o3/local/train_rl_torch.py \
  --state-path outputs/spec-o3-sft/epoch-1 \
  --output-dir outputs/spec-o3-rl --swanlab-mode disabled

python experiments/spec-o3/local/eval_torch.py \
  --model-path outputs/spec-o3-rl/epoch-1 --output outputs/spec-o3-eval
```

verl 后端：

```bash
python experiments/spec-o3/local/prepare_verl.py     # 打印 trainer.total_training_steps

bash experiments/spec-o3/local/run_sft_verl.sh \
  --output-dir outputs/spec-o3-sft-verl --swanlab-mode disabled

SWANLAB_MODE=disabled bash experiments/spec-o3/local/train_ppo.sh \
  tutorial.initial_optimizer_state=outputs/spec-o3-sft-verl/epoch-1 \
  trainer.total_training_steps=<prepare_verl 打印的步数>

bash experiments/spec-o3/local/eval_verl.sh outputs/spec-o3-verl/global_step_<N>/actor \
  --output outputs/spec-o3-eval-verl
```

`--output-dir` 在两个阶段都要显式给，否则 SFT 与 RL 都落进默认的 `outputs/spec-o3-torch`。`eval_torch.py` 的 `--model-path` 留空会评测基座并附加格式提醒，测训练产物时不要省。

## 输出

Torch 的 SFT 目录里是 `epoch-<n>`，RL 目录里是 `step-<n>` 与 `epoch-<n>`；每个目录自带 adapter、tokenizer 与 `training_state.pt`。verl 的 SFT 同样存 `epoch-<n>`，RL 按 `save_freq: 100` 存到 `outputs/spec-o3-verl/global_step_<N>/actor`，目录里除原生 checkpoint 外有 `adapter/`。评测的 `--output` 是目录，写入 `trajectories.jsonl`、`images/` 与 `metrics.json`。

## SFT 与 RL 如何衔接

两段是两个入口。Torch 侧 RL 用 `--state-path` 指向 SFT 的 `epoch-<n>`，`load_policy` 从 adapter 配置读回基座版本；`--resume-optimizer` 可选地恢复优化器状态。verl 侧把 `tutorial.initial_optimizer_state` 指向 SFT 的 `epoch-<n>`，`StageActorWorker.load_stage_checkpoint` 把 checkpoint 内容临时设为 `["model", "optimizer"]` 再加载，然后把本次 RL 命令的学习率、betas、eps 写回参数组——动量和 adapter 来自 SFT，优化器超参来自 RL。这条路要求 FSDP2、两阶段 GPU 总数一致，且不能与 `trainer.resume_mode` 同时打开；不传这个键就从基座开始。

## 与 experiments/spec-o3/train_sft.py、train_rl.py 的差别

远端 client 换成本机 PEFT；SFT 的样本构造、RL 的工具轨迹、奖励与指标都还是 `train_sft.py` / `train_rl.py` 里的函数。`config.py` 继承两个脚本的默认值并追加本地执行选项，不覆盖原默认值；图像处理器在 worker 内用 `lru_cache` 只构造一次。

## 用 verl 自带算法做对照

`verl_native.yaml` 用同一份数据、同一个工具 AgentLoop，把算法换成 verl 自带的 `grpo` 与 `kl`/`vanilla` 对称 0.2 裁剪，学习率仍是 1e-6：

```bash
CONFIG_NAME=verl_native bash experiments/spec-o3/local/train_ppo.sh trainer.total_training_steps=<步数>
```

它不装载 SFT 的 Adam 状态，也不跳过全零组；只做对照，不是本章主线。

## 本章文件

- `config.py`：两个阶段的参数；`--model-revision` 留空即用 adapter 记录的基座版本
- `train_sft_torch.py` / `train_rl_torch.py`：torch 两阶段
- `train_sft_verl.py` / `run_sft_verl.sh`：verl SFT
- `verl_agent.py` / `verl_registry.py`：工具轨迹 AgentLoop 与 `tutorial_spec_o3` 注册
- `verl_worker.py`：章内 `StageActorWorker`，负责 SFT → RL 的 checkpoint 加载
- `prepare_verl.py`：逐 epoch 打乱并补尾批，产出 `local/data/train.jsonl`
- `train_ppo.sh` / `verl.yaml` / `verl_native.yaml`：RL 主入口、主配置与原生对照
- `eval_torch.py` / `eval_verl.sh`：评测；后者先 merge/导出再调用前者
