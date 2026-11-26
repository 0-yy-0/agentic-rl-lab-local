# 在本机 GPU 上学习 Spec-o3（光谱工具）

**运行条件**：不需要外部服务与 PyTRIO 账号。需要从 Hugging Face 下载光谱数据（原章 `prepare_data.py sft` 与 `bench`）和 Qwen3.5-4B 基座；RL 从 SFT 保存的 adapter 续训，所以必须先把 SFT 跑完。Torch 后端只需单卡，verl 后端另需 verl 与 vLLM。

用本地 PyTorch 或原生 verl 复现[原章 Spec-o3](../readme.md)：模型在光谱图上调用工具、读取数值，最后给出 YES/NO 判定。两个后端都是「先 SFT、再 RL」。

## 与原章的差异

原章两个阶段都走远端 client；本地版在单卡上完成 SFT 与 RL，数据从 Hugging Face 下到 `datasets/`。RL 从 SFT 的 adapter 续训，`--model-revision` 留空就用 adapter 记录的基座版本。光谱图像与工具调用的轨迹格式取原章实现。

## torch 与 verl 的差异

torch 侧 `train_sft_torch.py` 与 `train_rl_torch.py` 各自手写前向、反向与 Adam。verl 侧 SFT 走 `train_sft_verl.py` 的 `cross_entropy`，RL 由 `train_rl_verl.sh` 启动原生 trainer：`verl_agent.py` 负责工具轨迹，`verl_worker.py` 让续训保留 Adam 动量，图像处理器在 worker 内只构造一次。

## 环境要求

- Linux x86_64 + CUDA 显卡；Torch 与公共依赖按 [`local/README.md`](../../../local/README.md) 安装。
- SFT/RL 还需要 `transformers`、`peft`、`datasets`、`pillow`、`tqdm`、`python-dotenv` 与 `swanlab`；verl 后端额外需要 `verl`、`vllm`（版本以 `local/requirements-torch.txt` 与仓库 `pyproject.toml` 为准）。
- 数据由原章脚本准备（会访问 Hugging Face）：在 `experiments/spec-o3/` 下运行 `python prepare_data.py sft` 与 `python prepare_data.py bench`，产物在 `datasets/sft/`、`datasets/rl/`。
- RL 从 SFT 保存的 adapter 目录续训，因此必须先跑完一次 SFT。

## 入口命令

Torch 后端（单卡，无 `torchrun`）：

```bash
python experiments/spec-o3/local/train_sft_torch.py \
  --data-dir experiments/spec-o3/datasets/sft \
  --output-dir outputs/spec-o3-sft --swanlab-mode disabled

python experiments/spec-o3/local/train_rl_torch.py \
  --state-path outputs/spec-o3-sft/epoch-1 \
  --data experiments/spec-o3/datasets/rl/bench_rl_train.jsonl \
  --output-dir outputs/spec-o3-rl --swanlab-mode disabled

python experiments/spec-o3/local/eval_torch.py \
  --data experiments/spec-o3/datasets/rl/bench_dev.jsonl \
  --output outputs/spec-o3-eval
```

verl 后端：

```bash
bash experiments/spec-o3/local/train_sft_verl.sh --data-dir experiments/spec-o3/datasets/sft \
  --output-dir outputs/spec-o3-sft-verl --swanlab-mode disabled
SWANLAB_MODE=disabled bash experiments/spec-o3/local/train_rl_verl.sh
bash experiments/spec-o3/local/eval_verl.sh outputs/spec-o3-rl-verl/global_step_100/actor --output outputs/spec-o3-eval-verl
```

`eval_verl.sh` 先把 actor checkpoint（或已导出的 adapter）规整成带基座身份的 adapter：`python -m local.verl_export <weights>`，再用 `eval_torch.py` 评测。`prepare_verl.py` 只把 RL 数据按每 epoch 打乱并补尾批对齐行，输出供 verl 数据读取：

```bash
python experiments/spec-o3/local/prepare_verl.py --data experiments/spec-o3/datasets/rl/bench_rl_train.jsonl \
  --output experiments/spec-o3/local/data/train.jsonl
```

## 公开超参来源

- 除本目录追加的本地选项（`--device`、`--dtype`、`--logprob-chunk-size`、`--output-dir`、记录选项等）之外，所有实验超参都来自原章 parser：`experiments/spec-o3/train_sft.py`（epochs/batch-size/rank/learning-rate）、`experiments/spec-o3/train_rl.py`（group-size/clip-ratio/format-penalty/max-turns/max-tokens/max-seq-len）。
- `config.py` 只做两件事：把原章默认值原样继承，并在原参数之外追加本地执行选项；不覆盖原默认值。
- verl 侧的 trainer/rollout/优化器配置在 `verl_rl.yaml`，其 `hydra.searchpath` 指向公共 `local/`。

## 适配层文件（可跳过）

| 文件 | 作用 |
| --- | --- |
| `config.py` | 原章 SFT/RL 参数 + 本地执行选项；RL 的 `--model-revision` 留空即用 SFT adapter 记录的基座版本 |
| `verl_agent.py` | 把原章光谱工具轨迹接成 verl `AgentLoop`；图像预处理器在 worker 内只构造一次（`lru_cache`） |
| `verl_worker.py` | 章内宿主 `StageActorWorker`：从 SFT adapter 续训时保留 Adam 动量，超参沿用本次 RL 命令 |
| `prepare_verl.py` | 逐 epoch 打乱 + 尾批对齐行，保持 verl 数据侧的固定批形状 |

`verl_worker.py`（章内宿主）与仓库根 `local/verl_worker.py`（公共装配函数）同名但不同层：前者被 `verl_extensions.py` 以相对导入注册，后者提供 `build_worker` / `datum_batch` / `save_worker_checkpoint` / `worker_metrics`。
