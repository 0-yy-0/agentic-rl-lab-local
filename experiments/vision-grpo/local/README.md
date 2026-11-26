# 在本机 GPU 上学习 Vision-GRPO（GeoQA 图文选择）

**运行条件**：不需要外部服务与 PyTRIO 账号。需要 Qwen3.5-4B 的 Hugging Face 快照、`pytrio` 包（只用类型）和 GeoQA 数据（`download-dataset.py` 从 Hugging Face 下载）；verl 后端另需 verl 与 vLLM，并用 `torchrun` 启动。

用本地 PyTorch 或原生 verl 复现[原章 Vision-GRPO](../readme.md)：给几何题的图片与四个选项，模型输出 `<boxed{A|B|C|D}>`，按答案对错给 0/1 奖励并减去组内平均（GRPO）。视觉 token 保留在模型输入里，只更新回答部分。

## 与原章的差异

原章在远端训练；本地版在单卡上跑 HF 模型加 PEFT。视觉 token 保留在输入里、只有回答位置参与训练，组内优势只减均值，这两点与原章一致。图像处理器与 GeoQA 数据都在本地准备。

## torch 与 verl 的差异

torch 侧每个回答一次前向与反向，整轮一次 `optimizer.step()`。verl 侧把同一批 Datum 交给 `TrainingWorker`，`loss_kind="importance_sampling"`；`train_verl.py` 把 `AutoImageProcessor` 挂到 `worker.model_config.processor` 上，采样器直接用 worker 的引擎模块，训练位仍由 Datum 的 mask 决定。

## 环境要求

- Linux x86_64 + CUDA 显卡；Torch 与公共依赖按 [`local/README.md`](../../../local/README.md) 安装。
- 还需要 `transformers`（含 `AutoImageProcessor` 的 PIL 后端）、`peft`、`datasets`、`pillow`、`tqdm`、`swanlab`；verl 后端额外需要 `verl`、`vllm`。
- 安装 `pytrio`（纯客户端 SDK）：本目录的 `task.py` / `eval.py` 复用原章 `train.py` 里的 `trio.SamplingParams` 与 `trio.ModelInput` 类型，公共采样器也返回它的 `SampleSequence` / `SampleResponse`。**只用到类型，不调用 PyTRIO 云服务，也不需要账号。**
- 数据：`python experiments/vision-grpo/download-dataset.py` 下载 `hz2475/geoQA` 到 `experiments/vision-grpo/datasets/`（`train.parquet` + 固定 100 条 `test.parquet`）。

## 入口命令

Torch 后端（单卡）：

```bash
python experiments/vision-grpo/local/train_torch.py \
  --steps 10 --batch-size 4 --group-size 4 --max-tokens 64 \
  --loss-reduction sum --swanlab-mode disabled --output-dir outputs/vision-grpo-torch

python experiments/vision-grpo/local/eval.py \
  --model-path outputs/vision-grpo-torch/step-10 \
  --output outputs/vision-grpo-eval/eval-results.json
```

verl 后端（需要 `torchrun`，`build_worker` 依赖 `LOCAL_RANK`）：

```bash
PYTHONPATH=. torchrun --standalone --nproc_per_node=1 \
  experiments/vision-grpo/local/train_verl.py \
  --steps 10 --batch-size 4 --group-size 4 --max-tokens 64 \
  --loss-reduction sum --swanlab-mode disabled --output-dir outputs/vision-grpo-verl
```

`--save-every`/`--save-weights` 控制 checkpoint 间隔；`--show-samples` 打印每条回答的预测与奖励。

## 公开超参来源

- 训练与评测超参全部来自原章 parser：`experiments/vision-grpo/train.py`（`--steps 10`、`--batch-size 4`、`--group-size 4`、`--max-tokens 64`、`--temperature 1.0`、`--save-every 10`）与 `experiments/vision-grpo/eval.py`（固定 100 条测试集、`EVAL_SEED=42`、`temperature 0`）。
- 本目录只追加本地执行选项（`--device`、`--dtype`、`--adapter-path`、`--loss-reduction`、`--logprob-chunk-size`、`--output-dir`、记录选项），不覆盖原默认值。
- 题干措辞、图像 chunk 构造、答案解析与组内优势都取原章函数，本章不重写提示词或奖励。

## 适配层文件（可跳过）

| 文件 | 作用 |
| --- | --- |
| `task.py` | 复用原章 `pick_batch` / `build_prompt_chunks` / `run_rollout_group` / `build_grpo_datum`，把一次 rollout 收成本地 Datum |
| `eval.py` | 固定测试集评测外壳：调原章 `load_eval_data` / `parse_response` / `EVAL_SEED`，用公共 Torch 采样器打分 |

## 已知边界

- verl 后端出现过奖励退化（整组全对或全错 → `degenerate_fraction=1`、`train_datums=0`、本轮不更新）。这是数据与模型输出导致的组内零优势，不是本章算法改动；具体缺陷行还没定位，奖励与批构造按原章保留。
