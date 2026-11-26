# 本地运行环境

本目录是各章本地实现的公共环境说明与公共代码。它不绑定某一章的模型、数据或训练轮次；文中出现的模型、数据、轮次与耗时都来自 **GRPO 章的实测配置**，其它章引用本文件时替换成自己的配置。

| 文件 | 作用 | 是否只在 verl 后端使用 |
| --- | --- | --- |
| `README.md` | 本文件：环境构建、导入自检、重载方式、已知边界 | 否 |
| `LOGGING.md` | GRPO 章的指标口径（**只对 GRPO 章成立**） | 否 |
| `requirements-torch.txt` | 本目录与各章 Torch 入口实际 import 的第三方依赖 | 否 |
| `types.py` | 章节共用的 `Example` / `Sample` 数据记录 | 否 |
| `tracking.py` | SwanLab 记录，指标同时打印到 stdout | 否 |
| `torch_runtime.py` | 参数校验、模型加载、LoRA、logprob、checkpoint；另含环境章的 `parse_chapter_args` / `prepare_output` 与 OPD 章的 `seed_everything` / `load_student` / adapter 快照 / `run_metadata` / `save_local` | 否 |
| `batched_generation.py` | 一轮内批量采样（仅 Qwen3.5 文本路径） | 否 |
| `upstream.py` | 按路径加载原章脚本并复用它的 parser：`load_module` / `parse_original_args` / `original_imports`；不修改原章文件 | 否 |
| `sampling.py` | 本地 Torch 采样器 `TorchSampler` / `make_torch_sampler` / `make_evaluation_sampler`，含生成物理批策略与 rollout trace | 否 |
| `batch_contract.py` | `sampling.py` 里生成物理批策略的旧导入路径（纯转发，无实现） | 否 |
| `multimodal.py` | 原章 `ModelInput` → Transformers 输入；图像 chunk 展开为 `image_pad`，纯文本路径不依赖 Pillow | 否 |
| `distillation_ops.py` | OPD / JEV 的 teacher 加载、逐 token 目标、监督计数、Datum logprob 与参数解析 | 否 |
| `tool_training.py` | 工具章的模型加载、Datum 前向、运行记录与 `ToolTextFallback` | 否 |
| `fsdp_compat.py` | 固定 verl / Torch / Python 组合下的 FSDP2 LoRA 类布局兼容 | 是 |
| `verl_base.yaml` | 原生 verl 公共 hydra 配置（`hydra.searchpath` 指向本目录） | 是 |
| `verl_worker.py` | 原生 `TrainingWorker` 建立、Datum 打包、采样上下文与 checkpoint 导出 | 是 |
| `verl_runtime.py` | 原生 verl 算法接入：组优势、损失上下文、`tutorial_sync` trainer 注册与 reward hook | 是 |
| `verl_logging.py` | 原生张量 → 章节监控量 | 是 |
| `verl_export.py` | 给 merger 导出的 adapter 补回基座身份（`python -m local.verl_export <weights>`） | 是 |
| `vllm_compat.py` | vLLM 缺少 Qwen3.5 输入、输出嵌入 LoRA 映射时补齐（0.29.0 起文本类已自带） | 是 |
| `tool_verl.py` | 工具章的 agent loop、组级裁判、工具损失与 trainer 注册 | 是 |
| `single_turn_agent.py` | GRPO / GSPO 单轮 agent loop（`tutorial_single_turn`）注册到原生 AgentLoop | 是 |

run_config 里出现两个 commit 字段是有意的，两者含义不同，不要合并：

- `upstream_commit`（`local/upstream.py:UPSTREAM_COMMIT`，`238bc688…`）记录**原教程脚本**的提交：本目录 `load_module` 加载的 `experiments/<章>/*.py` 就来自那个版本。
- `local_repo_base_commit`（`local/torch_runtime.py:LOCAL_REPO_BASE_COMMIT`，`22ebde3d…`）记录**本仓公开分支**的基线提交：它代表 `local/` 这层本地实现所处的仓库状态。

因此同一份 `run_config.json` 会同时写着「原章脚本是哪个版本」和「本地实现是哪个版本」；只比对一个字段无法判断复现失败出在哪一侧。

## torch 与 verl：同一算法为什么写法不同

verl 后端把归约交给框架：章内只注册 trainer、给出组优势公式（`local/verl_runtime.py` 的 `grouped_advantages`）、损失上下文（DP 卡数、整批回答数与整批 token 数）和 reward hook，指标经 `local/verl_logging.py` 换回框架张量。torch 后端没有这层，`train_torch.py` 把采样、组优势、逐微批反向、一次 `optimizer.step` 和指标字典都摊在循环里。差异是为了让读者看清每一步落在哪，不是两个实现算得不一样。

## 环境

Linux x86_64、支持 CUDA 13.0 的 NVIDIA 驱动和 `uv`。GRPO 章的 GPU 实测使用单张 A100 80 GB、驱动 580.159.03、Python 3.12.13 和 PyTorch 2.11.0+cu130。

CPU 侧（例如[损失函数章](../experiments/loss-functions/local/torch.md)）只需要 PyTorch 本身，不需要本文件的 GPU 依赖。

vLLM 的最低要求是 0.24.0（输出层 LoRA 的 logits 实现从该版本开始），推荐 0.29.0 及以上。上游 PR [#48850](https://github.com/vllm-project/vllm/pull/48850) 于 2026-08-19 合入，0.29.0 是第一个自带 `Qwen3_5ForCausalLMBase.embedding_modules`（`embed_tokens → input_embeddings`、`lm_head → output_embeddings`）的发布版（0.28.0 的 tag 里还没有，说明发布分支早于该合并）。但 Qwen3.5-4B 的 HF 架构是 `Qwen3_5ForConditionalGeneration`，它不继承这个文本类，而 worker 从顶层模型读取 `embedding_modules`；这个多模态外层在 0.34.0 与 main 上仍缺映射。因此 `local/vllm_compat.py` 不再锁定版本，只给缺少映射的类补上、已有的类保持上游行为。

## 安装（GPU：PyTorch 与依赖）

从仓库根目录执行。把 `MODEL_DIR` 导出为 Qwen3.5-4B 快照目录，快照固定为 revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`；数据用 GSM8K，或复用已有的 Hugging Face 缓存。

```bash
nvidia-smi
test -f "${MODEL_DIR:?请设置模型目录}/config.json"
uv venv --python 3.12.13 .venv-grpo-torch
source .venv-grpo-torch/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu130 \
  torch==2.11.0 torchvision==0.26.0
uv pip install -r local/requirements-torch.txt
uv pip check
```

## 安装（Qwen3.5 的融合算子）

Qwen3.5 的线性注意力需要 `flash-linear-attention`、`fla-core` 和 `causal-conv1d`。缺这三个包时仍然能跑，但线性注意力会退回 PyTorch 实现，GPU 耗时不同。它们不属于本仓的依赖清单，安装方式取决于读者机器。

这一步是整个环境里唯一没有公开预编译产物的部分，请先读清楚再动手：

- PyPI 上 `flash-linear-attention==0.6.0` 和 `fla-core==0.6.0` 有 wheel，可以直接装。
- `causal-conv1d==1.7.0` 在 PyPI 上**只有源码分发**（`causal_conv1d-1.7.0.tar.gz`），没有 wheel。因此 `--only-binary=:all:` 一定装不上它，`$WHEELHOUSE` 里的那个 wheel 必须由读者自己先编译出来。

**路线 A：已经编译好 wheel。** 把 wheel 放进 `WHEELHOUSE`，然后：

```bash
uv pip install --no-index --no-deps --find-links "${WHEELHOUSE:?请设置 GPU 扩展目录}" \
  flash-linear-attention==0.6.0 fla-core==0.6.0 causal-conv1d==1.7.0
uv pip check
```

这里必须带 `--no-deps`：`--no-index` 关掉了索引，如果还让解析器去解这三个包的传递依赖，它只能从 `WHEELHOUSE` 里找；找不到就整条命令失败。代价是这三个包的传递依赖（`einops`、`ninja` 等）需要先按各自文档装好，或者也放进 `WHEELHOUSE`。装完的 `uv pip check` 就是用来暴露这类缺失的；它报 missing 时不要当成环境坏了，先补对应依赖。

**路线 B：现场编译 `causal-conv1d`。** 需要完整的 CUDA 工具链（不只是驱动）。下表是 A100 上实测使用过的工具链版本；换机器时按自己的 CUDA 版本调整 `TORCH_CUDA_ARCH_LIST`（A100 是 8.0，4090 是 8.9）。

```bash
uv pip install "nvidia-cuda-nvcc==13.0.88" "nvidia-nvvm==13.0.88" \
  "nvidia-cuda-crt==13.0.88" "nvidia-cuda-runtime==13.0.96" "nvidia-cuda-cccl==13.0.*" \
  ninja packaging wheel setuptools
export CUDA_HOME="$(python -c 'import pathlib, nvidia; print(pathlib.Path(nvidia.__path__[0], "cu13"))')"
export PATH="$CUDA_HOME/bin:$PATH"
export CPATH="$CUDA_HOME/include/cccl:$CUDA_HOME/include${CPATH:+:$CPATH}"
export TORCH_CUDA_ARCH_LIST="8.0"
export CAUSAL_CONV1D_FORCE_BUILD=TRUE
uv pip install --no-build-isolation "causal-conv1d==1.7.0"
uv pip install "fla-core==0.6.0" "flash-linear-attention==0.6.0"
nvcc --version   # 应输出 V13.0.88
```

这两条路线的验证程度不同：路线 A 与下面的 GPU 记录来自同一台已经准备好的机器；路线 B 的编译步骤只有在读了 `causal-conv1d` 的 `setup.py` 之后才确认可行，**本仓没有在空环境从零编译并跑通的记录**。

## 导入自检

```bash
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); assert torch.version.cuda == "13.0"; print(torch.cuda.get_device_name(0))'
python -c 'from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen; print(qwen.is_fast_path_available, qwen.chunk_gated_delta_rule.__module__, qwen.causal_conv1d_fn.__module__)'
```

PyTorch 全注意力使用 SDPA。第二条命令只验证依赖能被导入、`is_fast_path_available` 为真；它**不证明** `causal_conv1d` 的 kernel 在读者的卡上编译正确、数值正确。算子真的被执行，要用训练日志里的 Triton autotune 记录或阶段耗时确认。

## 运行

按 [GRPO Torch 教程](../experiments/grpo/local/torch.md)运行。检查参数更新时用快速配置，在独立的输出目录跑 1–3 轮，然后看 `train/optimizer_updates`。整轮所有题组奖励相同时采样会完成，但优化器不会更新，此时 `train/optimizer_updates` 为 0，先看 `frac_degenerate` 再决定是否加题或换配置。

## 重载

训练把 LoRA 适配器和训练状态写进输出目录的 `final/`。要验证“独立进程加载同一份权重”，在新进程里加载基座和适配器，然后**真的跑一次前向与短生成**——只 `from_pretrained` 成功并不能说明适配器挂上了、dtype 与设备对得上。

在运行训练命令的同一个 Shell 里启动 Python，让新进程继承 `GRPO_OUTPUT_DIR`：

```python
import os
from pathlib import Path

import torch
from peft import PeftModel

from local.torch_runtime import load_base_model

base, tokenizer = load_base_model(
    os.environ["MODEL_DIR"], "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", "cuda:0", "bfloat16"
)
model = PeftModel.from_pretrained(base, Path(os.environ["GRPO_OUTPUT_DIR"]) / "final").eval()

ids = tokenizer("How many r's are in strawberry?", return_tensors="pt").input_ids.to(model.device)
with torch.no_grad():
    logits = model(input_ids=ids).logits
next_token = int(logits[0, -1].argmax())
print(logits.shape, next_token, repr(tokenizer.decode([next_token])))
```

这段代码证明的是：适配器文件能被 PEFT 解析、能和相同基座组合、能在 CUDA 上完成一次文本前向并给出有限 logits。它**不证明**重载后的权重与保存时逐位一致，也不证明生成循环可用；那两项需要比对张量或跑一次 `generate`。本仓的 GPU 重载记录用的是同一条加载路径加一次前向与两个 token 的缓存生成，当时的脚本没有随本 PR 提供。

## 实测记录与边界

单张 A100 80 GB 的一次运行：每轮 4 道题、每题 8 条回答、每条最多 512 token，共两轮，完成一次有效更新并保存权重，随后在独立进程中完成 GPU 重载。两轮分别耗时 69.4 秒和 149.9 秒，第二轮中的首次参数更新耗时 108.7 秒。

这是**维护者机器上**的记录，环境复用了当时已有的 wheel。读者从空环境按本文从零安装、并复现出同样耗时的完整链路**尚未验证**；耗时也依赖显卡型号、驱动与 wheel 版本，不可跨机比较。

`batched_generation.py` 只支持 `transformers==5.5.3` 的 Qwen3.5 文本生成路径，并且要求 `model.eval()` 与 CUDA 设备。换 transformers 版本时它会直接报错而不是静默降级。

## 共享模块分类（23 个，按阅读优先级）

读本目录不需要通读全部模块。按下面三档取用即可。

### 一、教学主体（6 个，建议按序读）

| 模块 | 讲什么 |
|---|---|
| `torch_runtime.py` | 运行时唯一家：模型加载、LoRA 挂载、逐 token logprob、保存与重载 |
| `verl_worker.py` | verl 侧的 FSDP2 训练 worker 装配与 checkpoint 合同 |
| `verl_runtime.py` | span/reward 归约与 `register_sync_trainer` |
| `verl_logging.py` | 策略侧指标（entropy、clip fraction 等） |
| `single_turn_agent.py` | 单轮 agent 的采样与奖励出口 |
| `verl_base.yaml` | verl 基础配置，章节用 `hydra.searchpath` 引用 |

### 二、适配层（6 个，读者可跳过）

版本差异与框架差异的垫片。**不需要改，也不需要读**；只在报错信息里出现相关名字时来查。

| 模块 | 适配什么 |
|---|---|
| `sampling.py` | PyTorch 采样器与 verl 采样器的统一入口（含批量与种子语义） |
| `tool_verl.py` | 工具调用在 verl rollout 中的接入（含奖励钩子） |
| `tool_training.py` | 工具调用在纯 PyTorch 训练中的接入 |
| `verl_export.py` | 训练产物导出为可评测形态 |
| `vllm_compat.py` | Qwen3.5 嵌入 LoRA 注册缺失（文本类 0.29.0 起已自带，多模态外层仍缺） |
| `fsdp_compat.py` | FSDP2 版本差异 |

### 三、辅助（12 个）

被上面两档或章节间接引用，正常阅读路径不会直接碰到。

`upstream.py`、`types.py`、`tracking.py`、`batched_generation.py`、
`batch_contract.py`、`distillation_ops.py`、`environment_runtime.py`（再导出壳）、
`eval_runtime.py`、`multimodal.py`、`qwen_kernel_contract.py`、
`qwen_kernel_observation.py`

> 注：`environment_runtime.py` 现在只做再导出，实现已在 `torch_runtime.py`；保留它是为了不打断既有的 `from local.environment_runtime import ...` 路径。
