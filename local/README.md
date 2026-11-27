# 本地运行环境

`local/` 是各章共用的运行层：环境、共享模块、重载方式和指标口径都在这里，章目录只留自己的参数与入口。文中的模型、数据、轮次和耗时来自 GRPO 章的实测配置，其它章换成自己的。

表里的 `读法` 分四档：`环境` 是构建与依赖说明；`教学主体` 建议按表的先后顺序读；`适配层` 是版本差异与框架差异的垫片，不需要改，也不需要逐行读，只在报错信息里出现相关名字时来查；`辅助` 被前面几档或章节间接引用，正常阅读路径不会直接碰到。

| 文件 | 作用 | verl | 读法 |
| --- | --- | --- | --- |
| `README.md` | 本文件：环境构建、导入自检、重载方式、已知边界 | 否 | 环境 |
| `LOGGING.md` | GRPO 章的指标口径（只对 GRPO 章成立） | 否 | 环境 |
| `requirements-torch.txt` | 本目录与各章 Torch 入口实际 import 的第三方依赖 | 否 | 环境 |
| `requirements-verl.txt` | verl 原生后端的版本组合（verl / vLLM / transformers / PEFT） | 是 | 环境 |
| `torch_runtime.py` | 运行时唯一家：参数校验、模型加载、LoRA 挂载、逐 token logprob、checkpoint 保存与重载；另含环境章与 OPD 章的公共函数 | 否 | 教学主体 |
| `verl_worker.py` | 原生 `TrainingWorker` 建立、Datum 打包、采样上下文与 checkpoint 导出 | 是 | 教学主体 |
| `verl_runtime.py` | 原生 verl 算法接入：组优势、损失上下文与 reward hook | 是 | 教学主体 |
| `verl_trainer.py` | 原生 verl 章节 trainer：`tutorial_sync` 注册与训练循环里的章节覆盖 | 是 | 教学主体 |
| `tool_verl.py` | 工具章的 agent loop、组级裁判、工具损失与 trainer 注册 | 是 | 教学主体 |
| `verl_logging.py` | 原生张量 → 章节监控量 | 是 | 教学主体 |
| `single_turn_agent.py` | GRPO / GSPO 单轮 agent loop（`tutorial_single_turn`）注册到原生 AgentLoop | 是 | 教学主体 |
| `verl_base.yaml` | 原生 verl 公共 hydra 配置（`hydra.searchpath` 指向本目录） | 是 | 教学主体 |
| `sampling.py` | 本地 Torch 采样器 `TorchSampler` / `make_torch_sampler` / `make_evaluation_sampler`，含生成物理批策略 | 否 | 适配层 |
| `tool_training.py` | 工具章的模型加载、Datum 前向、运行记录与 `ToolTextFallback` | 否 | 适配层 |
| `verl_export.py` | 给 merger 导出的 adapter 补回基座身份（`python -m local.verl_export <weights>`） | 是 | 适配层 |
| `vllm_compat.py` | 默认只提供 `require_adapter_sync`（拦 `lora.merge`）；显式训练输出层 LoRA（`lm_head`）时才用它给 vLLM 补嵌入模块注册 | 是 | 适配层 |
| `upstream.py` | 按路径加载 `experiments/<章>/*.py` 并复用它的 parser：`load_module` / `parse_original_args` / `original_imports`；不修改被加载的文件 | 否 | 辅助 |
| `types.py` | 章节共用的 `Example` / `Sample` 数据记录 | 否 | 辅助 |
| `tracking.py` | SwanLab 记录，指标同时打印到 stdout | 否 | 辅助 |
| `batched_generation.py` | 一轮内批量采样（仅 Qwen3.5 文本路径） | 否 | 辅助 |
| `distillation_ops.py` | OPD / JEV 的 teacher 加载、逐 token 目标、监督计数、Datum logprob 与参数解析 | 否 | 辅助 |
| `eval_runtime.py` | 通过 `local/upstream.load_module` 加载章的原 eval 脚本，用它自己的函数跑 AIME 评测与汇总：`run_aime(chapter, *, script="eval.py", argv=None)` | 否 | 辅助 |
| `multimodal.py` | `ModelInput` → Transformers 输入；图像 chunk 展开为 `image_pad`，纯文本路径不依赖 Pillow | 否 | 辅助 |

## torch 与 verl：同一算法为什么写法不同

verl 后端把归约交给框架：章内只注册 trainer（`local/verl_trainer.py`）、组优势公式（`local/verl_runtime.py` 的 `grouped_advantages`，GRPO / GSPO 两章在各自的 `local/task.py` 里各放一份）、损失上下文（DP 卡数、整批回答数与整批 token 数）和 reward hook，指标由 `local/verl_logging.py` 改名、对齐聚合分母后交给框架记录，它不计算新量。torch 后端没有这层，`train_torch.py` 把采样、组优势、逐微批反向、一次 `optimizer.step` 和指标字典都摊在循环里。两种写法算的是同一个目标，摊开的写法是为了让每一步落在哪一眼能看到。

## 入口命名规则

- `train_torch.py` / `run_torch.sh`：torch 后端
- `train_verl.py` / `run_verl.sh`：verl 手动 TrainingWorker，`torchrun` 启动
- `verl.yaml` / `train_ppo.sh`：verl 原生 trainer（`python -m verl.trainer.main_ppo`）
- `eval_torch.py` / `eval_verl.sh`：评测

两条 verl 路径的区别：一条用 verl 的 trainer 跑完整 PPO 循环，另一条只借 verl 的 worker 自己写训练循环。分阶段的章在中间加阶段名（如 Spec-o3 的 `train_sft_verl.py` / `run_sft_verl.sh`）。

## 环境

Linux x86_64、支持 CUDA 13.0 的 NVIDIA 驱动和 `uv`。GRPO 章的 GPU 实测使用单张 A100 80 GB、驱动 580.159.03、Python 3.12.13 和 PyTorch 2.11.0+cu130。

CPU 侧（例如[损失函数章](../experiments/loss-functions/local/torch.md)）只需要 PyTorch 本身，不需要本文件的 GPU 依赖。

本仓默认**不训练输出层**：`target_modules` 只含注意力与 MLP（`local/verl_base.yaml`），不挂 `lm_head`。是否训练 `lm_head` 与 RL 算法无关，但打开它会在 vLLM 侧要求额外的嵌入 LoRA 适配：`Qwen3.5-4B` 的 HF 架构是多模态外层 `Qwen3_5ForConditionalGeneration`，顶层类没有 `embedding_modules` 映射。所以 `local/vllm_compat.py` 默认只导出 `require_adapter_sync`（两个 verl trainer 的注册函数会调用它，拦住 `lora.merge: true`——Qwen3.5 的输入输出共享基础权重，merge 会连输入嵌入一起改），真正补嵌入模块注册的 `install_vllm_compat()` 默认没有章节调用。

要训练输出层，把 `lm_head` 加回 `target_modules`，并在对应章节的 `verl_registry.py` 里调用 `install_vllm_compat()`。

本仓的 verl 配置用 FSDP2（`actor_rollout_ref.actor.strategy=fsdp2`，见 `local/verl_base.yaml`），verl 自己的默认是 FSDP1。FSDP1 收集 LoRA 参数时若 layered summon 返回空，会回退到 `summon_full_params(offload_to_cpu=True)`，而单卡是 `NO_SHARD`，torch 直接抛 `NotImplementedError`，单卡根本跑不起来；FSDP2 走 DTensor 的 `full_tensor()`，没有这个限制。这是执行策略，损失、裁剪与梯度口径都不变。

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

## 安装（verl 原生后端）

Torch 后端只需上面的 PyTorch 环境；verl 后端在同一环境里再加一组固定版本：

```bash
uv pip install -r local/requirements-verl.txt
uv pip check
```

这个文件不重复声明 torch，沿用上一步从 cu130 索引装的版本。四项版本互相耦合（见文件头注释），不要单独升级其中一项。文件末尾钉了 `ray==2.48.0` 与 `protobuf==6.33.6`：两者是传递依赖，不写死时解析结果会随索引漂移（实测漂到 ray 2.60.1 / protobuf 7.36.2）。`verl[vllm]` 这类 extras 写法不要用，它会把 vLLM 拉成另一套版本，与这里的 `vllm==0.24.0` 冲突。

实验机的包索引是 `https://mirror.in.zhihu.com/simple`，303 跳到 `https://pypi.in.zhihu.com/simple`，pip 和 uv 都能走通。公网 `https://pypi.org/simple` 在这些机器上基本不可用：一个 0.17 MB 的 wheel 25 秒没有下完。内网镜像变慢时，`https://mirrors.aliyun.com/pypi/simple` 实测可达。这些机器的缓存里已经存着整套依赖（`~/.cache/uv` 约 4.3 GB，`~/.cache/pip` 约 4.5 GB），重装时加 `--offline` 复用缓存，不要加 `--no-cache-dir`。

## 安装（Qwen3.5 的融合算子）

Qwen3.5 的线性注意力需要 `flash-linear-attention`、`fla-core` 和 `causal-conv1d`。缺这三个包也能跑，但线性注意力会退回 PyTorch 实现，GPU 耗时不同。它们不属于本仓的依赖清单，安装方式取决于机器。

- PyPI 上 `flash-linear-attention==0.6.0` 和 `fla-core==0.6.0` 有 wheel，可以直接装。
- 这两个 wheel 声明 `transformers>=5.6.2,<6`，而本仓两个依赖清单都固定 `transformers==5.5.3`。装上之后 `uv pip check` 会报一条不兼容；实测环境的处理是三个包照装，`is_fast_path_available` 为真，训练与评测都能跑。换 transformers 版本则要同时改掉 `local/batched_generation.py` 的版本检查（它只认 5.5.3，换版本会直接报错，不会静默降级）。
- `causal-conv1d==1.7.0` 在 PyPI 上只有源码分发（`causal_conv1d-1.7.0.tar.gz`），没有 wheel。`--only-binary=:all:` 一定装不上它，`$WHEELHOUSE` 里的那个 wheel 必须自己先编译出来。

**路线 A：已经编译好 wheel。** 把 wheel 放进 `WHEELHOUSE`，然后：

```bash
uv pip install --no-index --no-deps --find-links "${WHEELHOUSE:?请设置 GPU 扩展目录}" \
  flash-linear-attention==0.6.0 fla-core==0.6.0 causal-conv1d==1.7.0
uv pip check
```

`--no-deps` 不能省：`--no-index` 关掉了索引，解析器找这三个包的传递依赖时只能看 `WHEELHOUSE`，找不到就整条命令失败。代价是 `einops`、`ninja` 等传递依赖要先按各自文档装好，或者也放进 `WHEELHOUSE`。`uv pip check` 报 missing 就是这类缺失。

**路线 B：现场编译 `causal-conv1d`。** 需要完整的 CUDA 工具链（不只是驱动）。下面命令里的版本在 A100 上实测过；换机器时按自己的 CUDA 版本调整 `TORCH_CUDA_ARCH_LIST`（A100 是 8.0，4090 是 8.9）。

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

路线 A 与下面的 GPU 记录来自同一台准备好的机器；路线 B 没有从空环境编译并跑通的记录。

## 导入自检

```bash
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(); assert torch.version.cuda == "13.0"; print(torch.cuda.get_device_name(0))'
python -c 'from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen; print(qwen.is_fast_path_available, qwen.chunk_gated_delta_rule.__module__, qwen.causal_conv1d_fn.__module__)'
```

PyTorch 全注意力使用 SDPA。第二条命令只验证依赖能被导入、`is_fast_path_available` 为真；`causal_conv1d` 的 kernel 是否真的被执行，要看训练进程里的 Triton autotune 记录。

## 运行

按 [GRPO Torch 教程](../experiments/grpo/local/torch.md)运行。检查参数更新时用快速配置，在独立的输出目录跑 1–3 轮，然后看 `train/optimizer_updates`。整轮所有题组奖励相同时采样会完成，但优化器不会更新，此时 `train/optimizer_updates` 为 0，先看 `frac_degenerate` 再决定是否加题或换配置。

这个键只在 Torch 后端有。verl 原生后端对应的是 `tutorial/skipped_zero_signal`（本章 `tutorial_sync` 是否跳过）、`train/update_skipped` 和 `train/datums`（参与这次 loss 的回答条数）：跳过时前两个为 1.0、`datums` 为 0 且没有 `timing_s/update_actor`；真正更新时相反。各项含义见 [LOGGING.md](LOGGING.md)。

verl 后端启动时还查一遍显存：`actor_rollout_ref.rollout.gpu_memory_utilization`（`local/verl_base.yaml` 写死为 `0.5`）按整卡显存的比例给 vLLM 预留 KV cache。卡上还有别的进程占着显存时，vLLM 在 `request_memory` 里直接报 `ValueError: Free memory on device cuda:0 (…) on startup is less than desired GPU memory utilization (0.5, … GiB).`，调小即可，例如：

```bash
bash experiments/grpo/local/train_ppo.sh trainer.total_training_steps=1 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.3
```

调小之前先确认占显存的是谁：本仓实测，训练正常结束之后，该次运行拉起的 `VLLM::EngineCore` 不一定会跟着退出，它被 init 收养，继续按 `gpu_memory_utilization` 的比例占着卡（单卡 A100 上每次约 24 GiB，对应 `0.30`）。连跑几次就把卡吃满。这时先查、先杀，再启动：

```bash
ps -o pid,ppid,etime,cmd -u "$USER" | grep 'VLLM::' | grep -v grep
# 确认 ppid 为 1（上次运行留下的）之后再 kill，别动别人的进程
kill <pid>
```

把 `gpu_memory_utilization` 一路调小只是迁就残留进程，它同时会缩小 KV cache，长回答的吞吐跟着降。

## 启动脚本里的环境变量

各章的 `train_ppo.sh` 只在 Shell 里导出变量，不往 `ray_kwargs.ray_init.runtime_env.env_vars` 里重复写。实测单机本地 `ray.init()`：删掉 `env_vars` 的六个追加项后，第 1 步指标逐项相同；在 worker 里打印 `sys.path[0]` 就是仓库根目录，`import experiments.<章>.local.verl_registry` 与 `local.verl_runtime` 都能直接导入。原因是本地 worker 继承 driver 的环境变量和 `sys.path`。

| 变量 | 谁在读 | 能否省略 |
|---|---|---|
| `TUTORIAL_ROOT` | driver 组装 Hydra 配置时解析 `${oc.env:TUTORIAL_ROOT}`（`hydra.searchpath`、数据路径、输出目录） | 不能省，但可以改成命令行上的四个绝对路径覆盖（少一个就仍在组装阶段失败） |
| `VERL_USE_EXTERNAL_MODULES` | 每个 import `verl` 的进程，在 `verl/__init__.py` 里读 | 六章不能省；DAPO 章没有自定义注册，不设 |
| `PYTHONPATH` | worker 的 `import local.*` | 从仓库根目录用 `python -m` 启动时可以省；保留它只是让从别处启动也能找到包 |
| `SWANLAB_MODE` / `SWANLAB_LOG_DIR` | driver 与 worker 的 SwanLab 记录 | 不省也不影响训练，只影响日志落在哪 |

`TUTORIAL_ROOT` 缺失的报错发生在 `ray.init` 之前（`ConfigCompositionException`，根因 `KeyError: 'TUTORIAL_ROOT'`），几秒内就会退出；它不是 GPU 或依赖问题。多机集群或给 `runtime_env` 指定了 `working_dir` 时，worker 不再继承这些变量，那时才需要把 `env_vars` 写回去。

## 重载

训练把 LoRA 适配器和训练状态写进输出目录的 `final/`。验证“独立进程加载同一份权重”时，在新进程里加载基座和适配器，然后真的跑一次前向与短生成——只 `from_pretrained` 成功，说明不了适配器挂上了、dtype 与设备对得上。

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

这段代码证明的是：适配器文件能被 PEFT 解析、能和相同基座组合、能在 CUDA 上完成一次文本前向并给出有限 logits。权重是否与保存时逐位一致、生成循环是否可用，要另外比对张量或跑一次 `generate`。本仓的 GPU 重载记录用的是同一条加载路径，再加一次前向与两个 token 的缓存生成。

## 实测记录与边界

单张 A100 80 GB 的一次运行：每轮 4 道题、每题 8 条回答、每条最多 512 token，共两轮，完成一次有效更新并保存权重，随后在独立进程中完成 GPU 重载。两轮分别耗时 69.4 秒和 149.9 秒，第二轮中的首次参数更新耗时 108.7 秒。这组耗时依赖显卡型号、驱动与 wheel 版本，不能跨机比较。

`batched_generation.py` 只支持 `transformers==5.5.3` 的 Qwen3.5 文本生成路径，并且要求 `model.eval()` 与 CUDA 设备。换 transformers 版本时它会直接报错，不会静默降级。
