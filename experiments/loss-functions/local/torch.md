# 用 PyTorch 看损失与梯度

## 安装 PyTorch（CPU）

以下步骤已在 macOS arm64、Python 3.12 和 PyPI 的 `torch==2.8.0` 上验证，并在 `torch==2.12.1` 上复核过相同输出。Linux 未验证。示例只使用 CPU，不需要 GPU。

准备原生 arm64 的 Python 3.12，确认终端能运行 `python3.12`（macOS 可用 `brew install python@3.12`；用 conda 或 pyenv 时换成对应解释器路径）。在仓库根目录打开终端，创建独立的虚拟环境。安装需要访问 PyPI，不需要安装仓库的其他依赖。

```bash
python3.12 --version
TORCH_CPU_VENV="$(mktemp -d "${TMPDIR:-/tmp}/loss-torch-cpu.XXXXXX")"
python3.12 -m venv "$TORCH_CPU_VENV"
"$TORCH_CPU_VENV/bin/python" -m pip install --index-url https://pypi.org/simple torch==2.8.0
"$TORCH_CPU_VENV/bin/python" -c 'import platform, torch; print("torch", torch.__version__, "arch", platform.machine(), "device", torch.empty(0).device)'
```

最后一条命令应输出 `torch 2.8.0 arch arm64 device cpu`。示例只用 `torch` 和标准库，不需要 NumPy。

## 运行两种 reduction

在同一终端中运行以下命令（重开终端后需重新设置 `TORCH_CPU_VENV`）。两次运行使用相同的裁剪参数。

```bash
"$TORCH_CPU_VENV/bin/python" experiments/loss-functions/local/torch_demo.py \
  --clip-low 0.8 --clip-high 1.2 --reduction sum
"$TORCH_CPU_VENV/bin/python" experiments/loss-functions/local/torch_demo.py \
  --clip-low 0.8 --clip-high 1.2 --reduction token_mean
```

每次运行都输出 JSON，其中包含三个损失值和各自对五个 token 的 logprob 梯度。

| `reduction` | IS | PPO | CISPO |
| --- | ---: | ---: | ---: |
| `sum` | -1.0 | -0.3999999999999999 | 2.0 |
| `token_mean` | -0.2 | -0.07999999999999999 | 0.4 |

表内是 `json.dumps` 的原样输出。PPO 的末位误差来自 float64 的求和顺序，不是实现差异。

对这五个 token，`token_mean` 的损失值和梯度都是 `sum` 的五分之一。两种 reduction 之间只差一个常数因子，比较时必须在同一 reduction 下进行。

`losses.py` 逐行对应原章公式：

- IS 用 `exp(current - old)` 修正策略概率。
- PPO 在原目标与裁剪后的目标中取较小值。
- CISPO 对裁剪后的概率比调用 `detach()`，再乘当前 logprob。

CISPO 的数值直接乘当前 logprob（本例约 -1.6 到 -2.7），因此它的损失量纲依赖 logprob 的绝对水平，与 IS、PPO 的数值**不可横向比较**。三者真正可比的是 `gradient_wrt_logprob`：CISPO 的梯度只经过 `current`，系数已被 `detach()` 挡住，这正是它名字里 stop-gradient 的含义。

这里的五个 token 是按设计挑的：比例取 0.5 / 1.0 / 1.5 / 1.5 / 0.5，让第 1 个 token 正向裁剪、第 2 个正好打平、第 4 个负向裁剪；优势取 +1 / +1 / +1 / -1 / -1，让负优势分支也被覆盖。进入后续训练章节后，old logprob 来自采样，advantage 来自每章的奖励或教师打分。
