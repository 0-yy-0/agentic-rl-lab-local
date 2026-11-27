# 用 PyTorch 看损失与梯度

在 CPU 上跑 `torch_demo.py`，打印 IS、PPO、CISPO 的损失与五个 token 的 logprob 梯度。

## 安装

需要一个独立的 Python 3.12 环境。示例只 import `torch` 和标准库，不需要仓库其他依赖。macOS 可用 `brew install python@3.12`，其他系统换成对应的解释器：

```bash
python3.12 -m venv .venv-loss-torch
source .venv-loss-torch/bin/activate
python -m pip install "torch==2.11.*"
```

## 运行

从仓库根目录跑两种归约，两次使用相同的裁剪参数：

```bash
python experiments/loss-functions/local/torch_demo.py \
  --clip-low 0.8 --clip-high 1.2 --reduction sum
python experiments/loss-functions/local/torch_demo.py \
  --clip-low 0.8 --clip-high 1.2 --reduction token_mean
```

每次输出 JSON，包含三个损失值和各自对五个 token 的 logprob 梯度：

| `reduction` | IS | PPO | CISPO |
| --- | ---: | ---: | ---: |
| `sum` | -1.0 | -0.3999999999999999 | 2.0 |
| `token_mean` | -0.2 | -0.07999999999999999 | 0.4 |

表内是 `json.dumps` 的原样输出；PPO 的末位误差来自 float64 的求和顺序。`token_mean` 的损失和梯度都是 `sum` 的五分之一，两种归约只差一个常数因子，比较时要在同一归约下看。

`losses.py` 逐行对应[章节公式](../readme.md)：

- IS 用 `exp(current - old)` 修正策略概率。
- PPO 在原目标与裁剪后的目标中取较小值。
- CISPO 对裁剪后的概率比调用 `detach()`，再乘当前 logprob。

CISPO 的数值依赖 logprob 的绝对水平（本例约 -1.6 到 -2.7），不能和 IS、PPO 的损失横向比较；三者可比的是 `gradient_wrt_logprob`，CISPO 的梯度只经过 `current`，系数被 `detach()` 挡住。

五个 token 是按设计挑的：比例 0.5 / 1.0 / 1.5 / 1.5 / 0.5 覆盖正向裁剪、打平和负向裁剪；优势 +1 / +1 / +1 / −1 / −1 覆盖负优势分支。
