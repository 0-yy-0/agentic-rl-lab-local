# 用 verl 看损失与梯度

在 CPU 上把同一组张量交给 verl 的损失实现，输出与 [PyTorch 示例](torch.md)逐位相同。

## 安装

示例需要能 import `verl==0.9.1`，不需要 GPU、Ray 或 vLLM；它只调用损失函数与配置类：

```bash
python3.12 -m venv .venv-loss-verl
source .venv-loss-verl/bin/activate
python -m pip install "torch==2.11.*" verl==0.9.1
```

先确认两处接口存在：

```bash
python -c 'from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss_vanilla, compute_policy_loss_cispo; from verl.workers.config.actor import ActorConfig; print("ok")'
```

报 `ImportError` 或字段错误，说明装到的不是 0.9.1；示例依赖该版本暴露的接口形态。

## 运行

从仓库根目录运行：

```bash
python experiments/loss-functions/local/verl_demo.py \
  --clip-low 0.8 --clip-high 1.2 --reduction sum
```

换 `--reduction token_mean` 得到另一行：

| `reduction` | IS | PPO | CISPO |
| --- | ---: | ---: | ---: |
| `sum` | -1.0 | -0.3999999999999999 | 2.0 |
| `token_mean` | -0.2 | -0.07999999999999999 | 0.4 |

## 与 PyTorch 示例的差别

- PyTorch 示例直接在 logprob 张量上做 autograd；verl 示例交给 `agg_loss` 归约，`compute_policy_loss_*` 算损失本体。
- 裁剪参数含义不同：章节用绝对上下界 `[clip_low, clip_high]`，verl 用 eps 形式的 `clip_ratio_low` / `clip_ratio_high`，代码里写 `clip_ratio_low = 1 - clip_low`、`clip_ratio_high = clip_high - 1`。
- verl 默认带 dual-clip 分支，示例用 `clip_ratio_c = float("inf")` 关掉，才能对上普通 PPO。
- 归约是字符串：`--reduction sum` 映射为 `token-sum`，`token_mean` 映射为 `token-mean`。
