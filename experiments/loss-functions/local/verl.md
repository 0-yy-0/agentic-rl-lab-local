# 用 verl 看损失与梯度

## 环境

示例只做张量前向与反向，不需要 GPU、不需要启动 Ray，但需要 verl 本体能被 import。它调用的是 verl 的两处内部实现：

- `verl.trainer.ppo.core_algos` 的 `agg_loss` / `compute_policy_loss_vanilla` / `compute_policy_loss_cispo`
- `verl.workers.config.actor` 的 `ActorConfig`

实测使用 Python 3.12、PyTorch 2.11 和 verl 提交 `cfacd76a0bdd4540346f99588d3ab35b07f4fe6f`。这与 [PyTorch 示例](torch.md)的 `torch==2.8.0` 是两套独立环境，互不影响；本示例不依赖具体 torch 小版本。

维护者机器上已装好上述环境，示例在该环境实际跑通。**从空环境安装 verl 的步骤本仓未复验**，下面给出官方流程的最小片段，按自己的网络与磁盘情况取舍。

```bash
python3.12 -m venv .venv-verl
source .venv-verl/bin/activate
pip install "torch==2.11.*"
git clone https://github.com/volcengine/verl /tmp/verl
cd /tmp/verl
git checkout cfacd76a0bdd4540346f99588d3ab35b07f4fe6f
pip install -e .
cd -
```

verl 的 `pip install -e .` 会带入 Ray、tensordict 等训练依赖，装一次比较重。装完先确认这两处接口存在，再运行示例：

```bash
python -c 'from verl.trainer.ppo.core_algos import agg_loss, compute_policy_loss_vanilla, compute_policy_loss_cispo; from verl.workers.config.actor import ActorConfig; print(agg_loss.__module__, ActorConfig.__module__)'
```

如果这条命令报 `ImportError` 或字段错误，说明装到的不是上面的提交；示例依赖的是该提交的接口形态，本仓没有为其它版本做兼容。

## 运行

在已安装 verl 的 Python 环境中，从仓库根目录运行：

```bash
python experiments/loss-functions/local/verl_demo.py \
  --clip-low 0.8 --clip-high 1.2 --reduction sum
```

预期输出（维护者在同一台机器的 CPU 环境实测，与 [PyTorch 示例](torch.md)逐位相同；读者环境未复验）：

| `reduction` | IS | PPO | CISPO |
| --- | ---: | ---: | ---: |
| `sum` | -1.0 | -0.3999999999999999 | 2.0 |
| `token_mean` | -0.2 | -0.07999999999999999 | 0.4 |

## 与 PyTorch 示例的框架差异

- PyTorch 示例直接在当前 logprob 张量上做 autograd；verl 示例把同样三个量交给 verl 的原生实现，其中 `agg_loss` 负责归约，两个 `compute_policy_loss_*` 负责损失本体。
- 裁剪参数的含义不同：原章用绝对上下界 `[clip_low, clip_high]`，verl 用 eps 形式的 `clip_ratio_low` / `clip_ratio_high`，所以代码里写的是 `clip_ratio_low = 1 - clip_low`、`clip_ratio_high = clip_high - 1`。
- verl 默认还带一条 dual-clip 分支，本示例用 `clip_ratio_c = float("inf")` 关掉它，才能对上原章的普通 PPO。
- 归约方式在 verl 里是字符串：`--reduction sum` 映射为 `token-sum`，`token_mean` 映射为 `token-mean`。

比较两个示例的 `gradient_wrt_logprob`，观察概率比裁剪和停止梯度的作用。
