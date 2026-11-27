# TEMPO：warm-up 加 TD 两阶段，语言模型自己当 critic

把 `experiments/tempo/train.py` 的一次更新拆成两段宏步：warm-up 采完整轨迹、用 Monte Carlo 目标只更新 critic 侧；TD 从 StateStore 取非终局起点、按 `branches` 展开，联合更新 actor 与 critic。两段的 critic 都是同一个语言模型，没有标量 value head。ALFWorld 在训练进程里跑，数据用 alfworld 自带下载器放到 `experiments/tempo/datasets/alfworld`。环境见[本地运行环境](../../../local/README.md)。

```bash
cd experiments/tempo
uv run --extra alfworld alfworld-download --data-dir "$PWD/datasets/alfworld"
cd ../..
```

## 入口命令

```bash
# Torch 后端；--loss-reduction 是必填项
python experiments/tempo/local/train_torch.py --loss-reduction sum --warmup-updates 4 --td-updates 40

# verl 后端必须用 torchrun 启动
torchrun --standalone --nproc_per_node=1 experiments/tempo/local/train_verl.py \
  --loss-reduction sum --warmup-updates 4 --td-updates 40

# 评测
python experiments/tempo/local/eval_torch.py --model-path outputs/tempo-torch-<时间>/final
```

## 输出

Torch 默认写到 `outputs/tempo-torch-<时间>`，verl 写到 `outputs/tempo-verl-<时间>`；加 `--output-dir` 可固定目录。最终产物是 `final`，中间产物是 `step-<n>`：只在 TD 阶段、且 `--save-every` 整除时才保存（默认 10，0 关闭）。verl 的产物是 `global_step_<n>/actor` 与 `final/actor`。评测结果默认写到 `experiments/tempo/eval_results/eval-results.jsonl`，已存在时要加 `--overwrite-output`。

## 两阶段怎么跑

`task.py` 的两个 collector 只产出 Datum 和指标，参数更新由入口显式完成。warm-up 的目标是 Monte Carlo return，TD 的目标是从起点出发的 bootstrap 差值，起点由上一轮存进 StateStore 的非终局 endpoint 提供。`experiments/tempo/train.py` 的 `RolloutConfig`、环境与奖励逻辑原样复用。

## torch 与 verl

torch 侧每轮先看有没有 Datum：有就清零梯度、逐条反传、按 `--grad-clip-norm` 裁剪、一次 `optimizer.step()`。没有 Datum 的轮次（例如 critic 组退化）不更新参数，`updates` 也不加。verl 侧把同一批 Datum 交给 `TrainingWorker`，actor 和 critic 两种提示由同一个 LM worker 训练，阶段切换仍在章节循环里。

## 与 experiments/tempo/train.py 的差别

远端训练换成本机一份权重，StateStore 也是本地对象；采集与奖励仍走原脚本。步数、分支数、环境同步等实验超参沿用原 parser，本地只补设备、dtype、LoRA、microbatch、logprob 分块与损失归约。

## 本章文件

- `task.py`：warm-up 的 MC collector、TD 的起点仓库与展开
- `train_torch.py` / `train_verl.py`：两个后端
- `eval_torch.py`：转发到 `experiments/alfworld/local/eval_torch.py`，预填 tempo 的数据根与 512 token 上限

## 容易踩的点

- `--critic-samples` 取 1 时组内只有一个估值，`build_critic_datums` 判定为退化、返回空列表，这一轮就没有任何参数更新；取 2 以上才有组内比较。
- 设了 `CUDA_VISIBLE_DEVICES=1` 后可见设备被重编号为 0，要写 `--device cuda:0`。
- TD 阶段的终点是在本轮更新完成之后才写进 StateStore 的，读 `task.py` 时注意写入位置在 `optimizer.step()` 之后，否则会以为起点来自更新前的权重。
