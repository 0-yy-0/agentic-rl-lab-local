# 在本地 GPU 上运行 ALFWorld

用单张 GPU 和 Qwen3.5-4B 跑 ALFWorld 的完整工具轨迹：模型在文本房间里执行 `go`、`take`、`open` 等动作，按任务成败拿奖励，再用组内优势做 PPO。先[安装环境](../../../local/README.md)。

## 本章跑什么

数据来自 ALFWorld `json_2.1.1` 的 `train` split，每轮取 `--games-per-batch` 局，每局采 `--group-size` 条轨迹；工具调用由章节的 `rollout_batch` 在环境里执行，奖励是任务的 0/1 结果。每条轨迹被 [trajectory.py](trajectory.py) 拼成一条右移对齐的序列：上一轮 prompt 之后新增的 assistant 闭合符和 tool observation 记为旧 logprob 0、advantage 0，只有 assistant 位置参与训练。序列超过 `--max-trajectory-tokens` 时直接报错，不截断。

## 入口命令

以下命令从仓库根目录运行。先装 ALFWorld 数据与 `textworld`，默认数据目录是 `experiments/alfworld/datasets/alfworld`：

```bash
uv sync --extra alfworld
uv run --extra alfworld alfworld-download \
    --data-dir "$PWD/experiments/alfworld/datasets/alfworld"
```

Torch 后端，1 步、1 局、8 条轨迹的冒烟：

```bash
python experiments/alfworld/local/train_torch.py \
  --max-steps 1 --games-per-batch 1 --group-size 8 \
  --max-episode-steps 10 --save-every 0 \
  --loss-reduction sum --swanlab-mode offline \
  --output-dir outputs/alfworld-smoke
```

verl 后端用 `torchrun` 启动，Datum 与超参相同：

```bash
torchrun --standalone --nproc_per_node=1 experiments/alfworld/local/train_verl.py \
  --max-steps 1 --games-per-batch 1 --group-size 8 \
  --max-episode-steps 10 --loss-reduction sum \
  --swanlab-mode offline --output-dir outputs/alfworld-verl-smoke
```

`--loss-reduction` 两个后端都必填：`sum` 把整轮 token 损失直接相加，`token_mean` 除以有训练信号的 token 数。

## 输出

Torch 后端在 `--output-dir/final` 写 PEFT adapter 与 tokenizer，verl 后端写 `final/actor`。评测：

```bash
python experiments/alfworld/local/eval_torch.py \
  --split all --model-path outputs/alfworld-smoke/final \
  --output outputs/alfworld-eval/results.jsonl --swanlab-mode offline
```

`--split all` 先跑 `valid_seen` 再跑 `valid_unseen`。JSONL 每局一条记录，最后一行是 `"type": "summary"` 的汇总，同时打印到 stdout。

## 与章节脚本的差别

`experiments/alfworld/train.py` 把 LoRA 前向反向和采样交给 PyTRIO 远端；这里换成单卡 HF 模型加 PEFT，生成、反向和 `optimizer.step()` 都在 [train_torch.py](train_torch.py) 的循环里。verl 侧把同一批 Datum 交给原生 `TrainingWorker`，advantage 由 [task.py](task.py) 预先写入，框架不重算。加载 `experiments/alfworld/*.py` 只需要 `pytrio` 的类型定义，不登录、不发起远端请求。

## 本章文件

| 文件 | 作用 |
| --- | --- |
| [train_torch.py](train_torch.py) | Torch 入口：采集、PPO 损失、Adam 更新、保存 |
| [train_verl.py](train_verl.py) | verl 入口：同一批 Datum 交给 `TrainingWorker` |
| [eval_torch.py](eval_torch.py) | seen/unseen 评测，写 JSONL 并汇总 |
| [task.py](task.py) | 数据、rollout 与指标编排 |
| [trajectory.py](trajectory.py) | 轨迹 → Datum，含前缀扩展与长度校验 |
