# 在本地 GPU 上运行 ReTool

用单张 GPU 和 Qwen3.5-4B 跑 ReTool：模型在回答里写 Python，代码在本地子进程执行，结果拼回上下文继续生成，最后用 Math-Verify 判分。先[安装环境](../../../local/README.md)。

## 本章跑什么

一条轨迹最多 4 次代码调用、6 个 assistant 回合，整条轨迹上限 8192 token。代码执行走章节 `sandbox.py` 的本地 Python 子进程，不调用云服务；判分用本地 `math_verify`。奖励沿用 ±1 规则：答案数学等价记 `+1`，错误或格式非法记 `−1`。组内优势由章节的组内函数计算，只减均值，不除标准差。

## 入口命令

以下命令从仓库根目录运行。先准备训练集与 AIME25 评测集：

```bash
python experiments/retool/prepare_data.py
python experiments/opsd/00-datasets.py --only aime25
```

Torch 后端训练与评测：

```bash
python experiments/retool/local/train_torch.py --max-steps 10

python experiments/retool/local/eval_torch.py \
  --model-path outputs/retool-torch/final --val-n 4 \
  --output outputs/retool-eval/aime25.jsonl
```

verl 后端先把同一份数据转成 JSONL，再由原生 PPO 启动；评测脚本接受 native checkpoint 或已导出的 adapter：

```bash
python experiments/retool/local/prepare_verl.py --max-steps 10
bash experiments/retool/local/train_ppo.sh trainer.total_training_steps=10
bash experiments/retool/local/eval_verl.sh outputs/retool-verl/global_step_10/actor --val-n 4
```

`CONFIG_NAME=verl_native bash experiments/retool/local/train_ppo.sh trainer.total_training_steps=10` 换成 verl 自带的 grpo 与 vanilla PPO 做对照，配置在 `verl_native.yaml`。

## 输出

Torch 训练写 `--output-dir/final` 的 adapter 与 tokenizer（默认 `outputs/retool-torch`），评测逐题写 JSONL，最后一行是 summary。verl 训练写 `outputs/retool-verl/global_step_<N>/actor`，`eval_verl.sh` 会先导出 adapter 再调用 [eval_torch.py](eval_torch.py)。

## 与章节脚本的差别

`experiments/retool/train.py` 把生成与更新放在 PyTRIO 远端；这里换成 HF 采样器加 PEFT，代码执行仍是本地子进程。Torch 侧在 rollout 里直接判分，按 0.8/1.28 手写 PPO 裁剪，分母是整轮轨迹数。verl 侧把判分交给原生 reward worker 的主线程：`math_verify` 用 `signal.alarm` 限时，只能在主线程运行；[verl_agent.py](verl_agent.py) 因此不在 actor 内评分，`reward_score` 留空，由 `reward_manager: remote` 调用 `compute_score`。

## 本章文件

| 文件 | 作用 |
| --- | --- |
| [train_torch.py](train_torch.py) | Torch 入口：多轮代码轨迹、判分、PPO、保存 |
| [eval_torch.py](eval_torch.py) | AIME25 评测，复用本地沙箱 |
| [config.py](config.py) | 章节参数加本地执行参数 |
| [prepare_verl.py](prepare_verl.py) | 章节数据 → verl JSONL |
| [verl_agent.py](verl_agent.py) | 多轮代码交织接进原生 AgentLoop，含 reward hook |
| [verl_registry.py](verl_registry.py) | 注册组内优势与策略损失（`tutorial_retool`） |
| [train_ppo.sh](train_ppo.sh) / [eval_verl.sh](eval_verl.sh) | verl 训练与评测启动脚本 |
