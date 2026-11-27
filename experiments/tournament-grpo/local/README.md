# 在本地 GPU 上运行 Tournament-GRPO

用单张 GPU 和 Qwen3.5-4B 跑 Tournament-GRPO：同一道研究题的多条轨迹先互相比赛，由 RACE 裁判打分，再用组内相对分数做 PPO。裁判与检索是外部服务，本仓不附带实现。先[安装环境](../../../local/README.md)。

## 本章跑什么

每轮取 `--questions-per-batch` 题，每题 `--group-size` 条轨迹；轨迹里的搜索工具和 RACE 裁判都从 `experiments/tournament-grpo/.env` 读配置。同一组轨迹两两比较得到名次，名次折成组内优势后更新策略。两两比较的提示词在 `experiments/tournament-grpo/race_prompts/`，`race.py` 直接读取，跑训练时保持目录原样即可。PPO 的 old 概率取训练端当前前向的 detach 值，不额外乘 rollout correction。

## 入口命令

以下命令从仓库根目录运行。先生成数据，再填写 API Key：

```bash
python experiments/tournament-grpo/prepare_data.py
cp -n experiments/tournament-grpo/.env.example experiments/tournament-grpo/.env
```

数据落在 `experiments/tournament-grpo/datasets/`，包括 `train.jsonl`、`val.jsonl` 和 `deep_research_bench/`。`.env` 里要填检索的 `DEEPSEEK_API_KEY`、`JINA_API_KEY`，以及裁判的 `TOURNAMENT_JUDGE_BACKEND`、`TOURNAMENT_JUDGE_API_URL`、`TOURNAMENT_JUDGE_MODEL_NAME`、`TOURNAMENT_JUDGE_API_KEY`；RACE 评测另用 `RACE_JUDGE_*`。Jina 的 key 可以留空，此时按 20 RPM 限速。

Torch 训练，1 步、1 题、8 条轨迹的冒烟：

```bash
python experiments/tournament-grpo/local/train_torch.py \
  --max-steps 1 --questions-per-batch 1 --group-size 8 \
  --swanlab-mode offline --output-dir outputs/tournament-grpo-smoke
```

续训传 `--resume outputs/tournament-grpo-smoke/checkpoint-step-1.json`，权重、优化器动量和数据位置一起恢复。评测分两段，两段传同一个 checkpoint，产物才会落在同一目录：

```bash
python experiments/tournament-grpo/local/eval_torch.py generate \
  --checkpoint outputs/tournament-grpo-smoke/checkpoint-step-1.json --limit 5
python experiments/tournament-grpo/local/eval_torch.py score \
  --checkpoint outputs/tournament-grpo-smoke/checkpoint-step-1.json
```

`generate` 写 `articles.jsonl`，`score` 读 RACE 裁判配置后写 `race/<裁判模型>/race-results.jsonl` 与 `race-summary.json`；不传 `--checkpoint` 时评测基座模型。

verl 后端：

```bash
bash experiments/tournament-grpo/local/train_ppo.sh
bash experiments/tournament-grpo/local/eval_verl.sh <actor checkpoint 或 adapter 目录>
```

`CONFIG_NAME=verl_native bash experiments/tournament-grpo/local/train_ppo.sh trainer.total_training_steps=<轮数>` 换成 verl 自带的 grpo 与 vanilla PPO 做对照。

## 输出

每步追加 `train.jsonl` 和 `judge.jsonl`；保存步写 `checkpoint-step-<N>.json` 与 `rollout-step-<N>.jsonl`。checkpoint 里的 `sampler_path` 是评测和续训共用的权重目录，优化器状态 `training_state.pt` 就在同一目录里，JSON 的 `state_path` 指向这个文件。verl 训练写 `outputs/tournament-grpo-verl/global_step_<N>/actor`。

## 与章节脚本的差别

`experiments/tournament-grpo/train.py` 在 PyTRIO 远端采样和更新；这里用本地 HF 模型，裁判与检索仍是外部服务。Torch 侧直接调用章节的 `ppo_objective`（token 平均、clip 0.2、dual clip 3），每批更新一次。verl 侧把优势与损失注册成 `tutorial_tournament_grpo`，[verl_worker.py](verl_worker.py) 覆盖 `load_checkpoint`，续训保留 Adam 动量；损失入口显式拒绝 `rollout_is_weights`，与 Torch 侧保持同一口径。

## 本章文件

| 文件 | 作用 |
| --- | --- |
| [train_torch.py](train_torch.py) | Torch 入口：搜索、裁判、PPO、续训 |
| [eval_torch.py](eval_torch.py) | 两段评测：`generate` 与 `score` |
| [config.py](config.py) | 章节参数加本地执行参数 |
| [prepare_verl.py](prepare_verl.py) | 按问题批次顺序导出 verl JSONL |
| [verl_agent.py](verl_agent.py) / [verl_registry.py](verl_registry.py) | AgentLoop 与 adv/loss 注册 |
| [verl_worker.py](verl_worker.py) | 续训保留 Adam 动量的 ActorWorker 覆盖 |
| [verl.yaml](verl.yaml) / [agent.yaml](agent.yaml) | verl 主配置与 AgentLoop 注册 |
| [train_ppo.sh](train_ppo.sh) / [eval_verl.sh](eval_verl.sh) | verl 训练与评测启动脚本 |
