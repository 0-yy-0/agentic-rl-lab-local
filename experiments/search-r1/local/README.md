# 在本地 GPU 上运行 Search-R1

用单张 GPU 和 Qwen3.5-4B 跑 Search-R1：模型在推理中反复发出检索调用，答案与检索结果交替出现，按答案是否正确做 GRPO。先[安装环境](../../../local/README.md)。

## 本章跑什么

检索由章节 `search.py` 发出，`--search-backend` 选后端：`deepseek` 读 `experiments/search-r1/.env` 里的 `DEEPSEEK_API_KEY`，`wikipedia` 走公开 API、不要密钥，按公开限额并发。每轮取 `--questions-per-batch` 题、每题 `--group-size` 条轨迹，单条轨迹最多 `--max-search-calls` 次检索、8192 token。组内优势只减均值；检索失败返回 `SearchResult(ok=False)` 并计入 `search/error_rate`，不会当成成功的零结果。

## 入口命令

以下命令从仓库根目录运行。先生成训练与评测数据，产物在 `experiments/search-r1/datasets/{train,dev,test}.jsonl`：

```bash
python experiments/search-r1/prepare_data.py
```

Torch 训练与评测：

```bash
python experiments/search-r1/local/train_torch.py \
  --max-steps 2 --search-backend wikipedia --swanlab-mode offline \
  --output-dir outputs/search-r1-torch

python experiments/search-r1/local/eval_torch.py \
  --limit 20 --search-backend wikipedia \
  --output outputs/search-r1-eval/dev.jsonl
```

`--model-path` 留空评测基模，指向本地 PEFT 目录则评测训练结果。verl 后端：

```bash
bash experiments/search-r1/local/train_ppo.sh
bash experiments/search-r1/local/eval_verl.sh <actor checkpoint 或 adapter 目录>
```

`CONFIG_NAME=verl_native bash experiments/search-r1/local/train_ppo.sh trainer.total_training_steps=2` 换成 verl 自带的 grpo 与 vanilla PPO 做对照，配置在 `verl_native.yaml`。

## 输出

Torch 训练写 `--output-dir/final` 的 adapter；评测逐条写轨迹 JSONL，最后一行是 summary，指标同时打印。verl 训练写 `outputs/search-r1-verl/global_step_<N>/actor`，评测脚本先导出 adapter 再调用 [eval_torch.py](eval_torch.py)。

## 与章节脚本的差别

`experiments/search-r1/train.py` 在 PyTRIO 远端采样和更新；这里把模型、检索和训练都放在本机。Torch 侧在循环里跑完整 rollout，用章节的组内优势函数算优势，再手写 `exp(current - old)` 的 importance sampling 损失，分母是整轮轨迹数，全零优势的轮次跳过更新。verl 侧把同一 rollout 接进原生 AgentLoop，优势与损失由 `tutorial_search_r1` 注册；old logprob 取训练端前向，不额外乘 rollout correction。

## 本章文件

| 文件 | 作用 |
| --- | --- |
| [train_torch.py](train_torch.py) | Torch 入口：检索轨迹、IS 损失、Adam、保存 |
| [eval_torch.py](eval_torch.py) | Torch 评测，写 JSONL 与 summary |
| [config.py](config.py) | 章节参数加本地执行参数 |
| [prepare_verl.py](prepare_verl.py) | 按章节顺序导出 verl JSONL |
| [verl_agent.py](verl_agent.py) / [verl_registry.py](verl_registry.py) | AgentLoop 与 adv/loss 注册 |
| [verl.yaml](verl.yaml) / [agent.yaml](agent.yaml) | verl 主配置与 AgentLoop 注册 |
| [train_ppo.sh](train_ppo.sh) / [eval_verl.sh](eval_verl.sh) | verl 训练与评测启动脚本 |
