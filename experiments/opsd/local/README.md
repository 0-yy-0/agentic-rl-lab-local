# OPD：on-policy self-distillation（本地执行）

student 只看题面生成轨迹，teacher 是同一个模型关掉 LoRA adapter 时的前向、额外看到特权参考解答，用两者逐 token 的差构造 reverse-KL。数据与指标口径来自 `experiments/opsd/01-opsd-{sync,async}.py`，AIME25 由 `experiments/opsd/00-datasets.py` 准备。环境见[本地运行环境](../../../local/README.md)。

## 入口命令

```bash
bash experiments/opsd/local/run_torch.sh                 # torch 后端
bash experiments/opsd/local/run_verl.sh                  # verl 后端
NPROC_PER_NODE=2 bash experiments/opsd/local/run_verl.sh # 多 rank

# 评测
python experiments/opsd/local/eval_torch.py --model-path outputs/opsd-verl/step000100/adapter
```

两个脚本里的步数、批大小、并发数只是推荐起点，可直接覆盖；`--mode sync|async` 决定逐题等待还是 `asyncio.gather` 并发提交。`eval_torch.py` 跑 AIME25 的 Average@N / Pass@N。

## 输出

Torch 后端写到 `outputs/opsd-torch/stepNNNNNN`，verl 后端写到 `outputs/opsd-verl/stepNNNNNN`，后者多一个 `adapter/` 子目录。`--steps` 到顶时总会再存一次，`--save-every-steps` 控制中途保存。日志里看 `opd/reverse_kl_mean`、回答长度和 `sampling/snapshot_seconds`。

## teacher 怎么加载

teacher 不占另一份权重：`local.distillation_ops.BaseTeacher` 在算 logprob 前后临时 `disable_adapter()`，所以 teacher 就是同一模型的基座前向。

`experiments/opsd/01-opsd-*.py` 调的是 `teacher_client.completion_logprobs*`，而 PyTRIO SDK 0.2.9 只有 `compute_logprobs*`。`common.py` 的 `PromptCompletionTeacher` 以 `compute_logprobs*` 为真实入口，保留旧名作别名，两个后端都经 `make_teacher` 构造。

## torch 与 verl

两个入口共用 `common.py` 的采样与 teacher 打分，差别只在更新那一步。torch 侧手写逐 token 的 `student_logprob - teacher_logprob` 目标并累积梯度；verl 侧把同一批 Datum 交给 `TrainingWorker`，用 `loss_kind="importance_sampling"` 更新，`token_mean` 的分母是 completion token 数。

## 与 experiments/opsd/01-opsd-sync.py、01-opsd-async.py 的差别

远端 client 换成本机一个模型加 PEFT；rollout、reverse-KL 定义与指标都还是脚本里的函数。执行选项（设备、dtype、LoRA、microbatch、logprob 分块、输出目录）由 `source_args` 追加，算法超参不复制。

## 本章文件

- `common.py`：参数装配、采样参数、并发 rollout、teacher 适配器、指标
- `train_torch.py` / `train_verl.py`：两个后端
- `eval_torch.py`：AIME25 评测
- `run_torch.sh` / `run_verl.sh`：固定参数入口
