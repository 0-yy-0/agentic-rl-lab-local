# general-opd：学生与教师都用本地权重的 OPD

在本机跑 `experiments/general-opd/01-demo-sync.py` / `02-demo-async.py` 的 DeepMath on-policy 蒸馏：student 自己采样，另一个本地教师模型对同一串 `prompt + completion` 打分，两级 logprob 相减得到 reverse-KL。教师默认 `Qwen/Qwen3.8-27B`，要另一张卡或额外显存。环境见[本地运行环境](../../../local/README.md)；DeepMath-103K 第一次运行时从 ModelScope 下到 `experiments/general-opd/datasets/DeepMath-103K`。

## 入口命令

```bash
bash experiments/general-opd/local/run_torch.sh
bash experiments/general-opd/local/run_verl.sh

# 换模式或覆盖参数
bash experiments/general-opd/local/run_torch.sh --mode async --steps 1
```

`--mode sync|async` 决定调用 01 还是 02 脚本：sync 逐题等待，async 用 `asyncio.gather` 并发提交本轮全部题目。`run_verl.sh` 用 `torchrun`，rank 数由 `NPROC_PER_NODE` 控制。教师卡默认 `cuda:1`，用 `TEACHER_DEVICE` 覆盖。

## 输出

Torch 后端写到 `outputs/general-opd-torch/opd-deepmath-qwen35-4b-sync`，verl 后端写到同名的 `-verl` 目录；末段来自 `--mode`，`--mode async` 时默认换成 `-async`。整个训练只在结束时存一次。verl 目录里除原生 checkpoint 外有 `adapter/`，torch 目录本身就是 adapter。数据只读 `question`、不用标准答案，所以没有正确率，日志只看 `opd/reverse_kl_mean` 和回答长度。

## teacher 怎么加载

`common.py` 把 `--teacher-base-model` 固定成 `Qwen/Qwen3.8-27B`，与两个 demo 脚本的默认值一致；显式传 `--teacher-base-model` 或 `--teacher-model-path`（已训练好的 adapter）时以命令行为准。`common.py` 调 `load_deepmath` 读数据、调 `completion_teacher_logprobs` 打分，教师不重新生成。student 与 teacher 必须同词表，`train_verl.py` 用 `tokenizer.get_vocab()` 直接校验。

## torch 与 verl

两个后端都走 `common.py` 的 `collect`，教师打分在采样循环里完成，与后端无关。torch 侧逐 microbatch 累积 `student_logprob - teacher_logprob` 的梯度，整轮一次 `optimizer.step()`；verl 侧把同一批 Datum 交给 `TrainingWorker`，用 `loss_kind="importance_sampling"` 更新，`token_mean` 的分母是 completion token 数。

## 与 experiments/general-opd/01-demo-sync.py、02-demo-async.py 的差别

远端 LoRA client 换成本机两份 HF 权重；数据游标、prompt、reverse-KL 与指标都还是脚本里的函数。执行选项（设备、dtype、LoRA、microbatch、logprob 分块、输出目录）由 `source_args` 追加，实验超参不复制。

## 本章文件

- `common.py`：`--mode` 选脚本、参数装配、同步/异步采集、教师适配
- `train_torch.py` / `train_verl.py`：两个后端
- `run_torch.sh` / `run_verl.sh`：固定参数入口
