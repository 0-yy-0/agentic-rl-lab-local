# 在本地验证损失函数

用固定张量跑 IS、PPO、CISPO 三种目标，打印损失和对每个 token 的梯度。不需要模型、训练数据或 GPU。

- [PyTorch 示例](torch.md)：CPU 安装 `torch==2.8.0`，直接对 logprob 张量求导。
- [verl 示例](verl.md)：调用 `verl==0.9.1` 的 `agg_loss` 与两个 `compute_policy_loss_*`。

两个示例读同一组张量：比例 0.5 / 1.0 / 1.5 / 1.5 / 0.5，优势 +1 / +1 / +1 / −1 / −1。默认 `--reduction sum` 都输出 IS = -1.0、PPO = -0.3999999999999999、CISPO = 2.0。公式见[章节说明](../readme.md)。
