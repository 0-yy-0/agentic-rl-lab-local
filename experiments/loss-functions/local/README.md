# 在本地验证损失函数

配合[原章](../readme.md)，运行固定张量示例，观察 IS、PPO 和 CISPO 的损失及逐 token 梯度。无需模型、训练数据或 PyTRIO 账户。

- [PyTorch 示例](torch.md)
- [verl 示例](verl.md)

两个示例使用同一组张量与同一份公式实现，默认 `--reduction sum` 的输出为 IS = -1.0、PPO = -0.3999999999999999、CISPO = 2.0。预期数值写在两篇文档的表格里，读者可逐位对照。

两者只需 CPU。PyTorch 示例已在 macOS arm64、Python 3.12 上实际运行；verl 示例已在维护者的 Python 3.12 + PyTorch 2.11 + 固定 verl 提交环境中实际运行。读者从空环境自行安装 verl 的步骤未复验，见 [verl 示例](verl.md)的环境说明。
