"""固定 verl / Torch 2.11 / Python 3.12 的 FSDP2 LoRA 类布局兼容。"""

from contextlib import contextmanager
import sys


@contextmanager
def _native_fsdp_module(model):
    # Torch 2.11 的 FSDPModule 可直接与 PEFT 0.21 Linear 混入。
    # verl 的历史 ABC-first shim 反而改变 Python 3.12 的类布局，令
    # lm_head LoRA 的 fully_shard 在 __class__ 赋值时抛 TypeError。
    yield


def install_fsdp2_compat():
    """只修复本教程固定环境；保留原生 fully_shard 与 LoRA 模块。"""
    import torch

    if str(torch.__version__).split("+")[0] != "2.11.0" or sys.version_info[:2] != (
        3,
        12,
    ):
        return
    from verl.utils import fsdp_utils

    # apply_fsdp2 在调用时查该全局函数，重复安装也不会包裹多层。
    # 此上下文只被 FSDP2 包裹流程使用，不改变 FSDP1。
    fsdp_utils.maybe_patch_fsdp_module = _native_fsdp_module
