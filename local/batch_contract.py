"""生成物理批策略的旧导入路径；实现已并入 ``local.sampling``。

各章 ``config.py`` / ``common.py`` 仍写 ``from local.batch_contract import ...``，
这里原样转发，避免为了一个导入路径去改 5 个章节文件。**新代码请直接从
``local.sampling`` 导入**；本模块不包含任何实现。
"""

from local.sampling import (
    add_generation_batch_args,
    bind_generation_batch,
    generation_batch_plan,
    runtime_generation_batch,
)

__all__ = [
    "add_generation_batch_args",
    "bind_generation_batch",
    "generation_batch_plan",
    "runtime_generation_batch",
]
