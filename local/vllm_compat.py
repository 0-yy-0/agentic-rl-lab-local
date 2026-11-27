"""可选：给 Qwen3.5 的输出层 LoRA 补 vLLM 的嵌入模块注册。

本教程默认不训练输出层（``target_modules`` 不含 ``lm_head``，见
``local/verl_base.yaml``），因此**默认路径不会导入本模块**。只有你想复现
PyTRIO 原章 ``train_unembed=True`` 的行为时，才需要在章节的
``verl_registry.py`` 里显式 ``install_vllm_compat()``，并把 ``lm_head``
加回 ``target_modules``。

背景：上游 PR #48850 于 2026-08-19 合入 main，vLLM 0.29.0 起
``Qwen3_5ForCausalLMBase.embedding_modules`` 已自带
``embed_tokens → input_embeddings`` / ``lm_head → output_embeddings``。
但 Qwen3.5-4B 的 HF 架构是 ``Qwen3_5ForConditionalGeneration``（多模态外层），
它不继承这个文本类；而 worker 从顶层模型读取 ``embedding_modules``。
0.34.0 与 main 的外层类仍没有该映射，所以这里保留「缺就补」的逻辑。

``require_adapter_sync`` 是两条 verl trainer 注册都使用的默认路径。
``install_vllm_compat()`` 是可选路径，只在读者把 ``lm_head`` 加进 LoRA
targets 时才需要，并且**本仓没有任何训练跑过这条路**——它只验证到注册调用
本身不报错为止。
"""

from importlib import metadata
import logging
from typing import Any

# 输出层 LoRA 的 logits 实现从该版本开始；更低版本本教程不适用。
MIN_VLLM_VERSION = "0.24.0"
UPSTREAM_FIX = "https://github.com/vllm-project/vllm/pull/48850"
EMBEDDING_MODULES = {
    "embed_tokens": "input_embeddings",
    "lm_head": "output_embeddings",
}
_result: dict[str, Any] | None = None


def require_adapter_sync(config) -> None:
    """保持输出层增量独立，避免共享 head 的合并改变输入嵌入。"""
    if config.actor_rollout_ref.model.get("lora", {}).get("merge", False):
        raise ValueError(
            "本教程的输出层 LoRA 使用独立 adapter 同步，请保持 "
            "actor_rollout_ref.model.lora.merge=false；Qwen3.5 的输入、输出基础权重共享，"
            "直接 merge 会同时改变输入嵌入。"
        )


def install_vllm_compat(*, required: bool = False) -> dict[str, Any]:
    """在模型构建前安装注册；CPU 配置检查明确报告跳过 vLLM 初始化。

    每章的 ``verl_registry`` 调用本函数。Ray 透传
    ``VERL_USE_EXTERNAL_MODULES``；vLLM 子进程解析原生 verl worker
    extension 时也会导入该章节，调用顺序早于 ``load_model``。
    """
    global _result
    if _result is not None:
        if required and _result["status"] == "skipped":
            raise ModuleNotFoundError("按 local/README.md 安装固定的 verl/vLLM 环境")
        return dict(_result)

    try:
        version = metadata.version("vllm")
    except metadata.PackageNotFoundError as exc:
        _result = {
            "status": "skipped",
            "version": None,
            "reason": "vLLM is not installed",
        }
        if required:
            raise ModuleNotFoundError(
                "按 local/README.md 安装固定的 verl/vLLM 环境"
            ) from exc
        logging.getLogger(__name__).warning(
            "SKIP vLLM compatibility initialization: vLLM is not installed; "
            "configuration and CPU checks can continue."
        )
        return dict(_result)

    from packaging.version import Version
    from vllm.model_executor.models.qwen3_5 import (
        Qwen3_5ForCausalLMBase,
        Qwen3_5ForConditionalGeneration,
    )

    installed = Version(version)
    minimum = Version(MIN_VLLM_VERSION)
    if installed.release < minimum.release:
        raise RuntimeError(
            f"vLLM {version} 低于本教程支持的最低版本 {MIN_VLLM_VERSION}；"
            f"输出层 LoRA 的 logits 实现从 {MIN_VLLM_VERSION} 开始，"
            f"升级后再对照 {UPSTREAM_FIX} 检查。"
        )

    classes = (Qwen3_5ForCausalLMBase, Qwen3_5ForConditionalGeneration)
    missing = [
        cls
        for cls in classes
        if any(
            getattr(cls, "embedding_modules", {}).get(key) != value
            for key, value in EMBEDDING_MODULES.items()
        )
    ]
    for cls in missing:
        # 不改全局 SupportsLoRA 协议，也不改变其他模型的模块集合。
        cls.embedding_modules = (
            dict(getattr(cls, "embedding_modules", {})) | EMBEDDING_MODULES
        )

    mapper = Qwen3_5ForConditionalGeneration.hf_to_vllm_mapper
    expected = "language_model.lm_head.lora_A.weight"
    actual = mapper._map_name("lm_head.lora_A.weight")
    if actual != expected:
        raise RuntimeError(
            f"Qwen3.5 输出层权重映射发生变化：{actual!r}，预期 {expected!r}"
        )

    _result = {
        "status": "patched" if missing else "upstream",
        "version": version,
        "classes": [cls.__name__ for cls in classes],
        "patched_classes": [cls.__name__ for cls in missing],
        "embedding_modules": dict(EMBEDDING_MODULES),
        "head_prefix": "language_model.lm_head",
        "upstream_fix": UPSTREAM_FIX,
    }
    logging.getLogger(__name__).info(
        "Qwen3.5 LoRA compatibility: %s", _result["status"]
    )
    return dict(_result)
