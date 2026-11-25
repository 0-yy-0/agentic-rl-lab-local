"""补齐固定 vLLM 版本中 Qwen3.5 的输入、输出嵌入 LoRA 注册。

vLLM 0.24.0 已有输出层 LoRA 的 logits 实现，但 Qwen3.5 缺少模块映射。
映射沿用上游 PR #48850，并同时放到多模态外层，供 worker 读取。
这里保留独立 adapter，不把输出层增量合并进共享的输入嵌入权重。
"""

from importlib import metadata
import logging
from typing import Any

PINNED_VLLM_VERSION = "0.24.0"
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

    每章的 ``verl_extensions`` 调用本函数。Ray 透传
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

    classes = (Qwen3_5ForCausalLMBase, Qwen3_5ForConditionalGeneration)
    missing = [
        cls
        for cls in classes
        if any(
            getattr(cls, "embedding_modules", {}).get(key) != value
            for key, value in EMBEDDING_MODULES.items()
        )
    ]
    if missing:
        installed = Version(version)
        if (
            installed.base_version != PINNED_VLLM_VERSION
            or installed.is_prerelease
            or installed.is_devrelease
        ):
            raise RuntimeError(
                f"vLLM {version} 的 Qwen3.5 嵌入 LoRA 注册与本教程不同；"
                f"请使用固定版本 {PINNED_VLLM_VERSION}，或对照 {UPSTREAM_FIX} 检查升级。"
            )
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
        "embedding_modules": dict(EMBEDDING_MODULES),
        "head_prefix": "language_model.lm_head",
        "upstream_fix": UPSTREAM_FIX,
    }
    logging.getLogger(__name__).info(
        "Qwen3.5 LoRA compatibility: %s", _result["status"]
    )
    return dict(_result)
