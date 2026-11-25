import importlib


def require_qwen35_fast_kernels(model):
    if model.config.model_type != "qwen3_5":
        raise ValueError("此检查要求使用 Qwen3.5 模型")
    expected_count = model.config.text_config.layer_types.count("linear_attention")
    if expected_count < 1:
        raise ValueError("模型配置缺少线性注意力层")
    bindings = {
        "causal_conv1d_fn": "causal_conv1d_fn",
        "causal_conv1d_update": "causal_conv1d_update",
        "chunk_gated_delta_rule": "chunk_gated_delta_rule",
        "recurrent_gated_delta_rule": "fused_recurrent_gated_delta_rule",
    }
    layers = []
    for name, layer in model.named_modules():
        if type(layer).__name__ != "Qwen3_5GatedDeltaNet":
            continue
        implementation = importlib.import_module(type(layer).__module__)
        if implementation.is_fast_path_available is not True:
            raise RuntimeError(f"线性注意力加速依赖未全部启用：{name}")
        functions = {}
        for attribute, symbol in bindings.items():
            expected = getattr(implementation, symbol)
            actual = getattr(layer, attribute)
            if not callable(expected) or actual is not expected:
                raise RuntimeError(f"模型函数未绑定准确加速实现：{name}.{attribute}")
            functions[attribute] = {
                "symbol": symbol,
                "module": expected.__module__,
                "name": expected.__qualname__,
            }
        norm_class = implementation.FusedRMSNormGated
        if norm_class is None or not isinstance(layer.norm, norm_class):
            raise RuntimeError(f"模型归一化未绑定准确加速实现：{name}.norm")
        layers.append({
            "name": name,
            "implementation": implementation.__name__,
            "functions": functions,
            "norm": {
                "module": type(layer.norm).__module__,
                "name": type(layer.norm).__qualname__,
            },
        })
    if len(layers) != expected_count:
        raise RuntimeError(
            f"实际线性注意力层数与模型配置不一致：{len(layers)} / {expected_count}"
        )
    return {
        "status": "actual_model_fast_kernel_bindings_verified",
        "layer_count": len(layers),
        "layers": layers,
        "kernel_execution_verified": False,
        "scope": "实际已加载模型的对象绑定；CUDA计算、梯度与吞吐另行实测。",
    }
