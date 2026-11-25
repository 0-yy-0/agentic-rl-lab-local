from collections import Counter
import json

from local.qwen_kernel_contract import require_qwen35_fast_kernels


class Qwen35FastKernelObservation:
    def __init__(self, model):
        self.model = model
        self.call_counts = Counter()
        self.expected = set()
        self._emitted = set()
        self._replacements = []
        self._hooks = []
        self.contract = None

    def _record(self, label):
        self.call_counts[label] += 1
        if label not in self._emitted:
            self._emitted.add(label)
            print(
                "VISION_QWEN_FAST_KERNEL_CALL "
                + json.dumps({"binding": label, "calls": 1}, sort_keys=True),
                flush=True,
            )

    def __enter__(self):
        self.contract = require_qwen35_fast_kernels(self.model)
        attributes = (
            "causal_conv1d_fn",
            "causal_conv1d_update",
            "chunk_gated_delta_rule",
            "recurrent_gated_delta_rule",
        )
        for name, layer in self.model.named_modules():
            if type(layer).__name__ != "Qwen3_5GatedDeltaNet":
                continue
            for attribute in attributes:
                label = name + "." + attribute
                original = getattr(layer, attribute)
                self.expected.add(label)

                def traced(*args, _original=original, _label=label, **kwargs):
                    self._record(_label)
                    return _original(*args, **kwargs)

                setattr(layer, attribute, traced)
                self._replacements.append((layer, attribute, original))
            label = name + ".norm"
            self.expected.add(label)

            def norm_hook(_module, _inputs, _output, _label=label):
                self._record(_label)

            self._hooks.append(layer.norm.register_forward_hook(norm_hook))
        return self

    def __exit__(self, error_type, error, traceback):
        for handle in self._hooks:
            handle.remove()
        for layer, attribute, original in reversed(self._replacements):
            setattr(layer, attribute, original)
        missing = sorted(label for label in self.expected if not self.call_counts[label])
        record = {
            "contract": self.contract,
            "expected_bindings": len(self.expected),
            "called_bindings": len(self.expected) - len(missing),
            "missing_bindings": missing,
            "call_counts": dict(sorted(self.call_counts.items())),
            "fast_kernel_execution_verified": not missing,
        }
        print("VISION_QWEN_FAST_EXECUTION " + json.dumps(record, sort_keys=True), flush=True)
        if error_type is None and missing:
            raise RuntimeError("真实图文步骤未执行全部已绑定 Qwen 快内核")
        return False


def observe_qwen35_fast_kernel_execution(model):
    return Qwen35FastKernelObservation(model)
