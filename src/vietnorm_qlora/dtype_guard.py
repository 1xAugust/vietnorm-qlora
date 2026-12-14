"""Trainable parameter dtype inspection and FP16 GradScaler compatibility guard."""
from __future__ import annotations

from typing import Any

_FLOATING_DTYPE_NAMES = frozenset(
    {"float16", "bfloat16", "float32", "float64", "half", "bfloat"}
)


def _dtype_label(dtype: Any) -> str:
    if dtype is None:
        return "unknown"
    text = str(dtype).strip()
    if text.startswith("torch."):
        text = text[len("torch.") :]
    return text or "unknown"


def _is_quantized_param(param: Any) -> bool:
    return (getattr(param, "quant_state", None) is not None) or bool(
        getattr(param, "bnb_quantized", False)
    )


def _is_floating_param(param: Any, dtype_label: str) -> bool:
    is_fp_fn = getattr(param, "is_floating_point", None)
    if callable(is_fp_fn):
        return bool(is_fp_fn())
    if dtype_label == "unknown":
        return False
    return dtype_label in _FLOATING_DTYPE_NAMES or "float" in dtype_label


def _iter_named_params(model: Any) -> list[tuple[str, Any]]:
    named_fn = getattr(model, "named_parameters", None)
    if callable(named_fn):
        return [(str(name), param) for name, param in named_fn()]
    params_fn = getattr(model, "parameters", None)
    if callable(params_fn):
        return [(f"param_{idx}", param) for idx, param in enumerate(params_fn())]
    return []


def collect_parameter_dtypes(model: Any) -> dict[str, Any]:
    """Summarize parameter tensor counts and dtypes across trainable, frozen, and quantized groups."""
    trainable_by_dtype: dict[str, int] = {}
    trainable_elements_by_dtype: dict[str, int] = {}
    frozen_by_dtype: dict[str, int] = {}
    quantized_by_dtype: dict[str, int] = {}

    trainable_tensors = 0
    trainable_elements = 0
    frozen_tensors = 0
    quantized_tensors = 0

    for _, param in _iter_named_params(model):
        label = _dtype_label(getattr(param, "dtype", None))
        numel = int(param.numel())
        is_quant = _is_quantized_param(param)
        if bool(getattr(param, "requires_grad", False)):
            trainable_tensors += 1
            trainable_elements += numel
            trainable_by_dtype[label] = trainable_by_dtype.get(label, 0) + 1
            trainable_elements_by_dtype[label] = (
                trainable_elements_by_dtype.get(label, 0) + numel
            )
        else:
            frozen_tensors += 1
            frozen_by_dtype[label] = frozen_by_dtype.get(label, 0) + 1
        if is_quant:
            quantized_tensors += 1
            quantized_by_dtype[label] = quantized_by_dtype.get(label, 0) + 1

    return {
        "trainable_tensors": trainable_tensors,
        "trainable_elements": trainable_elements,
        "trainable_by_dtype": dict(sorted(trainable_by_dtype.items())),
        "trainable_elements_by_dtype": dict(sorted(trainable_elements_by_dtype.items())),
        "frozen_tensors": frozen_tensors,
        "frozen_by_dtype": dict(sorted(frozen_by_dtype.items())),
        "quantized_tensors": quantized_tensors,
        "quantized_by_dtype": dict(sorted(quantized_by_dtype.items())),
    }


def _has_parameter_inspection_api(model: Any) -> bool:
    return callable(getattr(model, "named_parameters", None)) or callable(
        getattr(model, "parameters", None)
    )


def ensure_fp16_compatible_trainable_dtypes(
    model: Any,
    torch_mod: Any,
    *,
    fp16: bool,
    bf16: bool,
) -> dict[str, Any]:
    """Cast only trainable floating-point parameters to float32 when fp16 GradScaler is enabled."""
    if fp16 and bf16:
        raise ValueError("Invalid mixed precision configuration: fp16 and bf16 cannot both be True.")

    if not _has_parameter_inspection_api(model):
        empty = collect_parameter_dtypes(model)
        return {
            "fp16_enabled": bool(fp16),
            "bf16_enabled": bool(bf16),
            "target_trainable_dtype": "float32" if fp16 else None,
            "conversion_applied": False,
            "converted_tensors": 0,
            "converted_elements": 0,
            "converted_from_dtypes": {},
            "fp16_scaler_compatible": None,
            "parameter_api_present": False,
            "before": empty,
            "after": empty,
        }

    before = collect_parameter_dtypes(model)
    if before["trainable_tensors"] <= 0 or before["trainable_elements"] <= 0:
        raise RuntimeError(
            "No trainable parameters found after SFTTrainer initialization; refusing to train."
        )

    converted_tensors = 0
    converted_elements = 0
    converted_from_dtypes: dict[str, int] = {}

    if fp16:
        fp32_dtype = getattr(torch_mod, "float32", None)
        for name, param in _iter_named_params(model):
            if not bool(getattr(param, "requires_grad", False)):
                continue
            if _is_quantized_param(param):
                raise RuntimeError(
                    f"Quantized parameter {name!r} must remain frozen, not requires_grad=True."
                )
            raw_dtype = getattr(param, "dtype", None)
            label = _dtype_label(raw_dtype)
            if raw_dtype is None or not _is_floating_param(param, label):
                continue
            if label == "float32":
                continue
            if fp32_dtype is None:
                raise RuntimeError(
                    f"Cannot cast trainable parameter {name!r} ({label}) because torch.float32 is unavailable."
                )
            data_obj = getattr(param, "data", None)
            to_fn = getattr(data_obj, "to", None) if data_obj is not None else None
            if not callable(to_fn):
                raise RuntimeError(
                    f"Trainable parameter {name!r} ({label}) cannot be cast in-place via .data.to(float32)."
                )
            param.data = to_fn(fp32_dtype)
            converted_tensors += 1
            converted_elements += int(param.numel())
            converted_from_dtypes[label] = converted_from_dtypes.get(label, 0) + 1

    after = collect_parameter_dtypes(model)
    if after["trainable_tensors"] <= 0 or after["trainable_elements"] <= 0:
        raise RuntimeError("Trainable parameters vanished during dtype preparation.")
    if after["trainable_elements"] != before["trainable_elements"]:
        raise RuntimeError(
            "Trainable element count changed during dtype preparation: "
            f"{before['trainable_elements']} -> {after['trainable_elements']}."
        )
    if (
        after["frozen_by_dtype"] != before["frozen_by_dtype"]
        or after["quantized_by_dtype"] != before["quantized_by_dtype"]
    ):
        raise RuntimeError("Frozen or quantized base weights were altered unexpectedly.")

    incompatible: dict[str, int] = {}
    if fp16:
        for name, param in _iter_named_params(model):
            if not bool(getattr(param, "requires_grad", False)):
                continue
            raw_dtype = getattr(param, "dtype", None)
            label = _dtype_label(raw_dtype)
            if raw_dtype is not None and _is_floating_param(param, label) and label != "float32":
                incompatible[label] = incompatible.get(label, 0) + 1
        if incompatible:
            raise RuntimeError(
                "Incompatible trainable parameter dtype(s) remain for FP16 GradScaler: "
                f"{incompatible}"
            )

    return {
        "fp16_enabled": bool(fp16),
        "bf16_enabled": bool(bf16),
        "target_trainable_dtype": "float32" if fp16 else None,
        "conversion_applied": converted_tensors > 0,
        "converted_tensors": converted_tensors,
        "converted_elements": converted_elements,
        "converted_from_dtypes": dict(sorted(converted_from_dtypes.items())),
        "fp16_scaler_compatible": (not incompatible) if fp16 else None,
        "parameter_api_present": True,
        "before": before,
        "after": after,
    }
