"""Shared inference contract for untuned baseline (#12) and QLoRA adapters (#14/#15)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import Any

from .prompt import SYSTEM_INSTRUCTION

INFERENCE_CONTRACT_VERSION = "1"
SUPPORTED_PRECISIONS = ("nf4", "fp16")


def _no_grad_context(torch_mod: Any):
    ctx_fn = getattr(torch_mod, "no_grad", None)
    if callable(ctx_fn):
        return ctx_fn()
    return nullcontext()


def _normalize_token_id_spec(val: Any) -> int | list[int] | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return int(val)
    if isinstance(val, (list, tuple)):
        items: list[int] = []
        for item in val:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(f"Unsupported token id element in generation config: {item!r}")
            items.append(int(item))
        return items
    raise ValueError(f"Unsupported token id value in generation config: {val!r}")


def _json_safe_scalar_or_seq(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, (list, tuple)):
        return [_json_safe_scalar_or_seq(v) for v in val]
    return str(val)


def build_quant_config(
    precision: str,
    transformers_mod: Any,
    torch_mod: Any,
) -> tuple[Any, dict[str, Any]]:
    """Build quantization config matching the QLoRA base weights when precision='nf4'."""
    if precision == "nf4":
        bnb_cls = transformers_mod.BitsAndBytesConfig
        cfg = bnb_cls(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch_mod.float16,
        )
        meta = {
            "precision": "nf4",
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "float16",
            "matches_qlora_base_quantization": True,
        }
        return cfg, meta
    if precision == "fp16":
        meta = {
            "precision": "fp16",
            "load_in_4bit": False,
            "torch_dtype": "float16",
            "matches_qlora_base_quantization": False,
        }
        return None, meta
    raise ValueError(
        f"Unsupported baseline precision {precision!r}; choose from {SUPPORTED_PRECISIONS}."
    )


def prepare_tokenizer_for_inference(tokenizer: Any) -> None:
    """Configure deterministic left-padding without clobbering existing Qwen pad tokens."""
    if getattr(tokenizer, "pad_token", None) is None:
        tokenizer.pad_token = tokenizer.eos_token
    if (
        getattr(tokenizer, "pad_token_id", None) is None
        and getattr(tokenizer, "eos_token_id", None) is not None
    ):
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.padding_side = "left"


def format_normalization_prompts(tokenizer: Any, originals: Sequence[str]) -> list[str]:
    """Render canonical 2-turn chat prompts using apply_chat_template(tokenize=False)."""
    prompts: list[str] = []
    for orig in originals:
        prompts.append(
            tokenizer.apply_chat_template(
                [
                    {"role": "system", "content": SYSTEM_INSTRUCTION},
                    {"role": "user", "content": orig},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    return prompts


def _tensor_shape_2d(obj: Any) -> tuple[int, int]:
    shape = getattr(obj, "shape", None)
    if shape is not None and len(shape) == 2:
        return int(shape[0]), int(shape[1])
    rows = len(obj)
    cols = len(obj[0]) if rows > 0 else 0
    return rows, cols


def tokenize_normalization_prompts(tokenizer: Any, prompts: Sequence[str]) -> tuple[Any, int]:
    """Tokenize pre-templated prompts with add_special_tokens=False, left-padding, and attention_mask."""
    if getattr(tokenizer, "padding_side", None) != "left":
        raise ValueError(
            f"Batched causal-LM inference requires tokenizer.padding_side == 'left', got {getattr(tokenizer, 'padding_side', None)!r}."
        )
    enc = tokenizer(
        list(prompts),
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    )
    if not isinstance(enc, Mapping) or "input_ids" not in enc or "attention_mask" not in enc:
        raise ValueError("Tokenizer encoding must return both 'input_ids' and 'attention_mask'.")
    id_rows, id_cols = _tensor_shape_2d(enc["input_ids"])
    mask_rows, mask_cols = _tensor_shape_2d(enc["attention_mask"])
    if id_rows != len(prompts) or (id_rows, id_cols) != (mask_rows, mask_cols):
        raise ValueError(
            f"Tokenizer batch shape mismatch: input_ids={(id_rows, id_cols)}, attention_mask={(mask_rows, mask_cols)}."
        )
    return enc, id_cols


def inspect_generation_config(model: Any) -> dict[str, Any] | None:
    """Capture model.generation_config fields from the loaded checkpoint before overrides."""
    gen_cfg = getattr(model, "generation_config", None)
    if gen_cfg is None:
        return None
    fields = (
        "bos_token_id",
        "pad_token_id",
        "eos_token_id",
        "do_sample",
        "temperature",
        "top_p",
        "top_k",
        "repetition_penalty",
        "max_new_tokens",
        "transformers_version",
    )
    out: dict[str, Any] = {}
    for key in fields:
        if isinstance(gen_cfg, Mapping):
            if key in gen_cfg:
                out[key] = _json_safe_scalar_or_seq(gen_cfg[key])
        elif hasattr(gen_cfg, key):
            out[key] = _json_safe_scalar_or_seq(getattr(gen_cfg, key))
    return out


def resolve_generation_contract(
    generation_params: Mapping[str, Any],
    tokenizer: Any,
    model: Any = None,
) -> tuple[dict[str, Any] | None, dict[str, Any], dict[str, Any]]:
    """Build generation kwargs while preserving multi-token eos_token_id (e.g. [151645, 151643])."""
    raw_cfg = inspect_generation_config(model)
    model_eos = raw_cfg.get("eos_token_id") if raw_cfg else None
    tok_eos = getattr(tokenizer, "eos_token_id", None)
    eos_id = _normalize_token_id_spec(model_eos if model_eos is not None else tok_eos)

    tok_pad = getattr(tokenizer, "pad_token_id", None)
    model_pad = raw_cfg.get("pad_token_id") if raw_cfg else None
    pad_raw = tok_pad if tok_pad is not None else model_pad
    pad_id = int(pad_raw) if isinstance(pad_raw, int) and not isinstance(pad_raw, bool) else None

    do_sample = bool(generation_params["do_sample"])
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(generation_params["max_new_tokens"]),
        "do_sample": do_sample,
        "num_beams": int(generation_params["num_beams"]),
        "repetition_penalty": float(generation_params["repetition_penalty"]),
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
    }
    if do_sample:
        if generation_params.get("temperature") is not None:
            gen_kwargs["temperature"] = float(generation_params["temperature"])
        if generation_params.get("top_p") is not None:
            gen_kwargs["top_p"] = float(generation_params["top_p"])
    else:
        # Neutralize Qwen generation_config.json sampling fields cleanly under greedy decoding.
        gen_kwargs["temperature"] = None
        gen_kwargs["top_p"] = None
        gen_kwargs["top_k"] = None

    bos_raw = (
        raw_cfg.get("bos_token_id")
        if raw_cfg and raw_cfg.get("bos_token_id") is not None
        else getattr(tokenizer, "bos_token_id", None)
    )
    effective_cfg: dict[str, Any] = {
        "contract_version": INFERENCE_CONTRACT_VERSION,
        "apply_chat_template": True,
        "add_generation_prompt": True,
        "tokenize_add_special_tokens": False,
        "padding_side": "left",
        "stop_policy": generation_params.get("stop_policy", "eos_or_max_new_tokens"),
        "bos_token_id": _json_safe_scalar_or_seq(bos_raw),
        **gen_kwargs,
    }
    return raw_cfg, gen_kwargs, effective_cfg


def build_generation_kwargs(
    generation_params: Mapping[str, Any],
    tokenizer: Any,
    model: Any = None,
) -> dict[str, Any]:
    """Translate locked benchmark generation_params into Transformers model.generate kwargs."""
    _, gen_kwargs, _ = resolve_generation_contract(generation_params, tokenizer, model=model)
    return gen_kwargs


def slice_generated_tokens(output_sequence: Sequence[int] | Any, prompt_width: int) -> Any:
    """Slice left-padded prompt prefix off generated token sequence."""
    if len(output_sequence) < prompt_width:
        raise ValueError(
            f"Generated sequence length {len(output_sequence)} is shorter than prompt_width {prompt_width}."
        )
    return output_sequence[prompt_width:]


def generate_normalization_batch(
    model: Any,
    tokenizer: Any,
    originals: Sequence[str],
    gen_kwargs: Mapping[str, Any],
    torch_mod: Any,
    device: Any,
) -> list[str]:
    """Run deterministic batched generation under the shared inference contract."""
    prompts = format_normalization_prompts(tokenizer, originals)
    enc, prompt_width = tokenize_normalization_prompts(tokenizer, prompts)
    if hasattr(enc, "to"):
        enc = enc.to(device)
    with _no_grad_context(torch_mod):
        out_ids = model.generate(**enc, **dict(gen_kwargs))
    if len(out_ids) != len(originals):
        raise ValueError(
            f"model.generate returned {len(out_ids)} sequences for batch size {len(originals)}."
        )
    predictions: list[str] = []
    for row_pos in range(len(originals)):
        gen_tokens = slice_generated_tokens(out_ids[row_pos], prompt_width)
        decoded = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        predictions.append(str(decoded).strip())
    return predictions
