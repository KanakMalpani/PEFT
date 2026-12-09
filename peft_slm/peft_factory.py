"""Build PEFT configs and prepare models for training."""

from __future__ import annotations

from typing import Any

import torch
from peft import (
    AdaLoraConfig,
    LoftQConfig,
    LoraConfig,
    PeftModel,
    get_peft_model,
    prepare_model_for_kbit_training,
)
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from peft_slm.pidora import apply_pidora

SUPPORTED_METHODS = (
    "lora",
    "qlora",
    "dora",
    "pissa",
    "loftq",
    "adalora",
    "pidora",
    "qpidora",
)


def _bnb_config(cfg: dict[str, Any]) -> BitsAndBytesConfig:
    compute_dtype = torch.bfloat16 if cfg.get("bf16", True) else torch.float16
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=cfg.get("use_double_quant", True),
    )


def _lora_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    use_rslora = cfg.get("use_rslora", False)
    return {
        "r": int(cfg["lora_r"]),
        "lora_alpha": int(cfg["lora_alpha"]),
        "lora_dropout": float(cfg.get("lora_dropout", 0.05)),
        "target_modules": list(cfg["target_modules"]),
        "bias": "none",
        "task_type": "CAUSAL_LM",
        "use_rslora": use_rslora,
    }


def build_peft_config(method: str, cfg: dict[str, Any]) -> LoraConfig | AdaLoraConfig:
    method = method.lower()
    if method not in SUPPORTED_METHODS:
        raise ValueError(f"Unsupported method {method}. Choose from {SUPPORTED_METHODS}")
    if method in ("pidora", "qpidora"):
        raise ValueError(
            "PiDoRA/Q-PiDoRA are not LoraConfig methods; build them via "
            "load_model_and_tokenizer (peft_slm.pidora.apply_pidora)."
        )

    kwargs = _lora_kwargs(cfg)

    if method == "adalora":
        return AdaLoraConfig(
            init_r=int(cfg["lora_r"]),
            target_r=int(cfg.get("adalora_target_r", 8)),
            tinit=int(cfg.get("adalora_tinit", 200)),
            tfinal=int(cfg.get("adalora_tfinal", 1000)),
            deltaT=int(cfg.get("adalora_delta_t", 10)),
            lora_alpha=int(cfg["lora_alpha"]),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            target_modules=list(cfg["target_modules"]),
            task_type="CAUSAL_LM",
        )

    if method == "dora":
        kwargs["use_dora"] = True

    if method == "pissa":
        kwargs["init_lora_weights"] = "pissa"

    if method == "loftq":
        kwargs["init_lora_weights"] = "loftq"
        loftq_bits = int(cfg.get("loftq_bits", 4))
        kwargs["loftq_config"] = LoftQConfig(loftq_bits=loftq_bits)

    return LoraConfig(**kwargs)


def load_model_and_tokenizer(cfg: dict[str, Any]) -> tuple[Any, Any]:
    model_name = cfg["model_name"]
    method = cfg.get("peft_method", "lora").lower()
    use_4bit = method in ("qlora", "loftq") or cfg.get("load_in_4bit", False)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "device_map": "auto",
    }
    if cfg.get("use_flash_attention_2", False):
        model_kwargs["attn_implementation"] = "flash_attention_2"
    if use_4bit:
        model_kwargs["quantization_config"] = _bnb_config(cfg)
    elif cfg.get("bf16", True):
        model_kwargs["torch_dtype"] = torch.bfloat16

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    if method in ("pidora", "qpidora"):
        # PiDoRA replaces targeted linears with SVD-initialized DoRA-style
        # layers; Q-PiDoRA additionally NF4-quantizes the frozen residual.
        # The base model is loaded in BF16 here (not bitsandbytes 4-bit) so
        # the truncated SVD sees the true pretrained weights.
        apply_pidora(
            model,
            target_modules=list(cfg["target_modules"]),
            r=int(cfg["lora_r"]),
            alpha=int(cfg["lora_alpha"]),
            use_rslora=bool(cfg.get("use_rslora", False)),
            dropout=float(cfg.get("lora_dropout", 0.0)),
            quantize_residual=(method == "qpidora"),
        )
        if cfg.get("gradient_checkpointing", True):
            model.gradient_checkpointing_enable()
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
        return model, tokenizer

    if use_4bit and cfg.get("gradient_checkpointing", True):
        model = prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=cfg.get("gradient_checkpointing", True)
        )

    peft_config = build_peft_config(method, cfg)
    model = get_peft_model(model, peft_config)
    return model, tokenizer


def merge_and_save_adapter(model: PeftModel, output_dir: str) -> None:
    model.save_pretrained(output_dir)
