"""Training entrypoint (TRL SFTTrainer)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import Dataset
from transformers import TrainingArguments
from trl import SFTTrainer

from peft_slm.config import load_config
from peft_slm.data import load_metamath_dataset
from peft_slm.peft_factory import load_model_and_tokenizer
from peft_slm.pidora import merge_pidora_to_linear
from peft_slm.utils import set_seed


def _build_training_args(cfg: dict) -> TrainingArguments:
    return TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=float(cfg["num_train_epochs"]),
        per_device_train_batch_size=int(cfg["per_device_train_batch_size"]),
        gradient_accumulation_steps=int(cfg["gradient_accumulation_steps"]),
        learning_rate=float(cfg["learning_rate"]),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=float(cfg.get("warmup_ratio", 0.03)),
        bf16=bool(cfg.get("bf16", True)),
        logging_steps=int(cfg.get("logging_steps", 10)),
        save_strategy=cfg.get("save_strategy", "epoch"),
        save_total_limit=int(cfg.get("save_total_limit", 2)),
        gradient_checkpointing=bool(cfg.get("gradient_checkpointing", True)),
        report_to=cfg.get("report_to", "none"),
        remove_unused_columns=False,
        seed=int(cfg.get("seed", 42)),
    )


def train(cfg: dict) -> None:
    set_seed(int(cfg["seed"]))
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(cfg)
    train_ds = load_metamath_dataset(
        cfg["dataset_name"],
        split=cfg.get("dataset_split", "train"),
        max_samples=cfg.get("max_train_samples"),
        config=cfg.get("dataset_config"),
    )

    training_args = _build_training_args(cfg)
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        dataset_text_field="text",
        max_seq_length=int(cfg["max_seq_length"]),
        packing=False,
    )
    trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    if str(cfg.get("peft_method", "")).lower() in ("pidora", "qpidora"):
        # Also export a merged, stock-HF copy so peft_slm.evaluate (which
        # loads AutoModelForCausalLM) can score PiDoRA checkpoints.
        merged_dir = output_dir / "merged"
        merge_pidora_to_linear(model)
        model.save_pretrained(str(merged_dir))
        tokenizer.save_pretrained(str(merged_dir))

    meta = {
        "model_name": cfg["model_name"],
        "peft_method": cfg.get("peft_method"),
        "seed": cfg.get("seed"),
        "lora_r": cfg.get("lora_r"),
        "lora_alpha": cfg.get("lora_alpha"),
    }
    (output_dir / "run_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PEFT adapter on MetaMathQA.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--peft_method", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model_name:
        cfg["model_name"] = args.model_name
    if args.peft_method:
        cfg["peft_method"] = args.peft_method
    if args.output_dir:
        cfg["output_dir"] = args.output_dir
    if args.seed is not None:
        cfg["seed"] = args.seed

    train(cfg)


if __name__ == "__main__":
    main()
