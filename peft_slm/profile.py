"""VRAM, throughput, and energy profiling on consumer GPUs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from tqdm import tqdm

from pathlib import Path

import torch

from peft_slm.config import load_config
from peft_slm.config_merge import merge_config_paths
from peft_slm.peft_factory import load_model_and_tokenizer
from peft_slm.utils import set_seed


def _synthetic_batch(tokenizer, batch_size: int, seq_len: int) -> dict:
    text = "Solve: What is 12 + 7? " + "step " * 32
    enc = tokenizer(
        [text] * batch_size,
        return_tensors="pt",
        padding="max_length",
        max_length=seq_len,
        truncation=True,
    )
    return {k: v.to("cuda") for k, v in enc.items()}


def profile(cfg: dict) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for profiling")

    set_seed(int(cfg.get("seed", 42)))
    model, tokenizer = load_model_and_tokenizer(cfg)
    model.train()

    batch_size = int(cfg["per_device_train_batch_size"])
    seq_len = int(cfg["max_seq_length"])
    warmup = int(cfg.get("profile_warmup_steps", 50))
    measure = int(cfg.get("profile_measure_steps", 500))
    tdp = float(cfg.get("gpu_tdp_watts", 115))

    batch = _synthetic_batch(tokenizer, batch_size, seq_len)
    labels = batch["input_ids"].clone()

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["learning_rate"]),
    )

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()

    for step in range(warmup + measure):
        if step == warmup:
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            tokens = 0

        outputs = model(**batch, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        tokens += batch_size * seq_len

        if step == warmup + measure - 1:
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start

    peak_bytes = torch.cuda.max_memory_allocated()
    tok_per_sec = tokens / elapsed
    wh_per_10k = (tdp * (10_000 / tok_per_sec)) / 3600.0

    return {
        "model_name": cfg["model_name"],
        "peft_method": cfg.get("peft_method"),
        "peak_vram_gb": round(peak_bytes / (1024 ** 3), 2),
        "throughput_tok_s": round(tok_per_sec, 1),
        "energy_wh_per_10k": round(wh_per_10k, 3),
        "batch_size": batch_size,
        "seq_len": seq_len,
        "warmup_steps": warmup,
        "measure_steps": measure,
        "gpu_tdp_watts": tdp,
        "gpu_name": torch.cuda.get_device_name(0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile VRAM / throughput / energy.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=None)
    parser.add_argument("--peft_method", type=str, default=None)
    parser.add_argument("--output_json", type=str, default="profile_results.json")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    if args.config:
        cfg = merge_config_paths(root / "configs" / "default.yaml", args.config)
    else:
        cfg = load_config(None)
    if args.model_name:
        cfg["model_name"] = args.model_name
    if args.peft_method:
        cfg["peft_method"] = args.peft_method
    cfg["seed"] = args.seed

    result = profile(cfg)
    print(json.dumps(result, indent=2))
    Path(args.output_json).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
