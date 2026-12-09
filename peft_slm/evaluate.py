"""GSM8K / MATH evaluation with greedy decoding and exact-match scoring."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from peft_slm.config import load_config
from peft_slm.data import load_eval_dataset
from peft_slm.prompts import answers_match, extract_answer
from peft_slm.utils import set_seed


def load_for_eval(model_path: str, base_model: str | None = None) -> tuple:
    path = Path(model_path)
    merged = path / "merged"
    if (merged / "config.json").exists():
        # PiDoRA training exports a merged stock-HF copy for evaluation.
        path = merged
    adapter_cfg = path / "adapter_config.json"
    if adapter_cfg.exists():
        base = base_model or _read_base_from_adapter(path)
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            base,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(model, str(path))
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    model.eval()
    return model, tokenizer


def _read_base_from_adapter(path: Path) -> str:
    cfg_path = path / "adapter_config.json"
    if cfg_path.exists():
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data.get("base_model_name_or_path", str(path))
    raise ValueError(f"No adapter_config.json in {path}")


def generate_answer(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=0.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


def evaluate_dataset(model, tokenizer, dataset_name: str, max_new_tokens: int) -> dict:
    ds = load_eval_dataset(dataset_name)
    correct = 0
    total = len(ds)
    for row in tqdm(ds, desc=f"eval-{dataset_name}"):
        text = generate_answer(model, tokenizer, row["prompt"], max_new_tokens)
        pred = extract_answer(text)
        gold = row["gold"]
        if answers_match(pred, gold):
            correct += 1
    acc = 100.0 * correct / total if total else 0.0
    return {"dataset": dataset_name, "accuracy": acc, "correct": correct, "total": total}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate on GSM8K and MATH.")
    parser.add_argument("--config", type=str, default=None)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--base_model", type=str, default=None)
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--output_json", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(args.seed)
    datasets = args.datasets or cfg.get("eval_datasets", ["gsm8k", "math"])
    max_new_tokens = int(cfg.get("max_new_tokens", 512))

    model, tokenizer = load_for_eval(args.model_path, args.base_model)
    results = []
    for name in datasets:
        results.append(evaluate_dataset(model, tokenizer, name, max_new_tokens))

    out = {"model_path": args.model_path, "seed": args.seed, "results": results}
    print(json.dumps(out, indent=2))
    if args.output_json:
        Path(args.output_json).write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
