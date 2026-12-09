"""Run training with merged default + method + model configs."""

from __future__ import annotations

import argparse
from pathlib import Path

from peft_slm.config_merge import merge_config_paths
from peft_slm.train import train


METHODS = ("lora", "qlora", "dora", "pissa", "loftq", "adalora", "pidora", "qpidora")
MODELS = {
    "qwen2.5-1.5b": "configs/models/qwen2.5-1.5b.yaml",
    "qwen2.5-7b": "configs/models/qwen2.5-7b.yaml",
    "llama3-8b": "configs/models/llama3-8b.yaml",
}
SEEDS = (42, 123, 456)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Train with stacked YAML configs.")
    parser.add_argument("--method", choices=METHODS, default="lora")
    parser.add_argument("--model", choices=list(MODELS.keys()), default="qwen2.5-1.5b")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--all_seeds", action="store_true")
    args = parser.parse_args()

    seeds = SEEDS if args.all_seeds else (args.seed,)
    for seed in seeds:
        paths = [
            root / "configs" / "default.yaml",
            root / "configs" / "methods" / f"{args.method}.yaml",
            root / MODELS[args.model],
        ]
        cfg = merge_config_paths(*paths)
        cfg["seed"] = seed
        if args.output_dir:
            cfg["output_dir"] = args.output_dir
        else:
            cfg["output_dir"] = str(
                root / "outputs" / f"{args.model}_{args.method}_seed{seed}"
            )
        train(cfg)


if __name__ == "__main__":
    main()
