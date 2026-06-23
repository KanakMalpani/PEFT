"""Batch evaluation across seeds and write summary JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from peft_slm.evaluate import evaluate_dataset, load_for_eval
from peft_slm.utils import set_seed

SEEDS = (42, 123, 456)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run_dir", type=str, required=True, help="outputs/<model>_<method>_seed* parent or single run")
    parser.add_argument("--datasets", nargs="+", default=["gsm8k", "math"])
    parser.add_argument("--output_json", type=str, default="eval_summary.json")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    runs = sorted(run_dir.glob("*_seed*")) if run_dir.is_dir() and not list(run_dir.glob("adapter_config.json")) else [run_dir]

    all_results = []
    for run in runs:
        seed = None
        for s in SEEDS:
            if f"seed{s}" in run.name:
                seed = s
                break
        set_seed(seed or 42)
        model, tokenizer = load_for_eval(str(run))
        entry = {"run": str(run), "seed": seed, "results": []}
        for ds in args.datasets:
            entry["results"].append(
                evaluate_dataset(model, tokenizer, ds, max_new_tokens=512)
            )
        all_results.append(entry)

    out_path = Path(args.output_json)
    out_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
