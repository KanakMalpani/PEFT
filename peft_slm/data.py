"""Dataset loading and formatting."""

from __future__ import annotations

from typing import Any

from datasets import Dataset, load_dataset

from peft_slm.prompts import format_eval_prompt, format_metamath_example


def load_metamath_dataset(
    dataset_name: str,
    split: str = "train",
    max_samples: int | None = None,
    config: str | None = None,
) -> Dataset:
    ds = load_dataset(dataset_name, config, split=split)
    if max_samples is not None:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds.map(format_metamath_example, remove_columns=ds.column_names)


def _gsm8k_fields(example: dict) -> dict:
    question = example["question"]
    answer_raw = example["answer"]
    # GSM8K answers end with #### number
    gold = answer_raw.split("####")[-1].strip().replace(",", "")
    return {
        "question": question,
        "gold": gold,
        "prompt": format_eval_prompt(question),
    }


def _math_fields(example: dict) -> dict:
    problem = example.get("problem") or example.get("question")
    solution = example.get("solution") or example.get("answer") or ""
    from peft_slm.prompts import extract_answer

    gold = extract_answer(solution) or ""
    return {
        "question": problem,
        "gold": gold,
        "prompt": format_eval_prompt(str(problem)),
    }


def load_eval_dataset(name: str) -> Dataset:
    name = name.lower()
    if name == "gsm8k":
        ds = load_dataset("gsm8k", "main", split="test")
        return ds.map(_gsm8k_fields, remove_columns=ds.column_names)
    if name == "math":
        ds = load_dataset("hendrycks/competition_math", split="test")
        return ds.map(_math_fields, remove_columns=ds.column_names)
    raise ValueError(f"Unknown eval dataset: {name}")


def dataset_to_text_column(ds: Dataset, text_column: str = "text") -> Dataset:
    if text_column not in ds.column_names:
        raise ValueError(f"Column {text_column} not in dataset")
    return ds
