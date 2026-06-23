"""ChatML prompts and answer extraction for math benchmarks."""

from __future__ import annotations

import re

CHATML_USER_START = "<|im_start|>user\n"
CHATML_ASSISTANT_START = "<|im_start|>assistant\n"
CHATML_END = ""


def format_chatml(user: str, assistant: str | None = None) -> str:
    parts = [f"{CHATML_USER_START}{user.strip()}{CHATML_END}\n"]
    if assistant is not None:
        parts.append(f"{CHATML_ASSISTANT_START}{assistant.strip()}{CHATML_END}")
    else:
        parts.append(CHATML_ASSISTANT_START)
    return "".join(parts)


def format_metamath_example(example: dict) -> dict:
    """MetaMathQA fields vary; support common column names."""
    query = example.get("query") or example.get("question") or example.get("input")
    response = example.get("response") or example.get("answer") or example.get("output")
    if query is None or response is None:
        raise KeyError(f"Unexpected MetaMathQA columns: {list(example.keys())}")
    return {
        "text": format_chatml(str(query), str(response)),
        "query": str(query),
        "response": str(response),
    }


def format_eval_prompt(question: str) -> str:
    return format_chatml(question)


# GSM8K / MATH style: last numeric token or #### marker
_NUM_PATTERN = re.compile(
    r"(?:####\s*(-?\d[\d,]*\.?\d*)|(-?\d[\d,]*\.?\d*)\s*$)"
)
_BOXED_PATTERN = re.compile(r"\\boxed\{([^}]+)\}")


def _normalize_number(text: str) -> str | None:
    text = text.strip().replace(",", "").replace("$", "").replace("%", "")
    if not text:
        return None
    try:
        val = float(text)
        if val == int(val):
            return str(int(val))
        return str(val)
    except ValueError:
        return None


def extract_answer(text: str) -> str | None:
    """Extract final numeric answer for exact-match scoring."""
    boxed = _BOXED_PATTERN.findall(text)
    if boxed:
        return _normalize_number(boxed[-1])

    for line in reversed(text.splitlines()):
        line = line.strip()
        if not line:
            continue
        m = _NUM_PATTERN.search(line)
        if m:
            raw = m.group(1) or m.group(2)
            return _normalize_number(raw)
        nums = re.findall(r"-?\d[\d,]*\.?\d*", line)
        if nums:
            return _normalize_number(nums[-1])
    return None


def answers_match(pred: str | None, gold: str | None) -> bool:
    if pred is None or gold is None:
        return False
    return pred == gold
