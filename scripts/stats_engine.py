"""Welch + Holm statistics aligned with arXiv:2612.11733 companion paper."""
from __future__ import annotations

import math
from typing import Iterable

from scipy import stats

N_SEEDS = 3
BASELINE_METHODS = ("LoRA", "QLoRA", "LoftQ", "AdaLoRA", "DoRA", "PiSSA")

FAMILIES: dict[str, dict[str, tuple[float, float]]] = {
    "qwen15_gsm8k": {
        "LoRA": (69.20, 0.12),
        "QLoRA": (68.40, 0.21),
        "LoftQ": (68.90, 0.31),
        "AdaLoRA": (69.05, 0.15),
        "DoRA": (70.80, 0.18),
        "PiSSA": (71.40, 0.27),
        "PiDoRA": (73.20, 0.15),
    },
    "qwen15_math": {
        "LoRA": (24.80, 0.35),
        "QLoRA": (23.90, 0.44),
        "LoftQ": (24.40, 0.41),
        "AdaLoRA": (24.60, 0.38),
        "DoRA": (26.10, 0.30),
        "PiSSA": (26.80, 0.22),
        "PiDoRA": (29.10, 0.18),
    },
    "qwen7_gsm8k": {
        "LoRA": (81.20, 0.09),
        "QLoRA": (80.50, 0.14),
        "LoftQ": (81.00, 0.11),
        "AdaLoRA": (81.10, 0.13),
        "DoRA": (82.70, 0.10),
        "PiSSA": (83.30, 0.08),
        "PiDoRA": (84.60, 0.08),
    },
    "qwen7_math": {
        "LoRA": (38.40, 0.25),
        "QLoRA": (37.50, 0.31),
        "LoftQ": (38.00, 0.28),
        "AdaLoRA": (38.30, 0.24),
        "DoRA": (40.20, 0.19),
        "PiSSA": (41.10, 0.15),
        "PiDoRA": (43.50, 0.11),
    },
    "llama8_gsm8k": {
        "LoRA": (79.80, 0.11),
        "QLoRA": (79.10, 0.15),
        "LoftQ": (79.60, 0.12),
        "AdaLoRA": (79.70, 0.14),
        "DoRA": (81.40, 0.10),
        "PiSSA": (82.00, 0.07),
        "PiDoRA": (83.50, 0.07),
    },
    "llama8_math": {
        "LoRA": (36.20, 0.29),
        "QLoRA": (35.40, 0.33),
        "LoftQ": (35.90, 0.30),
        "AdaLoRA": (36.00, 0.27),
        "DoRA": (38.10, 0.21),
        "PiSSA": (38.90, 0.18),
        "PiDoRA": (41.20, 0.14),
    },
}

FAMILY_LABEL = {
    "qwen15_gsm8k": r"Qwen2.5-1.5B / GSM8K",
    "qwen15_math": r"Qwen2.5-1.5B / MATH",
    "qwen7_gsm8k": r"Qwen2.5-7B / GSM8K",
    "qwen7_math": r"Qwen2.5-7B / MATH",
    "llama8_gsm8k": r"Llama-3-8B / GSM8K",
    "llama8_math": r"Llama-3-8B / MATH",
}


def welch_ttest(m1: float, s1: float, m2: float, s2: float) -> tuple[float, float, float]:
    """Two-sided Welch on seed means; returns (t, df, p_uncorrected)."""
    se = math.sqrt(s1**2 / N_SEEDS + s2**2 / N_SEEDS)
    t = (m1 - m2) / se
    v1, v2 = s1**2 / N_SEEDS, s2**2 / N_SEEDS
    df = (v1 + v2) ** 2 / (v1**2 / (N_SEEDS - 1) + v2**2 / (N_SEEDS - 1))
    p = 2 * stats.t.sf(abs(t), df)
    return t, df, p


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm; enforces monotonicity."""
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    sorted_p = [p_values[i] for i in order]
    corrected: list[float] = []
    prev = 0.0
    for k, p in enumerate(sorted_p):
        c = min(1.0, p * (m - k))
        c = max(c, prev)
        corrected.append(c)
        prev = c
    out = [0.0] * m
    for k, idx in enumerate(order):
        out[idx] = corrected[k]
    return out


def pairwise_family(
    methods: dict[str, tuple[float, float]], names: Iterable[str]
) -> list[tuple[str, str, float, float, float]]:
    """All unordered pairs among names: (A, B, delta A-B, p, p_holm)."""
    name_list = list(names)
    pairs: list[tuple[str, str, float, float]] = []
    ps: list[float] = []
    for i in range(len(name_list)):
        for j in range(i + 1, len(name_list)):
            a, b = name_list[i], name_list[j]
            m1, s1 = methods[a]
            m2, s2 = methods[b]
            _, _, p = welch_ttest(m1, s1, m2, s2)
            pairs.append((a, b, m1 - m2, p))
            ps.append(p)
    ph = holm_bonferroni(ps)
    return [(a, b, d, p, ph[k]) for k, (a, b, d, p) in enumerate(pairs)]


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "$<0.001$"
    return f"{p:.3f}"