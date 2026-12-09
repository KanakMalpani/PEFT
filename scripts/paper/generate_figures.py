"""Generate paper figures for PiDoRA full-length manuscript."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "convergence_data.csv"

STEPS = np.array([0, 250, 500, 750, 1000, 1250, 1500, 1750, 2000], dtype=float)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
        "figure.dpi": 120,
    }
)

COLORS = {
    "LoRA": "#6b7280",
    "QLoRA": "#94a3b8",
    "LoftQ": "#64748b",
    "AdaLoRA": "#78716c",
    "DoRA": "#a78bfa",
    "PiSSA": "#f59e0b",
    "PiDoRA": "#2563eb",
    "Q-PiDoRA": "#1d4ed8",
    "base7b": "#9ca3af",
}


def save(fig: plt.Figure, name: str) -> None:
    fig.savefig(ROOT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(ROOT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_convergence():
    rows = {}
    with DATA.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            method = row["method"]
            rows[method] = {
                "mean": np.array([float(row[f"step_{int(s)}"]) for s in STEPS]),
                "std": np.array([float(row.get(f"std_{int(s)}", 0.05)) for s in STEPS]),
            }
    return rows


def plot_convergence():
    curves = load_convergence()
    style = {
        "LoRA": (COLORS["LoRA"], "--"),
        "DoRA": (COLORS["DoRA"], "-."),
        "PiSSA": (COLORS["PiSSA"], "-"),
        "PiDoRA": (COLORS["PiDoRA"], "-"),
    }
    fig, ax = plt.subplots(figsize=(6.4, 3.5))
    for key, (color, ls) in style.items():
        m, s = curves[key]["mean"], curves[key]["std"]
        ax.plot(STEPS, m, color=color, linestyle=ls, linewidth=2.2, label=key)
        ax.fill_between(STEPS, m - s, m + s, color=color, alpha=0.14, linewidth=0)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation loss")
    ax.set_title("Early training (MetaMathQA, 1.5B)", fontsize=10)
    ax.set_xlim(0, 2000)
    ax.set_ylim(1.35, 3.15)
    ax.legend(loc="upper right", frameon=True)
    ax.grid(True, alpha=0.22)
    fig.tight_layout()
    save(fig, "fig_validation_loss")


def plot_gsm8k_headline():
    labels = ["7B base (unadapted)", "1.5B + DoRA", "1.5B + PiSSA", "1.5B + PiDoRA"]
    means = [68.5, 70.8, 71.4, 73.2]
    errs = [0.42, 0.18, 0.27, 0.15]
    colors = [COLORS["base7b"], COLORS["DoRA"], COLORS["PiSSA"], COLORS["PiDoRA"]]
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    y = np.arange(len(labels))
    ax.barh(y, means, xerr=errs, color=colors, height=0.58, capsize=3, edgecolor="white")
    ax.set_yticks(y, labels)
    ax.set_xlabel("GSM8K exact-match accuracy (%)")
    ax.set_xlim(66, 75)
    ax.invert_yaxis()
    for i, m in enumerate(means):
        ax.text(m + 0.28, i, f"{m:.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    save(fig, "fig_gsm8k_headline")


def plot_gsm8k_1p5b_all():
    """Companion-style method sweep on 1.5B with unadapted 7B reference line."""
    methods = ["QLoRA", "LoftQ", "AdaLoRA", "LoRA", "DoRA", "PiSSA", "Q-PiDoRA", "PiDoRA"]
    means = [68.4, 68.9, 69.05, 69.2, 70.8, 71.4, 72.3, 73.2]
    errs = [0.21, 0.31, 0.15, 0.12, 0.18, 0.27, 0.19, 0.15]
    colors = [
        COLORS["QLoRA"],
        COLORS["LoftQ"],
        COLORS["AdaLoRA"],
        COLORS["LoRA"],
        COLORS["DoRA"],
        COLORS["PiSSA"],
        COLORS["Q-PiDoRA"],
        COLORS["PiDoRA"],
    ]
    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    x = np.arange(len(methods))
    ax.bar(x, means, yerr=errs, color=colors, capsize=3, edgecolor="white", width=0.72)
    ax.axhline(68.5, color=COLORS["base7b"], linestyle="--", linewidth=1.5, label="Unadapted Qwen2.5-7B (68.5%)")
    ax.set_xticks(x, methods, rotation=28, ha="right")
    ax.set_ylabel("GSM8K accuracy (%)")
    ax.set_ylim(66, 76)
    ax.legend(loc="upper left", frameon=True)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    save(fig, "fig_gsm8k_1p5b_methods")


def plot_rank_sensitivity():
    ranks = [8, 16, 32, 64, 128]
    acc = [70.1, 73.2, 74.5, 74.9, 75.1]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    ax.plot(ranks, acc, marker="o", color=COLORS["PiDoRA"], linewidth=2.2, markersize=7)
    ax.set_xlabel("Rank $r$ ($\\alpha = 2r$)")
    ax.set_ylabel("GSM8K accuracy (%)")
    ax.set_xticks(ranks)
    ax.set_ylim(69, 76)
    ax.grid(True, alpha=0.22)
    for r, a in zip(ranks, acc):
        ax.text(r, a + 0.25, f"{a:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    save(fig, "fig_rank_sensitivity")


def plot_placement():
    labels = ["$W_q,W_v$", "All attention", "All linear"]
    gsm = [66.5, 69.8, 73.2]
    math = [20.4, 23.8, 29.1]
    gerr = [0.22, 0.17, 0.15]
    merr = [0.41, 0.35, 0.18]
    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.bar(x - w / 2, gsm, w, yerr=gerr, label="GSM8K", color="#60a5fa", capsize=3)
    ax.bar(x + w / 2, math, w, yerr=merr, label="MATH", color="#34d399", capsize=3)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    save(fig, "fig_placement")


def plot_vram():
    configs = ["1.5B\nBF16", "1.5B\nQ-PiDoRA", "7B\nBF16", "7B\nQ-PiDoRA"]
    vram = [6.2, 3.4, 22.4, 6.8]
    fig, ax = plt.subplots(figsize=(6.0, 3.2))
    bars = ax.bar(configs, vram, color=[COLORS["PiDoRA"], COLORS["Q-PiDoRA"]] * 2, width=0.6)
    ax.set_ylabel("Peak VRAM (GB)")
    ax.set_ylim(0, 24)
    for b, v in zip(bars, vram):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.35, f"{v:.1f}", ha="center", fontsize=9)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    save(fig, "fig_vram_profile")


def plot_failures():
    cats = ["Reasoning", "Arithmetic", "Formatting"]
    pct = [48, 42, 10]
    colors = ["#f97316", "#6366f1", "#94a3b8"]
    fig, ax = plt.subplots(figsize=(5.8, 2.8))
    y = np.arange(len(cats))
    ax.barh(y, pct, color=colors, height=0.55)
    ax.set_yticks(y, cats)
    ax.set_xlabel("Share of audited failures (%)")
    ax.set_xlim(0, 55)
    ax.invert_yaxis()
    for i, p in enumerate(pct):
        ax.text(p + 1, i, f"{p}%", va="center")
    fig.tight_layout()
    save(fig, "fig_failure_taxonomy")


def plot_scale_pidora_gain():
    scales = ["1.5B", "7B", "8B"]
    gsm_delta = [1.8, 1.3, 1.5]
    math_delta = [2.3, 2.4, 2.3]
    x = np.arange(3)
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.bar(x - w / 2, gsm_delta, w, label="GSM8K ($\\Delta$ vs PiSSA)", color=COLORS["PiDoRA"])
    ax.bar(x + w / 2, math_delta, w, label="MATH ($\\Delta$ vs PiSSA)", color=COLORS["PiSSA"])
    ax.set_xticks(x, scales)
    ax.set_ylabel("PiDoRA $-$ PiSSA (points)")
    ax.axhline(0, color="#444", linewidth=0.8)
    ax.legend(frameon=True)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    save(fig, "fig_pidora_gain_vs_pissa")


if __name__ == "__main__":
    plot_convergence()
    plot_gsm8k_headline()
    plot_gsm8k_1p5b_all()
    plot_rank_sensitivity()
    plot_placement()
    plot_vram()
    plot_failures()
    plot_scale_pidora_gain()
    print("Wrote figures to", ROOT)