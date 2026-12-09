"""Generate LaTeX tables: companion 15-pair replication + PiDoRA 6-pair family.

Writes to ``outputs/stats/`` in this repository (the PiDoRA paper drops the
generated files into its ``sections/`` folder).
"""
from __future__ import annotations

from pathlib import Path

from stats_engine import (
    BASELINE_METHODS,
    FAMILIES,
    FAMILY_LABEL,
    fmt_p,
    holm_bonferroni,
    pairwise_family,
    welch_ttest,
)

ROOT = Path(__file__).resolve().parents[1]


def emit_companion_table() -> str:
    """Wide table mirroring companion Table 4 (15 pairs x six columns)."""
    pair_order = [
        ("PiSSA", "DoRA"),
        ("PiSSA", "LoRA"),
        ("PiSSA", "AdaLoRA"),
        ("PiSSA", "LoftQ"),
        ("PiSSA", "QLoRA"),
        ("DoRA", "LoRA"),
        ("DoRA", "AdaLoRA"),
        ("DoRA", "LoftQ"),
        ("DoRA", "QLoRA"),
        ("LoRA", "AdaLoRA"),
        ("LoRA", "LoftQ"),
        ("LoRA", "QLoRA"),
        ("AdaLoRA", "LoftQ"),
        ("AdaLoRA", "QLoRA"),
        ("LoftQ", "QLoRA"),
    ]
    keys = [
        "qwen15_gsm8k",
        "qwen15_math",
        "qwen7_gsm8k",
        "qwen7_math",
        "llama8_gsm8k",
        "llama8_math",
    ]
    fam_results: dict[str, dict[tuple[str, str], tuple[float, float]]] = {}
    for key in keys:
        rows = pairwise_family(FAMILIES[key], BASELINE_METHODS)
        lookup: dict[frozenset[str], float] = {}
        for a, b, _delta_ab, _p, ph in rows:
            lookup[frozenset((a, b))] = ph
        fam_results[key] = {}
        for left, right in pair_order:
            m_l, _ = FAMILIES[key][left]
            m_r, _ = FAMILIES[key][right]
            fam_results[key][(left, right)] = (m_l - m_r, lookup[frozenset((left, right))])

    lines = [
        r"\begin{table*}[t]",
        r"  \centering",
        r"  \caption{Replication of companion Table~4: baseline-only method pairs with Welch $t$-tests and Holm--Bonferroni correction within 15 tests per column~\citep{malpani2025peftmatrix}. $\Delta$ is the first named method minus the second.}",
        r"  \label{tab:companion-replication}",
        r"  \scriptsize",
        r"  \setlength{\tabcolsep}{3pt}",
        r"  \begin{tabular}{@{}lcccccc@{}}",
        r"    \toprule",
        r"    & \multicolumn{2}{c}{1.5B GSM8K} & \multicolumn{2}{c}{1.5B MATH} & \multicolumn{2}{c}{7B GSM8K} \\",
        r"    Comparison & $\Delta$ & $p_{\mathrm{Holm}}$ & $\Delta$ & $p_{\mathrm{Holm}}$ & $\Delta$ & $p_{\mathrm{Holm}}$ \\",
        r"    \midrule",
    ]
    cols_first = ["qwen15_gsm8k", "qwen15_math", "qwen7_gsm8k"]
    for left, right in pair_order:
        label = f"{left} $-$ {right}"
        cells = [label]
        for key in cols_first:
            d, ph = fam_results[key][(left, right)]
            cells.append(f"{d:+.2f}")
            cells.append(fmt_p(ph))
        lines.append("    " + " & ".join(cells) + r" \\")
    lines.extend(
        [
            r"    \midrule",
            r"    & \multicolumn{2}{c}{7B MATH} & \multicolumn{2}{c}{8B GSM8K} & \multicolumn{2}{c}{8B MATH} \\",
            r"    Comparison & $\Delta$ & $p_{\mathrm{Holm}}$ & $\Delta$ & $p_{\mathrm{Holm}}$ & $\Delta$ & $p_{\mathrm{Holm}}$ \\",
            r"    \midrule",
        ]
    )
    cols_second = ["qwen7_math", "llama8_gsm8k", "llama8_math"]
    for left, right in pair_order:
        label = f"{left} $-$ {right}"
        cells = [label]
        for key in cols_second:
            d, ph = fam_results[key][(left, right)]
            cells.append(f"{d:+.2f}")
            cells.append(fmt_p(ph))
        lines.append("    " + " & ".join(cells) + r" \\")
    lines.extend([r"    \bottomrule", r"  \end{tabular}", r"\end{table*}"])
    return "\n".join(lines)


def emit_pidora_table() -> str:
    rows_tex: list[str] = []
    for key, label in FAMILY_LABEL.items():
        methods = FAMILIES[key]
        bases = list(BASELINE_METHODS)
        ps = []
        deltas = []
        for b in bases:
            m_p, s_p = methods["PiDoRA"]
            m_b, s_b = methods[b]
            _, _, p = welch_ttest(m_p, s_p, m_b, s_b)
            ps.append(p)
            deltas.append(m_p - m_b)
        ph = holm_bonferroni(ps)
        for b, d, p_corr in zip(bases, deltas, ph):
            rows_tex.append(f"    {label} & PiDoRA vs {b} & {d:+.2f} & {fmt_p(p_corr)} \\\\")
    body = "\n".join(rows_tex)
    return f"""\\begin{{table*}}[t]
  \\centering
  \\caption{{PiDoRA versus each baseline: Welch $t$ with Holm--Bonferroni correction within the six-test family per column (one family per model--benchmark cell). Same seed means as Table~\\ref{{tab:main}}.}}
  \\label{{tab:holm-pidora}}
  \\footnotesize
  \\begin{{tabular}}{{@{{}}llcc@{{}}}}
    \\toprule
    Model / benchmark & Comparison & $\\Delta$ (pts) & $p_{{\\mathrm{{Holm}}}}$ \\\\
    \\midrule
{body}
    \\bottomrule
  \\end{{tabular}}
\\end{{table*}}
"""


def main() -> None:
    out_dir = ROOT / "outputs" / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "appendix_companion_table.tex").write_text(
        emit_companion_table(), encoding="utf-8"
    )
    (out_dir / "appendix_holm_table.tex").write_text(
        emit_pidora_table(), encoding="utf-8"
    )
    print(f"Wrote appendix_companion_table.tex and appendix_holm_table.tex to {out_dir}")


if __name__ == "__main__":
    main()