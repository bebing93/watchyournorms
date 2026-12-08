#!/usr/bin/env python3
"""Table 3: global alpha (grid-searched scalar) and token alpha (median
per-token kept weight) for Qwen3, Qwen3.5 and Gemma4 at r = 7..2.

Computed from results/global_alpha_grid and results/token_alpha_weights
(median per-token cosine after the residual addition, all 100 languages).
"""
from pathlib import Path
from paths import TABLE_DIR, TEXT_DIR

OUT_TXT = TEXT_DIR / "alpha_values_table.txt"

KS = [7, 6, 5, 4, 3, 2]

# Global alpha: grid-searched scalar maximising the median per-token cosine
#   (after_residual, all 100 validation languages) -- see alpha_selection.py.
#   Qwen3/Qwen3.5 apply it as moe_scale on routed experts; Gemma4 as
#   post_norm_scale at the post-FFN RMSNorm output.
# Token alpha: median per-token kept_weight_sum (top-r mass / top-k mass) under
#   the token-alpha forward pass (results/token_alpha_weights).
from alpha_selection import MODELS as _CW_MODELS, global_alpha_opt, kept_weight_stats

GLOBAL_ALPHA, TOKEN_ALPHA = {}, {}
for _name, _fkey, _base, _ in _CW_MODELS:
    GLOBAL_ALPHA[_name], TOKEN_ALPHA[_name] = {}, {}
    for _k in KS:
        _a, _ = global_alpha_opt(_base, _fkey, _k)
        _kw = kept_weight_stats(_fkey, _k)
        GLOBAL_ALPHA[_name][_k] = float(_a) if _a is not None else float("nan")
        TOKEN_ALPHA[_name][_k] = _kw["median"] if _kw else float("nan")

MODELS = ["Qwen3", "Qwen3.5", "Gemma4"]
MODEL_LABELS = {
    "Qwen3":   r"\textbf{Qwen3-30B-A3B}",
    "Qwen3.5": r"\textbf{Qwen3.5-35B-A3B}",
    "Gemma4":  r"\textbf{Gemma4-26B-A4B}",
}


def render_latex():
    lines = []
    e = lines.append
    e(r"\begin{table}[t]")
    e(r"\centering")
    e(r"\small")
    e(r"\begin{tabular}{l rr rr rr}")
    e(r"\toprule")
    e(" & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{MODEL_LABELS[m]}}}" for m in MODELS) + r" \\")
    cmid = " ".join(rf"\cmidrule(lr){{{2*i}-{2*i+1}}}" for i in range(1, len(MODELS)+1))
    e(cmid)
    e(r"\textbf{k} & " + " & ".join(
        [r"Global $\alpha$ & Token $\alpha$"] * len(MODELS)) + r" \\")
    e(r"\midrule")
    for k in KS:
        cells = [str(k)]
        for m in MODELS:
            cells.append(f"{GLOBAL_ALPHA[m][k]:.2f}")
            cells.append(f"{TOKEN_ALPHA[m][k]:.3f}")
        e(" & ".join(cells) + r" \\")
    e(r"\bottomrule")
    e(r"\end{tabular}")
    e(r"\caption{$\alpha$ values used per $k$. "
      r"Global $\alpha$: grid value with the highest median per-token cosine at "
      r"\texttt{after\_residual}, all 100 languages). "
      r"Qwen3/Qwen3.5 apply it as \texttt{moe\_scale} on routed experts; "
      r"Gemma4 as \texttt{post\_norm\_scale} at the post-FFN RMSNorm. "
      r"Token $\alpha$: median per-token kept weight under the token-$\alpha$ "
      r"forward (the natural per-token operating point).}")
    e(r"\label{tab:alpha_values}")
    e(r"\end{table}")
    return "\n".join(lines)


def render_plain():
    lines = []
    header = "  k | " + " | ".join(f"{m:>22}" for m in MODELS)
    lines.append(header)
    sub = "    | " + " | ".join(f"{'Global α   Token α':>22}" for _ in MODELS)
    lines.append(sub)
    for k in KS:
        cells = []
        for m in MODELS:
            cells.append(f"{GLOBAL_ALPHA[m][k]:>7.2f}   {TOKEN_ALPHA[m][k]:>7.3f}")
        lines.append(f"  {k} | " + " | ".join(cells))
    return "\n".join(lines)


def main():
    plain = render_plain()
    latex = render_latex()
    text = plain + "\n\n=== LaTeX ===\n" + latex + "\n"
    print(text)
    OUT_TXT.write_text(text)
    (TABLE_DIR / "alpha_values_table.tex").write_text(latex + "\n")
    print(f"\nWrote {OUT_TXT}")


if __name__ == "__main__":
    main()
