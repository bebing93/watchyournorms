#!/usr/bin/env python3
"""Best alpha per r (median per-token cosine after the residual addition) on the
global-alpha grid (Qwen3, Qwen3.5, Gemma4) and on the token-alpha grid (Qwen3,
Qwen3.5), with the achieved median cosine. Outputs text, CSV and LaTeX.
"""
import pandas as pd
from pathlib import Path
from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG, GLOBAL_ALPHA_GRID, TOKEN_ALPHA_GRID, alpha_dirs  # noqa: F401


KS = [2, 3, 4, 5, 6, 7]


def median_opt(base_dir, fkey, k, point="after_residual"):
    best, best_v = None, -1e9
    for a, p in alpha_dirs(base_dir, fkey).items():
        df = pd.read_parquet(p, columns=["point", "k", "cosine"])
        df = df[(df["point"] == point) & (df["k"] == k)]
        if len(df) == 0:
            continue
        v = df["cosine"].median()
        if v > best_v:
            best_v = v
            best = a
    return best, best_v


def main():
    out_path = TEXT_DIR / "alpha_median_cosines.txt"
    lines = []

    def emit(s=""):
        print(s, flush=True)
        lines.append(s)

    emit("Best α per r (median per-token cosine, after_residual)")
    emit("Intervention: Qwen3/Qwen3.5 use moe_scale (routed-only); Gemma4 uses post_norm_scale.\n")

    rows = {}  # k -> {model: (alpha, cos)}
    for k in KS:
        rows[k] = {}
        for name, key in (("Qwen3", "qwen3"), ("Qwen3.5", "qwen35")):
            rows[k][f"{name} global"] = median_opt(GLOBAL_ALPHA_GRID, key, k)
            rows[k][f"{name} token"] = median_opt(TOKEN_ALPHA_GRID, key, k)
        a, v = median_opt(GLOBAL_ALPHA_GRID, "gemma4", k)
        rows[k]["Gemma4 global"] = (a, v)

    # Text table
    emit("=== Per-r best α / median cos ===")
    cols = ["Qwen3 global", "Qwen3 token", "Qwen3.5 global", "Qwen3.5 token", "Gemma4 global"]
    emit("  k | " + " | ".join(f"{c:>18}" for c in cols))
    for k in KS:
        s = f"  {k} |"
        for c in cols:
            a, v = rows[k].get(c, (None, None))
            s += f"  {str(a):>5} / {v:.4f}    " if a else "   --- / ------    "
        emit(s)

    # CSV
    emit("\n=== CSV ===")
    emit("k," + ",".join(f"{c} α,{c} cos" for c in cols))
    for k in KS:
        cells = [str(k)]
        for c in cols:
            a, v = rows[k].get(c, (None, None))
            cells.append(a if a else "")
            cells.append(f"{v:.4f}" if v is not None else "")
        emit(",".join(cells))

    # LaTeX
    emit("\n=== LaTeX ===")
    emit(r"\begin{table}[t]")
    emit(r"\centering")
    emit(r"\small")
    emit(r"\begin{tabular}{l" + "rr" * len(cols) + "}")
    emit(r"\toprule")
    emit(r"\textbf{k} & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{c}}}}}" for c in cols) + r" \\")
    emit(" & " + " & ".join(r"$\alpha$ & cos" for _ in cols) + r" \\")
    emit(r"\midrule")
    for k in KS:
        cells = []
        for c in cols:
            a, v = rows[k].get(c, (None, None))
            cells.append(a if a else "--")
            cells.append(f"{v:.3f}" if v is not None else "--")
        emit(rf"{k} & " + " & ".join(cells) + r" \\")
    emit(r"\bottomrule")
    emit(r"\end{tabular}")
    emit(r"\caption{Best $\alpha$ (median per-token cosine after the residual addition, all 100 languages) for global $\alpha$ (Qwen3, Qwen3.5, Gemma4) and for an additional scale on top of token $\alpha$ (Qwen3, Qwen3.5) at each $r$. Achieved median cosine reported alongside.}")
    emit(r"\label{tab:alpha_median_cosines}")
    emit(r"\end{table}")

    out_path.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
