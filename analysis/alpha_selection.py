#!/usr/bin/env python3
"""Final consolidated table:
  per (model, r): global α (grid value with the highest median per-token cosine
                  after the residual addition) + that median cosine, and the
                  mean/median/mode of the per-token kept weight under token α.

Outputs text + CSV + LaTeX to text/alpha_selection.txt.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG, GLOBAL_ALPHA_GRID, TOKEN_ALPHA_WEIGHTS, alpha_dirs  # noqa: F401


KS = [2, 3, 4, 5, 6, 7]

MODELS = [
    ("Qwen3",    "qwen3",   GLOBAL_ALPHA_GRID, "moe_scale"),
    ("Qwen3.5",  "qwen35", GLOBAL_ALPHA_GRID, "moe_scale"),
    ("Gemma4",   "gemma4", GLOBAL_ALPHA_GRID, "post_norm_scale"),
]


def global_alpha_opt(base_dir, fkey, k):
    best, best_v = None, -1e9
    for a, p in alpha_dirs(base_dir, fkey).items():
        df = pd.read_parquet(p, columns=["point", "k", "cosine"])
        df = df[(df["point"] == "after_residual") & (df["k"] == k)]
        if len(df) == 0:
            continue
        v = df["cosine"].median()
        if v > best_v:
            best_v = v
            best = a
    return best, best_v


def kept_weight_stats(fkey, k):
    p = TOKEN_ALPHA_WEIGHTS / f"{fkey}_per_token.parquet"
    if not p.exists():
        return None
    df = pd.read_parquet(p, columns=["point", "k", "kept_weight_sum"])
    df = df[(df["point"] == "moe_raw") & (df["k"] == k)]
    if len(df) == 0:
        return None
    vals = df["kept_weight_sum"]
    bins = np.arange(0, 1.01, 0.05)
    counts, edges = np.histogram(vals, bins=bins)
    mode_center = edges[counts.argmax()] + 0.025
    return {
        "mean": float(vals.mean()),
        "median": float(vals.median()),
        "mode": float(mode_center),
    }


def main():
    out_path = TEXT_DIR / "alpha_selection.txt"
    lines = []

    def emit(s=""):
        print(s, flush=True)
        lines.append(s)

    emit("Global α (median per-token cosine @ after_residual) and token-α kept weight")
    emit("Qwen3/Qwen3.5: moe_scale on routed-only sub-module.")
    emit("Gemma4: post_norm_scale at post_feedforward_layernorm_2.\n")

    rows = {}
    for m_name, fkey, grid_dir, _ in MODELS:
        rows[m_name] = {}
        for k in KS:
            a, v = global_alpha_opt(grid_dir, fkey, k)
            zr = kept_weight_stats(fkey, k)
            rows[m_name][k] = {"alpha": a, "cos": v, "kept": zr}

    # Text table
    emit("=== per-(model, r): global α / cos + token-α kept weight (mean / med / mode) ===")
    for m_name, _, _, intervention in MODELS:
        emit(f"\n--- {m_name} ({intervention}) ---")
        emit(f"  k  | α*  / med cos | kept mean / med / mode")
        for k in KS:
            r = rows[m_name][k]
            a, v = r["alpha"], r["cos"]
            kept = r["kept"]
            kw = f"{kept['mean']:.3f} / {kept['median']:.3f} / {kept['mode']:.3f}" if kept else "(no data)"
            print_a = f"{a}" if a else "  --"
            print_v = f"{v:.4f}" if v is not None else "  --  "
            emit(f"  {k}  |  {print_a} / {print_v}  |  {kw}")

    # CSV
    emit("\n=== CSV ===")
    emit("model,r,global_alpha,global_med_cos,kept_mean,kept_med,kept_mode")
    for m_name, _, _, _ in MODELS:
        for k in KS:
            r = rows[m_name][k]
            kept = r["kept"]
            kw = (f"{kept['mean']:.4f}", f"{kept['median']:.4f}", f"{kept['mode']:.4f}") if kept else ("","","")
            cos_str = f"{r['cos']:.4f}" if r['cos'] is not None else ""
            emit(f"{m_name},{k},{r['alpha'] or ''},{cos_str},{kw[0]},{kw[1]},{kw[2]}")

    # LaTeX
    emit("\n=== LaTeX ===")
    emit(r"\begin{table}[t]")
    emit(r"\centering")
    emit(r"\small")
    emit(r"\begin{tabular}{ll" + "rrrrr" + "}")
    emit(r"\toprule")
    emit(r"\textbf{Model} & \textbf{k} & \textbf{global $\alpha$} & \textbf{med cos} & \textbf{kept mean} & \textbf{kept med} & \textbf{kept mode} \\")
    emit(r"\midrule")
    for m_name, _, _, _ in MODELS:
        for k in KS:
            r = rows[m_name][k]
            a, v = r["alpha"], r["cos"]
            kept = r["kept"]
            cells = [
                m_name if k == KS[0] else "",
                str(k),
                a if a else "--",
                f"{v:.3f}" if v is not None else "--",
                f"{kept['mean']:.3f}" if kept else "--",
                f"{kept['median']:.3f}" if kept else "--",
                f"{kept['mode']:.3f}" if kept else "--",
            ]
            emit(" & ".join(cells) + r" \\")
        emit(r"\midrule")
    emit(r"\bottomrule")
    emit(r"\end{tabular}")
    emit(r"\caption{Global $\alpha$ (highest median per-token cosine after the residual addition, all 100 languages) and statistics of the per-token kept weight under token $\alpha$. Qwen3/Qwen3.5 scale the MoE output; Gemma4 scales after the post-MoE RMSNorm.}")
    emit(r"\label{tab:alpha_selection}")
    emit(r"\end{table}")

    out_path.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
