#!/usr/bin/env python3
"""Global-alpha grid for Gemma4 (post_norm_scale) at all measurement points.
Source: results/global_alpha_grid/alpha_{a}/gemma4_per_token.parquet.
"""
from pathlib import Path
import pandas as pd
from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG, GLOBAL_ALPHA_GRID, alpha_dirs  # noqa: F401

SRC = GLOBAL_ALPHA_GRID

KS = [2, 3, 4, 5, 6, 7]
POINTS = ["moe_raw", "moe_normed", "combined", "after_residual"]
FKEY = "gemma4"


def cos_stats(k, point):
    out = {}
    for a, p in alpha_dirs(SRC, FKEY).items():
        df = pd.read_parquet(p, columns=["point", "k", "cosine"])
        df = df[(df["point"] == point) & (df["k"] == k)]
        if len(df) == 0:
            continue
        c = df["cosine"]
        out[a] = {
            "mean": c.mean(),
            "median": c.median(),
            "p10": c.quantile(0.10),
            "p90": c.quantile(0.90),
            "std": c.std(),
        }
    return out


def main():
    out_path = TEXT_DIR / "gemma4_global_alpha_points.txt"
    lines = []

    def emit(s=""):
        print(s, flush=True)
        lines.append(s)

    emit("Gemma4 global α — median cosine per grid value across measurement points")
    for point in POINTS:
        emit(f"\n=== Gemma4 @ {point} ===")
        emit(f"  k | mean-opt / cos | med-opt / cos | p10-opt / cos | p90-opt / cos | mstd-opt / cos")
        for k in KS:
            R = cos_stats(k, point)
            if not R:
                continue
            mn = max(R, key=lambda a: R[a]["mean"])
            md = max(R, key=lambda a: R[a]["median"])
            p10 = max(R, key=lambda a: R[a]["p10"])
            p90 = max(R, key=lambda a: R[a]["p90"])
            ms = min(R, key=lambda a: R[a]["std"])
            emit(f"  {k} |  {mn} / {R[mn]['mean']:.4f} |  {md} / {R[md]['median']:.4f} |  {p10} / {R[p10]['p10']:.4f} |  {p90} / {R[p90]['p90']:.4f} |  {ms} / {R[ms]['std']:.4f}")

    out_path.write_text("\n".join(lines) + "\n")
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
