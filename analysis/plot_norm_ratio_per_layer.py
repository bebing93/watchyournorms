#!/usr/bin/env python3
"""Per-layer MoE-norm / Residual-norm ratio, mean across languages.
Three single plots (Qwen3, Qwen3.5, Gemma4) each at 1/3 textwidth.
Two curves per plot: r=k=8 reference and top-k reduction to r=4."""
import json
from pathlib import Path
import numpy as np
from retention_helpers import set_size, LINE_WIDTH_PT, apply_paper_style, save_paper_fig
apply_paper_style()
import matplotlib.pyplot as plt
from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG, NORMS  # noqa: F401

CLEAN = RESULTS

# Okabe-Ito model colors, matching the retention/leading plots.
MODELS = [
    {"name": "Qwen3-30B-A3B",   "fkey": "qwen3",   "color": "#D55E00",
     "moe_field": "moe_raw", "out": "moe_over_residual_k4_mean_renorm_only_qwen3.png"},
    {"name": "Qwen3.5-35B-A3B", "fkey": "qwen35", "color": "#0072B2",
     "moe_field": "moe_raw", "out": "moe_over_residual_k4_mean_renorm_only_qwen35.png"},
    {"name": "Gemma4-26B-A4B",  "fkey": "gemma4", "color": "#009E73",
     "moe_field": "moe_raw", "out": "moe_over_residual_k4_mean_renorm_only_gemma4.png"},
]


def load(fkey):
    p = NORMS / f"{fkey}.json"
    if not p.exists():
        return None
    return json.load(open(p))


def per_layer_ratios(data, moe_field, k_key):
    """Per-language MoE/Residual ratio per layer, then mean over langs.
    Matches the cosine and MoE/Res tier tables (mean-of-per-lang-ratios,
    rather than ratio-of-tier-means)."""
    layer_ref_ratios = {}  # layer -> [per-lang ratios at k=8]
    layer_k_ratios = {}    # layer -> [per-lang ratios at k=k_key]
    for ld in data:
        moe_pl = ld["metrics"].get(k_key, {}).get(moe_field, {}).get("per_layer", {})
        res_pl = ld["metrics"].get(k_key, {}).get("after_residual", {}).get("per_layer", {})
        if not moe_pl or not res_pl:
            continue
        for li, m in moe_pl.items():
            r = res_pl.get(li)
            if r is None:
                continue
            li_int = int(li)
            m_ref = m["ref_norm"]; r_ref = r["ref_norm"]
            if r_ref > 0:
                layer_ref_ratios.setdefault(li_int, []).append(m_ref / r_ref)
            m_k = m["ref_norm"] * m["norm_ratio"]
            r_k = r["ref_norm"] * r["norm_ratio"]
            if r_k > 0:
                layer_k_ratios.setdefault(li_int, []).append(m_k / r_k)
    if not layer_ref_ratios:
        return None
    layers = sorted(layer_ref_ratios)
    ref_ratio = [float(np.mean(layer_ref_ratios[l])) for l in layers]
    k_ratio = [float(np.mean(layer_k_ratios[l])) for l in layers]
    return layers, ref_ratio, k_ratio


def main():
    for m in MODELS:
        d = load(m["fkey"])
        out = per_layer_ratios(d, m["moe_field"], "k4")
        if not out:
            continue
        layers, ref_ratio, topk_ratio = out

        is_qwen3 = m["fkey"] == "qwen3"
        is_qwen35 = m["fkey"] == "qwen35"
        is_gemma4 = m["fkey"] == "gemma4"
        fig, ax = plt.subplots(figsize=set_size(LINE_WIDTH_PT, fraction=0.5))
        ax.plot(layers, ref_ratio, "-", color="black", linewidth=1.0, label=r"$r{=}k{=}8$")
        ax.plot(layers, topk_ratio, "-", color="#D55E00", linewidth=1.0, label=r"$r{=}4$")
        ax.set_xlabel("Layer")
        if is_gemma4:
            ax.set_yticks([0.05, 0.10, 0.15])
        if is_qwen3 or is_qwen35 or is_gemma4:
            ax.set_ylabel("MoE / Res Norm")
        if is_qwen3 or is_gemma4:
            ax.legend(loc="upper right")
        elif is_qwen35:
            ax.legend(loc="upper left")
        plt.subplots_adjust(bottom=0.18, top=0.97, left=0.15, right=0.97)
        save_paper_fig(fig, Path(m["out"]).stem)
        plt.close(fig)


if __name__ == "__main__":
    main()
