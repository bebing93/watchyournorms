#!/usr/bin/env python3
"""Single figure: T5-T1 retention gap vs k for three models × methods.
  Qwen3 / Qwen3.5: Standard (top-k reduction), Global α, Token α.
  Gemma4: Standard + Global α only (post_norm_scale; α=1 not a meaningful Token α here).

Aggregation matches main_table.py: per-lang mean across 5 tasks, then per-tier mean.
Qwen3 restricted to 73 supported langs; Qwen3 k=2 omitted (T1 collapses near floor).
"""
from pathlib import Path
from retention_helpers import (set_size, LINE_WIDTH_PT, apply_paper_style,
                               save_paper_fig)
apply_paper_style()
import matplotlib.pyplot as plt
from plot_retention_interventions import (per_lang_retention, KS,
                                          QWEN3_SUPPORTED, CFG, NAME2FC)
import json, numpy as np
from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG  # noqa: F401

agg = TIER_AGG
FC2TIER = {NAME2FC.get(n): info["tier"]
           for n, info in agg["languages"].items() if NAME2FC.get(n)}


def tier_mean(per_lang, model, tier):
    vals = []
    for fc, r in per_lang.items():
        if model == "qwen3" and fc not in QWEN3_SUPPORTED:
            continue
        if FC2TIER.get(fc) != tier:
            continue
        vals.append(r)
    return float(np.mean(vals)) * 100 if vals else None


# Okabe-Ito palette
CONDS = [
    ("topk",  "Standard",                 "#D55E00"),
    ("global",  r"Global $\alpha$",         "#009E73"),
    ("token",  r"Token $\alpha$",          "#0072B2"),
]
MODELS_LS = [
    ("qwen3",  "Qwen3",   "--", "o",  ("topk", "global", "token"), {2}),
    ("qwen35", "Qwen3.5", "-",  "s",  ("topk", "global", "token"), set()),
]


def main():
    fig, ax = plt.subplots(figsize=set_size(LINE_WIDTH_PT, fraction=0.5))
    cond_handles, model_handles = {}, {}
    for model, mlabel, ls, marker, conds_allowed, skip_k in MODELS_LS:
        for cond, clabel, color in CONDS:
            if cond not in conds_allowed:
                continue
            ks_x, gap_y = [], []
            for k in KS:
                if k in skip_k:
                    continue
                pl = per_lang_retention(model, cond, k, tasks=["belebele", "translation"])
                r5 = tier_mean(pl, model, 5)
                r1 = tier_mean(pl, model, 1)
                if r5 is not None and r1 is not None:
                    ks_x.append(k); gap_y.append(r5 - r1)
            ks_x.append(8); gap_y.append(0.0)
            ax.plot(ks_x, gap_y, linestyle=ls, marker=marker,
                    color=color, markerfacecolor=color)
            cond_handles.setdefault(clabel,
                plt.Line2D([], [], color=color, linestyle="-"))
        model_handles.setdefault(mlabel,
            plt.Line2D([], [], color="black", linestyle=ls, marker=marker))

    ax.invert_xaxis()
    ax.set_xlabel(r"No. of ret. experts $r$")
    ax.set_ylabel("T5-T1 ret. gap (pp)")
    leg_models = ax.legend(model_handles.values(), model_handles.keys(),
                           loc="upper left", bbox_to_anchor=(0.0, 1.0),
                           handlelength=3.5)
    ax.add_artist(leg_models)
    ax.legend(cond_handles.values(), cond_handles.keys(),
              loc="upper left", bbox_to_anchor=(0.0, 0.78),
              handlelength=3.5)
    plt.subplots_adjust(bottom=0.15, top=0.97, left=0.12, right=0.97)
    save_paper_fig(fig, "t5t1_gap_three_methods")
    plt.close(fig)

    # Gemma4-only: Standard vs Global α (no Token α)
    fig, ax = plt.subplots(figsize=set_size(LINE_WIDTH_PT, fraction=0.5))
    for cond, clabel, color in CONDS:
        if cond == "token":
            continue
        ks_x, gap_y = [], []
        for k in KS:
            pl = per_lang_retention("gemma4", cond, k)
            r5 = tier_mean(pl, "gemma4", 5)
            r1 = tier_mean(pl, "gemma4", 1)
            if r5 is not None and r1 is not None:
                ks_x.append(k); gap_y.append(r5 - r1)
        ks_x.append(8); gap_y.append(0.0)
        ax.plot(ks_x, gap_y, marker="^", linestyle="-", color=color, label=clabel)
    ax.invert_xaxis()
    ax.set_xlabel(r"No. of ret. experts $r$")
    ax.set_ylabel("T5-T1 ret. gap (pp)")
    ax.legend(loc="upper left", handlelength=3.5)
    plt.subplots_adjust(bottom=0.15, top=0.97, left=0.13, right=0.97)
    save_paper_fig(fig, "t5t1_gap_gemma4")
    plt.close(fig)


if __name__ == "__main__":
    main()
