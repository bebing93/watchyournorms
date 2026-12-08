#!/usr/bin/env python3
"""Single plot: Qwen3.5 T5-T1 retention gap vs k — Standard vs Token α.
Aggregation matches main_table.py."""
from pathlib import Path
from retention_helpers import (per_lang_retention, tier_mean, set_size,
                               LINE_WIDTH_PT, apply_paper_style, save_paper_fig)
apply_paper_style()
import matplotlib.pyplot as plt


KS = [2, 3, 4, 5, 6, 7]


def main():
    fig, ax = plt.subplots(figsize=set_size(LINE_WIDTH_PT, fraction=0.25, ratio=1.0))
    ks_full, ren_gap, zer_gap = [], [], []
    for k in KS:
        ren = per_lang_retention("qwen35", "topk", k, tasks=["belebele", "translation"])
        zer = per_lang_retention("qwen35", "token", k, tasks=["belebele", "translation"])
        r5 = tier_mean(ren, 5); r1 = tier_mean(ren, 1)
        z5 = tier_mean(zer, 5); z1 = tier_mean(zer, 1)
        if all(v is not None for v in [r5, r1, z5, z1]):
            ks_full.append(k)
            ren_gap.append(r5 - r1)
            zer_gap.append(z5 - z1)
    ks_full.append(8)
    ren_gap.append(0.0)
    zer_gap.append(0.0)

    ax.plot(ks_full, ren_gap, "o-", color="#D55E00", label="Standard")
    ax.plot(ks_full, zer_gap, "s-", color="#0072B2", label=r"Token $\alpha$")
    ax.set_xticks([8, 6, 4, 2])
    ax.set_xlim(8.3, 1.7)
    ax.set_xlabel("No. of ret. experts")
    ax.set_ylabel("T5-T1 ret. gap (pp)")
    plt.subplots_adjust(bottom=0.18, top=0.97, left=0.24, right=0.97)
    save_paper_fig(fig, "qwen35_t5t1_gap")


if __name__ == "__main__":
    main()
