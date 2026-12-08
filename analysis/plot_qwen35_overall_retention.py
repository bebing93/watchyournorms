#!/usr/bin/env python3
"""Single plot: Qwen3.5 overall mean retention vs k — Standard vs Token α.
Aggregation matches main_table.py (5 tasks including translation in retention only)."""
from pathlib import Path
from retention_helpers import (per_lang_retention, tier_mean, set_size,
                               LINE_WIDTH_PT, apply_paper_style, save_paper_fig)
apply_paper_style()
import matplotlib.pyplot as plt


KS = [2, 3, 4, 5, 6, 7]


def main():
    fig, ax = plt.subplots(figsize=set_size(LINE_WIDTH_PT, fraction=0.25, ratio=1.0))
    ks_full, ren_y, zer_y = [], [], []
    for k in KS:
        ren = per_lang_retention("qwen35", "topk", k)
        zer = per_lang_retention("qwen35", "token", k)
        ks_full.append(k)
        ren_y.append(tier_mean(ren))
        zer_y.append(tier_mean(zer))
    ks_full.append(8)
    ren_y.append(100.0)
    zer_y.append(100.0)

    ax.plot(ks_full, ren_y, "o-", color="#D55E00", label="Standard")
    ax.plot(ks_full, zer_y, "s-", color="#0072B2", label=r"Token $\alpha$")
    ax.set_xticks([8, 6, 4, 2])
    ax.set_xlim(8.3, 1.7)
    ax.set_xlabel("No. of ret. experts")
    ax.set_ylabel("Mean perf. ret. (%)")
    ax.legend(loc="lower left")
    plt.subplots_adjust(bottom=0.18, top=0.97, left=0.24, right=0.97)
    save_paper_fig(fig, "qwen35_overall_retention")


if __name__ == "__main__":
    main()
