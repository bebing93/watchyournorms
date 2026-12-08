#!/usr/bin/env bash
# Regenerate every table and figure of the paper from results/ (CPU only).
# Output: paper_out/{tables,plots,text}/   (override with WYN_OUT=..., and the
# results root with WYN_RESULTS=...).
source "$(dirname "$0")/common.sh"
cd analysis

run() { echo "=== $*"; ${PYTHON} "$@"; }

# Section 1 -- Introduction
run plot_qwen35_overall_retention.py      # Fig. 1 left (teaser)
run plot_qwen35_t5t1_gap.py               # Fig. 1 right (teaser)

# Section 4 -- Analysis
run main_table.py                         # Table 1 (tab:main)
run plot_retention_topk.py                # Fig. 2a/b, Fig. 3, App. Fig. (gap vs. active params)
run cosine_tier_table.py                  # Table 2 top (cosine r=8 vs r=4 per tier)
run norm_ratio_tier_table.py              # Table 2 bottom (MoE/residual norm ratio per tier)
run plot_norm_ratio_per_layer.py          # Fig. 4 + App. figures (per-layer overshoot)

# Section 5 -- Intervention
run plot_retention_interventions.py       # Fig. 5a/b
run alpha_values_table.py                 # Table 3 (global vs. token alpha)
run plot_gap_interventions.py             # Fig. 6 + App. Fig. (Gemma4 gap)

# Appendix
run norm_overshoot_table.py               # Norm-overshoot table
run gap_robustness_table.py               # Robustness of the multilingual gap (39 languages)
run appendix_models_tables.py             # Mixtral / GPT-OSS / Olmoe tables
run language_coverage_table.py            # Language coverage table
run per_model_table.py --tasks 5          # Per-tier/per-language retention, 5 tasks
run per_model_table.py --tasks bt         # ... Belebele + translation
run per_task_table.py                     # Per-task tables
