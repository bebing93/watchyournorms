#!/usr/bin/env bash
# Norm and direction analysis on the full Flores+ devtest (100 languages):
# per-(language, layer) cosine between the top-8 and top-r MoE outputs and
# MoE-to-residual norm ratios (Table 2, Fig. 4 and the norm-overshoot appendix).
#   usage: scripts/routing/norms.sh {qwen3|qwen35|gemma4}
# -> results/norms/{model}.json (+ a 10% per-token parquet sample)
source "$(dirname "$0")/../common.sh"
norm_analysis "$1" results/norms
