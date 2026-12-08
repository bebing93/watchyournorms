#!/usr/bin/env bash
# Global-alpha grid search: top-k reduction with the MoE contribution rescaled
# by each alpha of the "global" grid in configs/experiments.json, on the first
# 10 Flores+ devtest sentences of each of the 100 languages. The selected alpha
# maximises the median per-token cosine after the residual addition
# (analysis/alpha_values_table.py).
#   usage: scripts/routing/global_alpha_grid.sh {qwen3|qwen35|gemma4}
# -> results/global_alpha_grid/alpha_{a}/{model}.json (+ _per_token.parquet)
source "$(dirname "$0")/../common.sh"
KEY=$1
case "${KEY}" in
    qwen3|qwen35) FLAG=--moe_scale ;;
    gemma4)       FLAG=--post_norm_scale ;;
    *) echo "the global-alpha grid is defined for qwen3|qwen35|gemma4" >&2; exit 1 ;;
esac
run_alpha_grid "${KEY}" global results/global_alpha_grid "${FLAG}" \
    --lang_subset all --dataset_split "devtest[:10]" --sample_rate 1.0 --method topk
