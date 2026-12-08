#!/usr/bin/env bash
# Optional: cosines of the token-alpha forward pass (and small extra rescalings,
# "token" grid in configs/experiments.json) on the validation set -- used to
# compare median cosines of global vs. token alpha (analysis/alpha_median_cosines.py).
# Not needed for any table or figure.
#   usage: scripts/routing/token_alpha_grid.sh {qwen3|qwen35}
# -> results/token_alpha_grid/alpha_{a}/{model}.json (+ _per_token.parquet)
source "$(dirname "$0")/../common.sh"
run_alpha_grid "$1" token results/token_alpha_grid --moe_scale \
    --lang_subset all --dataset_split "devtest[:10]" --sample_rate 1.0 --method token
