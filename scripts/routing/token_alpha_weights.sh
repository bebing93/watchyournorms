#!/usr/bin/env bash
# Token-alpha statistics: token-alpha forward pass on the same 10-sentence /
# 100-language validation set; stores the per-token kept weight
# sum_{S_r} w / sum_{S_k} w, whose median is reported as token alpha (Table 3).
#   usage: scripts/routing/token_alpha_weights.sh {qwen3|qwen35|gemma4}
# -> results/token_alpha_weights/{model}_per_token.parquet
source "$(dirname "$0")/../common.sh"
norm_analysis "$1" results/token_alpha_weights \
    --lang_subset all --dataset_split "devtest[:10]" --sample_rate 1.0 --method token
