#!/usr/bin/env bash
# Appendix: Mixtral-8x7B (top-2 of 8, l1 renormalisation) on Belebele English.
# -> results/belebele_eng/mixtral_topk_r{2,1}.json, mixtral_token_r1.json
#    results/norms_appendix/mixtral.json
source "$(dirname "$0")/../common.sh"
for K in 2 1; do   # top-k reduction
    lmeval_topk mixtral belebele_eng "${K}"
done
# token alpha at r=1
${PYTHON} eval/run_token_alpha.py --model mixtral --task_set belebele_eng --k_values 1
# MoE/residual norm ratio (first 10 English devtest sentences)
norm_analysis mixtral results/norms_appendix \
    --lang_subset eng_Latn --dataset_split "devtest[:10]" --sample_rate 0
