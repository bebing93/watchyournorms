#!/usr/bin/env bash
# Appendix: OLMoE-1B-7B (no renormalisation) on Belebele English.
# -> results/belebele_eng/olmoe_topk_r{r}.json              top-k reduction, r = 8..2
#    results/global_alpha_grid/alpha_{a}/olmoe.json          alpha grid >= 1 (first 200 English devtest sentences)
#    results/belebele_eng/olmoe_global_r{r}_alpha{a}.json    global alpha (r = 2..5; alpha = 1.00 at r = 6, 7)
source "$(dirname "$0")/../common.sh"
for K in ${KS_ALL}; do
    lmeval_topk olmoe belebele_eng "${K}"
done
# Olmoe undershoots instead of overshooting, so the grid is restricted to alpha >= 1.
run_alpha_grid olmoe olmoe results/global_alpha_grid --moe_scale \
    --lang_subset eng_Latn --dataset_split "devtest[:200]" --sample_rate 1.0 --method topk
# Global-alpha evaluation (alphas in configs/experiments.json; re-derived by
# analysis/appendix_models_tables.py from the grid above).
${PYTHON} eval/run_global_alpha.py --model olmoe --task_set belebele_eng --k_values 2,3,4,5
