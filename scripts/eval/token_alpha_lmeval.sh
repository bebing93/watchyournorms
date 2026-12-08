#!/usr/bin/env bash
# Token alpha: keep the training-time top-k l1 normalisation and zero the gate
# weights of experts outside the top-r set (equivalent to rescaling the top-r
# output by sum_{S_r} w / sum_{S_k} w).
# Gemma4: that factor is applied per token *after* post_feedforward_layernorm_2,
# since zeroing alone would be undone by the RMSNorm.
#   usage: scripts/eval/token_alpha_lmeval.sh {qwen3|qwen35|gemma4} {belebele|mmlu|xcopa_xstory}
# -> results/{task_set}/{model}_token_r{r}.json   (r = 2..7)
source "$(dirname "$0")/../common.sh"
KEY=$1; TASK_SET=$2
if [ "${KEY}" = gemma4 ]; then
    ${PYTHON} eval/run_gemma4_token_alpha.py --task_set "${TASK_SET}" --k_values 2,3,4,5,6,7
else
    ${PYTHON} eval/run_token_alpha.py --model "${KEY}" --task_set "${TASK_SET}" --k_values 2,3,4,5,6,7
fi
