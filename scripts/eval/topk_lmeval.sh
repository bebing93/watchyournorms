#!/usr/bin/env bash
# Top-k reduction (l1 renormalisation over the r retained experts),
# lm-eval tasks, r = 8 (reference) ... 2.
#   usage: scripts/eval/topk_lmeval.sh {qwen3|qwen35|gemma4} {belebele|mmlu|xcopa_xstory} [r ...]
# -> results/{task_set}/{model}_topk_r{r}.json
source "$(dirname "$0")/../common.sh"
KEY=$1; TASK_SET=$2; shift 2
for K in ${*:-${KS_ALL}}; do
    lmeval_topk "${KEY}" "${TASK_SET}" "${K}"
done
