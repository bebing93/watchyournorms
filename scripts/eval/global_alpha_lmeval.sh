#!/usr/bin/env bash
# Global alpha: top-k reduction + a single grid-searched rescaling scalar
# (values in configs/experiments.json).
#   usage: scripts/eval/global_alpha_lmeval.sh {qwen3|qwen35|gemma4} {belebele|mmlu|xcopa_xstory}
# -> results/{task_set}/{model}_global_r{r}_alpha{a}.json
#    qwen3, qwen35: r = 2..7; gemma4: r = 2..5 (alpha = 1.00 at r = 6, 7, i.e. top-k reduction)
source "$(dirname "$0")/../common.sh"
KEY=$1; TASK_SET=$2
case "${KEY}" in
    qwen3|qwen35) ${PYTHON} eval/run_global_alpha.py --model "${KEY}" --task_set "${TASK_SET}" --k_values 2,3,4,5,6,7 ;;
    gemma4)       ${PYTHON} eval/run_gemma4_global_alpha.py --task_set "${TASK_SET}" --k_values 2,3,4,5 ;;
    *) echo "global alpha is defined for qwen3|qwen35|gemma4" >&2; exit 1 ;;
esac
