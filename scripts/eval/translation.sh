#!/usr/bin/env bash
# Flores+ x2en translation (200 sampled sentences/language, chrF) under one method.
#   usage: scripts/eval/translation.sh {qwen3|qwen35|gemma4} {topk|global|token}
# -> results/translation/{model}_topk_r{r}_x2en.jsonl              r = 8..2
#    results/translation/{model}_global_r{r}_alpha{a}_x2en.jsonl   r = 7..2 with alpha < 1
#    results/translation/{model}_token_r{r}_x2en.jsonl             r = 7..2
source "$(dirname "$0")/../common.sh"
KEY=$1; METHOD=$2
MODEL=$(model_name "${KEY}")
SAFE=${MODEL//\//-}
RAW="results/raw/translation/${KEY}_${METHOD}"
mkdir -p results/translation "${RAW}"

translate() {  # r [extra run_translation.py args...]
    local k=$1; shift
    ${PYTHON} eval/run_translation.py --model_name "${MODEL}" --top_k "${k}" \
        --direction x2en --max_sentences 200 --batch_size 4 --output_dir "${RAW}" "$@"
}
save() {  # raw-file r [alpha]
    cp "$1" "results/translation/$(result_name "${KEY}" "${METHOD}" "${@:2}")_x2en.jsonl"
}

case "${METHOD}" in
    topk)
        for K in ${KS_ALL}; do
            translate "${K}"
            save "${RAW}/${SAFE}_topk${K}_x2en.jsonl" "${K}"
        done ;;
    token)
        for K in 7 6 5 4 3 2; do
            if [ "${KEY}" = gemma4 ]; then
                translate "${K}" --zero --gemma4_token_alpha
                save "${RAW}/${SAFE}_topk${K}_token_x2en.jsonl" "${K}"
            else
                translate "${K}" --zero
                save "${RAW}/${SAFE}_topk${K}_token_x2en.jsonl" "${K}"
            fi
        done ;;
    global)
        case "${KEY}" in gemma4) FLAG=--post_norm_scale ;; *) FLAG=--moe_scale ;; esac
        for K in 7 6 5 4 3 2; do
            A=$(global_alpha "${KEY}" "${K}")
            [ "${A}" = "1.00" ] && continue   # identical to top-k reduction
            translate "${K}" "${FLAG}" "${A}"
            save "${RAW}/${SAFE}_topk${K}_alpha${A}_x2en.jsonl" "${K}" "${A}"
        done ;;
    *) echo "method must be topk|global|token" >&2; exit 1 ;;
esac
