#!/usr/bin/env bash
# Appendix: GPT-OSS-20B (softmax over the top-4 logits) on generative Belebele English
# (tasks/belebele_generative, letter-extract exact match), BF16 checkpoint.
# -> results/belebele_eng/gptoss_{topk,token}_r{r}.json
#    results/norms_appendix/gptoss.json
source "$(dirname "$0")/../common.sh"
MODEL=$(model_name gptoss)
mkdir -p results/belebele_eng results/raw/belebele_eng
run() {  # method r
    RAW=results/raw/belebele_eng/gptoss_$1_r$2
    ${PYTHON} -u eval/run_gptoss_belebele.py --model_name "${MODEL}" \
        --method "$1" --top_k "$2" --output_dir "${RAW}"
    cp "${RAW}/results.json" "results/belebele_eng/$(result_name gptoss "$1" "$2").json"
}
for K in 4 3 2 1; do run topk  ${K}; done   # top-k reduction
for K in 3 2 1;   do run token ${K}; done   # token alpha
# MoE/residual norm ratio (first 10 English devtest sentences)
norm_analysis gptoss results/norms_appendix \
    --lang_subset eng_Latn --dataset_split "devtest[:10]" --sample_rate 0
