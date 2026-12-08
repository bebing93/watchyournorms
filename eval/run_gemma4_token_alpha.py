"""Gemma4 token alpha on lm-eval task sets (Belebele / MMLU / XCOPA+XStory).

Zeroes the gate weights outside the top-r set and multiplies the output of
post_feedforward_layernorm_2 by the per-token factor sum_{S_r} w / sum_{S_k} w
(see gemma4_token_alpha.py). The paper reports Gemma4 token alpha on Belebele.

-> results/{task_set}/gemma4_token_r{r}.json
"""
import argparse
import json
import logging

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import lm_eval
from lm_eval.models.huggingface import HFLM

from experiment_config import hf_name, task_set, task_set_names, result_name, REPO
from gemma4_token_alpha import register_gemma4_token_alpha

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_set", required=True, choices=task_set_names())
    parser.add_argument("--k_values", default="2,3,4,5,6,7")
    parser.add_argument("--batch_size", type=int, default=4)
    args = parser.parse_args()

    model_name = hf_name("gemma4")
    tasks, num_fewshot = task_set(args.task_set)

    log.info(f"Loading {model_name}...")
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    out_dir = REPO / "results" / args.task_set
    out_dir.mkdir(parents=True, exist_ok=True)

    for k in [int(x) for x in args.k_values.split(",")]:
        log.info(f"Running Gemma4 token alpha r={k} for {args.task_set}...")
        hooks = register_gemma4_token_alpha(model, k)
        try:
            lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=args.batch_size)
            results = lm_eval.simple_evaluate(
                model=lm, tasks=tasks, batch_size=args.batch_size, num_fewshot=num_fewshot
            )
        finally:
            for h in hooks:
                h.remove()

        out_path = out_dir / f"{result_name('gemma4', 'token', k)}.json"
        with open(out_path, "w") as f:
            json.dump(results["results"], f, indent=2, default=str)
        log.info(f"Saved {out_path}")


if __name__ == "__main__":
    main()
