"""Token alpha for Qwen3 / Qwen3.5 (and Mixtral) on an lm-eval task set.

Keeps the top-k normalisation and zeroes the gate weights outside the top-r
experts. For Gemma4 use run_gemma4_token_alpha.py; for translation,
run_translation.py --zero.

Saves results/{task_set}/{model}_token_r{r}.json
"""
import argparse
import json
import logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import lm_eval
from lm_eval.models.huggingface import HFLM

from experiment_config import hf_name, router_cls, task_set, task_set_names, result_name, REPO

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


class ZeroExpertHook:
    def __init__(self, keep_top):
        self.keep_top = keep_top

    def __call__(self, module, input, output):
        router_logits, router_scores, router_indices = output
        if router_scores.shape[1] > self.keep_top:
            router_scores = router_scores.clone()
            router_scores[:, self.keep_top:] = 0.0
        return router_logits, router_scores, router_indices


def register_zero_hooks(model, keep_top, router_cls):
    hooks = []
    for _, module in model.named_modules():
        if type(module).__name__ == router_cls:
            h = module.register_forward_hook(ZeroExpertHook(keep_top))
            hooks.append(h)
    log.info(f"Registered {len(hooks)} zeroing hooks ({router_cls})")
    return hooks


MODEL_KEYS = ["qwen3", "qwen35", "mixtral"]  # names / router classes: configs/experiments.json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODEL_KEYS)
    parser.add_argument("--task_set", required=True, choices=task_set_names())
    parser.add_argument("--k_values", default="2,3,4,5,6,7")
    args = parser.parse_args()

    model_name, router = hf_name(args.model), router_cls(args.model)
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
        log.info(f"Running token alpha r={k} for {args.task_set}...")
        hooks = register_zero_hooks(model, k, router)
        try:
            lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=4)
            results = lm_eval.simple_evaluate(
                model=lm, tasks=tasks, batch_size=4, num_fewshot=num_fewshot
            )
        finally:
            for h in hooks:
                h.remove()

        out = results["results"]
        out_path = out_dir / f"{result_name(args.model, 'token', k)}.json"
        with open(out_path, "w") as f:
            json.dump(out, f, indent=2, default=str)
        log.info(f"Saved {out_path}")


if __name__ == "__main__":
    main()
