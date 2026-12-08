"""Global alpha for Gemma4 on an lm-eval task set.

Top-k reduction to r experts, with the output of post_feedforward_layernorm_2
scaled by the global alpha for r from configs/experiments.json.

Saves results/{task_set}/gemma4_global_r{r}_alpha{a}.json
"""
import argparse, json, logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import lm_eval
from lm_eval.models.huggingface import HFLM

from experiment_config import hf_name, task_set, task_set_names, global_alpha, result_name, REPO

MODEL_NAME = hf_name("gemma4")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


class PostNormScaleHook:
    def __init__(self, scale): self.scale = scale
    def __call__(self, module, input, output):
        return output * self.scale


def attach_postnorm_scale(model, alpha):
    hooks = []
    for _, m in model.named_modules():
        if type(m).__name__ == "Gemma4TextDecoderLayer" and hasattr(m, "post_feedforward_layernorm_2"):
            hooks.append(m.post_feedforward_layernorm_2.register_forward_hook(PostNormScaleHook(alpha)))
    return hooks


def set_top_k(model, k):
    """For Gemma4: set config.top_k_experts."""
    saved = []
    for _, m in model.named_modules():
        if type(m).__name__ == "Gemma4TextRouter":
            saved.append((m, m.config.top_k_experts))
            m.config.top_k_experts = k
    return saved


def restore_top_k(saved):
    for m, k in saved:
        m.config.top_k_experts = k


GLOBAL_ALPHA = global_alpha("gemma4")  # configs/experiments.json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task_set", required=True, choices=task_set_names())
    parser.add_argument("--k_values", default="2,3,4,5")
    args = parser.parse_args()

    tasks, num_fewshot = task_set(args.task_set)

    log.info(f"Loading google/gemma-4-26B-A4B...")
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.bfloat16, device_map="auto")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    out_dir = REPO / "results" / args.task_set
    out_dir.mkdir(parents=True, exist_ok=True)

    for k in [int(x) for x in args.k_values.split(",")]:
        alpha = GLOBAL_ALPHA[k]
        log.info(f"=== gemma4 global alpha r={k} alpha={alpha} on {args.task_set} ===")
        saved = set_top_k(model, k)
        hooks = attach_postnorm_scale(model, alpha)
        try:
            lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=4)
            results = lm_eval.simple_evaluate(
                model=lm, tasks=tasks, batch_size=4, num_fewshot=num_fewshot
            )
        finally:
            for h in hooks:
                h.remove()
            restore_top_k(saved)
        out_path = out_dir / f"{result_name('gemma4', 'global', k, alpha)}.json"
        with open(out_path, "w") as f:
            json.dump({t: results["results"][t] for t in tasks}, f, indent=2)
        log.info(f"saved {out_path}")


if __name__ == "__main__":
    main()
