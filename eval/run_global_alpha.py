"""Global alpha for Qwen3 / Qwen3.5 (and Olmoe) on an lm-eval task set.

Top-k reduction to r experts (with renormalisation), with the MoE output scaled
by the global alpha for r from configs/experiments.json.

Saves results/{task_set}/{model}_global_r{r}_alpha{a}.json
"""
import argparse, json, logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import lm_eval
from lm_eval.models.huggingface import HFLM

from experiment_config import hf_name, task_set, task_set_names, global_alpha, result_name, REPO

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


class MoeOutputScaleHook:
    def __init__(self, scale): self.scale = scale
    def __call__(self, module, input, output):
        if isinstance(output, tuple):
            return (output[0] * self.scale,) + output[1:]
        return output * self.scale


def set_top_k(model, k):
    saved = []
    for _, m in model.named_modules():
        cls_name = type(m).__name__
        if hasattr(m, "top_k") and "SparseMoeBlock" not in cls_name:
            saved.append((m, m.top_k))
            m.top_k = k
    return saved


def restore_top_k(saved):
    for m, k in saved:
        m.top_k = k


def attach_moe_scale(model, scale):
    """Attach scale hook on routed-only sub-module for Qwen3.5; outer block for Qwen3."""
    hooks = []
    for _, m in model.named_modules():
        cls_name = type(m).__name__
        if cls_name == "Qwen3_5MoeSparseMoeBlock" and hasattr(m, "experts"):
            hooks.append(m.experts.register_forward_hook(MoeOutputScaleHook(scale)))
        elif cls_name in ("Qwen3MoeSparseMoeBlock", "MixtralSparseMoeBlock", "OlmoeSparseMoeBlock"):
            hooks.append(m.register_forward_hook(MoeOutputScaleHook(scale)))
    log.info(f"Registered {len(hooks)} MoE scale hooks (scale={scale})")
    return hooks


MODEL_KEYS = ["qwen3", "qwen35", "olmoe"]  # names and alphas: configs/experiments.json



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODEL_KEYS)
    parser.add_argument("--task_set", required=True, choices=task_set_names())
    parser.add_argument("--k_values", default="2,3,4,5,6,7")
    args = parser.parse_args()

    model_name = hf_name(args.model)
    tasks, num_fewshot = task_set(args.task_set)
    alphas = global_alpha(args.model)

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
        alpha = alphas[k]
        log.info(f"=== global alpha r={k} alpha={alpha} on {args.task_set} ===")
        saved = set_top_k(model, k)
        hooks = attach_moe_scale(model, alpha)
        try:
            lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=4)
            results = lm_eval.simple_evaluate(
                model=lm, tasks=tasks, batch_size=4, num_fewshot=num_fewshot
            )
        finally:
            for h in hooks:
                h.remove()
            restore_top_k(saved)
        out_path = out_dir / f"{result_name(args.model, 'global', k, alpha)}.json"
        with open(out_path, "w") as f:
            json.dump({t: results["results"][t] for t in tasks}, f, indent=2)
        log.info(f"saved {out_path}")


if __name__ == "__main__":
    main()
