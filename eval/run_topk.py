#!/usr/bin/env python3
"""Run Belebele/MMLU evaluation with modified top-k experts via lm-eval-harness.

Instead of subclassing HFLM, we load the model ourselves with modified config
and pass it to lm-eval.
"""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import lm_eval
from lm_eval.models.huggingface import HFLM


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-30B-A3B")
    parser.add_argument("--top_k", type=int, required=True)
    parser.add_argument("--tasks", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--batch_size", type=str, default="auto")
    parser.add_argument("--cpu_first", action="store_true",
                        help="Load model to CPU first, then move to GPU")
    parser.add_argument("--no_norm_topk", action="store_true",
                        help="Disable norm_topk_prob")
    parser.add_argument("--num_fewshot", type=int, default=0,
                        help="Number of few-shot examples")
    parser.add_argument("--apply_chat_template", action="store_true",
                        help="Apply tokenizer chat template (e.g., harmony for gpt-oss)")
    parser.add_argument("--enable_thinking", type=lambda x: x.lower() == "true", default=None,
                        help="Enable/disable thinking in chat template (true/false)")
    parser.add_argument("--think_end_token", type=str, default=None,
                        help="End-of-thinking token to strip reasoning content")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of examples per task (for fast tests)")
    parser.add_argument("--include_path", type=str, default=None,
                        help="Path to custom task YAML directory")
    args = parser.parse_args()

    # Load model with modified top_k
    config = AutoConfig.from_pretrained(args.model_name)
    text_config = config.text_config if hasattr(config, "text_config") else config
    if hasattr(text_config, "num_experts_per_tok"):
        print(f"Original num_experts_per_tok: {text_config.num_experts_per_tok}, setting to: {args.top_k}")
        text_config.num_experts_per_tok = args.top_k
    elif hasattr(text_config, "top_k_experts"):
        print(f"Original top_k_experts: {text_config.top_k_experts}, setting to: {args.top_k}")
        text_config.top_k_experts = args.top_k
    else:
        raise ValueError(f"Cannot find MoE top-k config key in {type(config).__name__}")
    if args.no_norm_topk and hasattr(text_config, "norm_topk_prob"):
        text_config.norm_topk_prob = False
        print("Set norm_topk_prob = False")

    use_remote_code = "DeepSeek-V2" not in args.model_name
    # gpt-oss has lm_head zeroing bug with device_map="auto" — load on single GPU
    is_gptoss = "gpt-oss" in args.model_name.lower()
    if args.cpu_first:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, config=config,
            dtype=torch.bfloat16, device_map="cpu", trust_remote_code=use_remote_code,
        )
        model = model.to("cuda:0")
    elif is_gptoss:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, config=config,
            dtype=torch.bfloat16, trust_remote_code=use_remote_code,
        ).to("cuda:0")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, config=config,
            dtype=torch.bfloat16, device_map="auto", trust_remote_code=use_remote_code,
        )
    model.eval()

    # Verify top_k was applied
    verified = False
    for name, module in model.named_modules():
        if hasattr(module, "top_k"):
            assert module.top_k == args.top_k, f"Expected {args.top_k}, got {module.top_k}"
            print(f"Verified: {name}.top_k = {module.top_k}")
            verified = True
            break
        if hasattr(module, "config") and hasattr(module.config, "top_k_experts"):
            assert module.config.top_k_experts == args.top_k, f"Expected {args.top_k}, got {module.config.top_k_experts}"
            print(f"Verified: {name}.config.top_k_experts = {module.config.top_k_experts}")
            verified = True
            break
    if not verified:
        print("WARNING: Could not verify top_k setting on any module")

    # Wrap in HFLM by passing the pre-loaded model
    hflm_kwargs = dict(
        pretrained=model,
        tokenizer=AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=use_remote_code),
        batch_size=args.batch_size,
    )
    if args.think_end_token is not None:
        hflm_kwargs["think_end_token"] = args.think_end_token
    if args.enable_thinking is not None:
        hflm_kwargs["enable_thinking"] = args.enable_thinking
    lm = HFLM(**hflm_kwargs)

    task_list = args.tasks.split(",")

    task_manager = None
    if args.include_path:
        from lm_eval.tasks import TaskManager
        task_manager = TaskManager(include_path=args.include_path)

    results = lm_eval.simple_evaluate(
        model=lm,
        tasks=task_list,
        batch_size=args.batch_size,
        num_fewshot=args.num_fewshot,
        log_samples=True,
        apply_chat_template=args.apply_chat_template,
        limit=args.limit,
        task_manager=task_manager,
    )

    # Save results
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "results.json", "w") as f:
        json.dump(results["results"], f, indent=2, default=str)

    # Save per-example samples for inspection (for generative tasks)
    if "samples" in results:
        for task_name, samples in results["samples"].items():
            with open(output_dir / f"samples_{task_name}.jsonl", "w") as f:
                for s in samples:
                    f.write(json.dumps(s, default=str) + "\n")

    # Print summary
    print("\n=== Results ===")
    for task, metrics in sorted(results["results"].items()):
        acc = metrics.get("acc,none", metrics.get("acc_norm,none", "N/A"))
        print(f"  {task}: acc={acc}")


if __name__ == "__main__":
    main()
