"""GPT-OSS on generative Belebele English: top-k reduction (r=4..1) or token alpha (r=3..1)."""
import argparse
import json
import logging
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer
import lm_eval
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="unsloth/gpt-oss-20b-BF16")
    parser.add_argument("--method", required=True, choices=["topk", "token"])
    parser.add_argument("--top_k", type=int, required=True)
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit examples per task")
    parser.add_argument("--task", default="belebele_gen_eng_Latn")
    parser.add_argument("--include_path", default="tasks/belebele_generative")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    log.info(f"Loading {args.model_name}, method={args.method}, top_k={args.top_k}")

    if args.method == "topk":
        # Modify config so the router uses top_k=args.top_k natively
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(args.model_name)
        if hasattr(cfg, "num_experts_per_tok"):
            cfg.num_experts_per_tok = args.top_k
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, config=cfg, dtype=torch.bfloat16
        ).to("cuda:0")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, dtype=torch.bfloat16
        ).to("cuda:0")
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    hooks = []
    if args.method == "token":
        for _, m in model.named_modules():
            if type(m).__name__ == "GptOssTopKRouter":
                h = m.register_forward_hook(ZeroExpertHook(args.top_k))
                hooks.append(h)
        log.info(f"Registered {len(hooks)} zeroing hooks (keep_top={args.top_k})")
    else:
        for _, m in model.named_modules():
            if hasattr(m, "top_k") and type(m).__name__ == "GptOssTopKRouter":
                assert m.top_k == args.top_k, f"Expected top_k={args.top_k}, got {m.top_k}"
                log.info(f"Verified router top_k={m.top_k}")
                break

    task_manager = TaskManager(include_path=args.include_path)
    lm = HFLM(
        pretrained=model, tokenizer=tokenizer, batch_size=4,
        think_end_token="assistantfinal", enable_thinking=False,
    )
    results = lm_eval.simple_evaluate(
        model=lm, tasks=[args.task], batch_size=4, num_fewshot=0,
        log_samples=True, apply_chat_template=True, limit=args.limit,
        task_manager=task_manager,
    )

    for h in hooks:
        h.remove()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.json", "w") as f:
        json.dump(results["results"], f, indent=2, default=str)
    if "samples" in results:
        for tn, samples in results["samples"].items():
            with open(out_dir / f"samples_{tn}.jsonl", "w") as fh:
                for s in samples:
                    fh.write(json.dumps(s, default=str) + "\n")

    log.info(f"Done: {results['results']}")


if __name__ == "__main__":
    main()
