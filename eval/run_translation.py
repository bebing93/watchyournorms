#!/usr/bin/env python3
"""Evaluate translation quality on FLORES+ devtest.

Translates between English and 50 languages in both directions,
scoring with chrF, BLEU, and optionally COMET.
Supports modified top-k experts for MoE models.
"""

import argparse
import json
import logging
import random
import time
from pathlib import Path

import sacrebleu
import torch
from datasets import load_dataset
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger(__name__)

# Language names for prompts (flores_code -> English name)
LANG_NAMES = {}  # populated from languages.json


def parse_args():
    parser = argparse.ArgumentParser(description="FLORES translation evaluation")
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=None,
                        help="Override num_experts_per_tok for MoE models")
    parser.add_argument("--direction", type=str, required=True, choices=["x2en", "en2x"],
                        help="Translation direction: x2en or en2x")
    parser.add_argument("--languages_file", type=str, default="configs/languages.json")
    parser.add_argument("--lang_subset", type=str, default="all")
    parser.add_argument("--output_dir", type=str, default="results/translation/")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_sentences", type=int, default=None,
                        help="Subsample N sentences per language (fixed seed)")
    parser.add_argument("--dataset_name", type=str, default="openlanguagedata/flores_plus")
    parser.add_argument("--dataset_split", type=str, default="devtest")
    parser.add_argument("--use_comet", action="store_true",
                        help="Also compute COMET scores (requires unbabel-comet)")
    parser.add_argument("--cpu_first", action="store_true",
                        help="Load model to CPU first, then move to GPU")
    parser.add_argument("--no_norm_topk", action="store_true",
                        help="Disable norm_topk_prob")
    parser.add_argument("--zero", action="store_true",
                        help="Token alpha: zero the gate weights outside the top r (instead of top-k reduction)")
    parser.add_argument("--post_norm_scale", type=float, default=None,
                        help="Scale factor applied after post-MoE norm (Gemma4 only)")
    parser.add_argument("--moe_scale", type=float, default=None,
                        help="Scale factor on routed-only MoE output (Qwen3, Qwen3.5, Mixtral)")
    parser.add_argument("--gemma4_token_alpha", action="store_true",
                        help="With --zero on Gemma4: also multiply post_feedforward_layernorm_2 output "
                             "by the per-token factor sum_{S_r} w / sum_{S_k} w (token alpha)")
    return parser.parse_args()


def load_model_and_tokenizer(model_name, top_k=None, cpu_first=False, no_norm_topk=False):
    log.info(f"Loading model: {model_name}" + (f" with top_k={top_k}" if top_k else "") + (" (CPU first)" if cpu_first else "") + (" (no norm)" if no_norm_topk else ""))

    load_kwargs = dict(dtype=torch.bfloat16, trust_remote_code=True)
    if cpu_first:
        load_kwargs["device_map"] = "cpu"
    else:
        load_kwargs["device_map"] = "auto"

    if top_k is not None:
        config = AutoConfig.from_pretrained(model_name)
        text_config = config.text_config if hasattr(config, "text_config") else config
        if hasattr(text_config, "num_experts_per_tok"):
            log.info(f"Original num_experts_per_tok: {text_config.num_experts_per_tok}, setting to: {top_k}")
            text_config.num_experts_per_tok = top_k
        elif hasattr(text_config, "top_k_experts"):
            log.info(f"Original top_k_experts: {text_config.top_k_experts}, setting to: {top_k}")
            text_config.top_k_experts = top_k
        else:
            raise ValueError(f"Cannot find MoE top-k config key in {type(config).__name__}")
        if no_norm_topk and hasattr(text_config, "norm_topk_prob"):
            text_config.norm_topk_prob = False
            log.info("Set norm_topk_prob = False")
        model = AutoModelForCausalLM.from_pretrained(
            model_name, config=config, **load_kwargs,
        )
        if cpu_first:
            model = model.to("cuda:0")
        verified = False
        for name, module in model.named_modules():
            if hasattr(module, "top_k"):
                assert module.top_k == top_k
                log.info(f"Verified: {name}.top_k = {module.top_k}")
                verified = True
                break
            if hasattr(module, "config") and hasattr(module.config, "top_k_experts"):
                assert module.config.top_k_experts == top_k
                log.info(f"Verified: {name}.config.top_k_experts = {module.config.top_k_experts}")
                verified = True
                break
        if not verified:
            log.warning("Could not verify top_k setting")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, **load_kwargs,
        )
        if cpu_first:
            model = model.to("cuda:0")
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    return model, tokenizer


def get_device(model):
    if hasattr(model, "hf_device_map"):
        first_device = None
        for name, dev in model.hf_device_map.items():
            if "embed" in name:
                first_device = dev
                break
        if first_device is None:
            first_device = next(iter(model.hf_device_map.values()))
        return first_device if isinstance(first_device, str) and first_device.startswith("cuda") else f"cuda:{first_device}"
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def build_prompt(source_lang, target_lang, source_text):
    return f"{source_lang} sentence: {source_text}\n{target_lang} sentence:"


def generate_translations(model, tokenizer, prompts, batch_size, max_new_tokens, device):
    """Generate translations in batches."""
    all_outputs = []

    for batch_start in range(0, len(prompts), batch_size):
        batch_prompts = prompts[batch_start:batch_start + batch_size]

        inputs = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                stop_strings=["\n"],
                tokenizer=tokenizer,
            )

        # Extract only the generated part (remove prompt tokens)
        for i, output in enumerate(outputs):
            prompt_len = inputs["input_ids"][i].shape[0]
            generated = output[prompt_len:]
            text = tokenizer.decode(generated, skip_special_tokens=True).strip()
            all_outputs.append(text)

    return all_outputs


def compute_metrics(hypotheses, references, sources=None, use_comet=False):
    """Compute chrF, BLEU, and optionally COMET."""
    chrf = sacrebleu.corpus_chrf(hypotheses, [references])
    bleu = sacrebleu.corpus_bleu(hypotheses, [references])

    result = {
        "chrf": round(chrf.score, 2),
        "bleu": round(bleu.score, 2),
    }

    if use_comet and sources is not None:
        try:
            from comet import download_model, load_from_checkpoint
            model_path = download_model("Unbabel/wmt22-comet-da")
            comet_model = load_from_checkpoint(model_path)
            data = [{"src": s, "mt": h, "ref": r}
                    for s, h, r in zip(sources, hypotheses, references)]
            comet_output = comet_model.predict(data, batch_size=32, gpus=0)
            result["comet"] = round(comet_output.system_score, 4)
        except Exception as e:
            log.warning(f"COMET computation failed: {e}")

    return result


def main():
    args = parse_args()

    with open(args.languages_file) as f:
        all_languages = json.load(f)

    global LANG_NAMES
    LANG_NAMES = {l["flores_code"]: l["name"] for l in all_languages}

    if args.lang_subset != "all":
        subset_codes = set(args.lang_subset.split(","))
        languages = [l for l in all_languages if l["flores_code"] in subset_codes]
    else:
        languages = all_languages

    # Filter out English for translation (it's the pivot)
    languages = [l for l in languages if l["flores_code"] != "eng_Latn"]

    log.info(f"Direction: {args.direction}, {len(languages)} languages, model: {args.model_name}")

    if args.zero and args.top_k is not None:
        # Load full model, register zeroing hooks instead of changing config
        model, tokenizer = load_model_and_tokenizer(args.model_name, None, args.cpu_first, False)
        router_classes = {"Qwen3MoeTopKRouter", "Qwen3_5MoeTopKRouter", "Gemma4TextRouter"}

        class ZeroExpertHook:
            def __init__(self, keep_top): self.keep_top = keep_top
            def __call__(self, module, input, output):
                router_logits, router_scores, router_indices = output
                if router_scores.shape[1] > self.keep_top:
                    router_scores = router_scores.clone()
                    router_scores[:, self.keep_top:] = 0.0
                return router_logits, router_scores, router_indices

        class PostNormScaleHook:
            def __init__(self, scale): self.scale = scale
            def __call__(self, module, input, output):
                return output * self.scale

        if args.gemma4_token_alpha:
            from gemma4_token_alpha import register_gemma4_token_alpha
            if not register_gemma4_token_alpha(model, args.top_k):
                raise ValueError("--gemma4_token_alpha requires a Gemma4 MoE model")
            router_classes = set()  # zeroing is done by the token-alpha hooks
        n_hooks = 0
        for _, m in model.named_modules():
            if type(m).__name__ in router_classes:
                m.register_forward_hook(ZeroExpertHook(args.top_k))
                n_hooks += 1
        log.info(f"Registered {n_hooks} zeroing hooks for top_k={args.top_k}")

        if args.post_norm_scale is not None:
            n_scale = 0
            for _, m in model.named_modules():
                if type(m).__name__ == "Gemma4TextDecoderLayer" and hasattr(m, "post_feedforward_layernorm_2"):
                    m.post_feedforward_layernorm_2.register_forward_hook(PostNormScaleHook(args.post_norm_scale))
                    n_scale += 1
            log.info(f"Registered {n_scale} post-norm scale hooks (scale={args.post_norm_scale})")

        if args.moe_scale is not None:
            class MoeOutputScaleHook:
                def __init__(self, scale): self.scale = scale
                def __call__(self, module, input, output):
                    if isinstance(output, tuple):
                        return (output[0] * self.scale,) + output[1:]
                    return output * self.scale
            n_moe = 0
            for _, m in model.named_modules():
                cls_name = type(m).__name__
                # Qwen3.5: scale routed-only sub-module (shared expert untouched)
                if cls_name == "Qwen3_5MoeSparseMoeBlock" and hasattr(m, "experts"):
                    m.experts.register_forward_hook(MoeOutputScaleHook(args.moe_scale))
                    n_moe += 1
                elif cls_name in ("Qwen3MoeSparseMoeBlock", "MixtralSparseMoeBlock"):
                    m.register_forward_hook(MoeOutputScaleHook(args.moe_scale))
                    n_moe += 1
            log.info(f"Registered {n_moe} MoE output scale hooks (scale={args.moe_scale})")
    else:
        model, tokenizer = load_model_and_tokenizer(args.model_name, args.top_k, args.cpu_first, getattr(args, 'no_norm_topk', False))
        # Top-k reduction: still allow --moe_scale and --post_norm_scale on top
        if args.moe_scale is not None:
            class MoeOutputScaleHook:
                def __init__(self, scale): self.scale = scale
                def __call__(self, module, input, output):
                    if isinstance(output, tuple):
                        return (output[0] * self.scale,) + output[1:]
                    return output * self.scale
            n_moe = 0
            for _, m in model.named_modules():
                cls_name = type(m).__name__
                if cls_name == "Qwen3_5MoeSparseMoeBlock" and hasattr(m, "experts"):
                    m.experts.register_forward_hook(MoeOutputScaleHook(args.moe_scale))
                    n_moe += 1
                elif cls_name in ("Qwen3MoeSparseMoeBlock", "MixtralSparseMoeBlock"):
                    m.register_forward_hook(MoeOutputScaleHook(args.moe_scale))
                    n_moe += 1
            log.info(f"Registered {n_moe} MoE output scale hooks (scale={args.moe_scale}) [top-k reduction]")
        if args.post_norm_scale is not None:
            class PostNormScaleHook2:
                def __init__(self, scale): self.scale = scale
                def __call__(self, module, input, output):
                    return output * self.scale
            n_scale = 0
            for _, m in model.named_modules():
                if type(m).__name__ == "Gemma4TextDecoderLayer" and hasattr(m, "post_feedforward_layernorm_2"):
                    m.post_feedforward_layernorm_2.register_forward_hook(PostNormScaleHook2(args.post_norm_scale))
                    n_scale += 1
            log.info(f"Registered {n_scale} post-norm scale hooks (scale={args.post_norm_scale}) [top-k reduction]")
    device = get_device(model)
    log.info(f"Using device: {device}")

    # Load English data
    en_ds = load_dataset(args.dataset_name, "eng_Latn", split=args.dataset_split)
    en_sentences = [row["text"] for row in en_ds]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_safe = args.model_name.replace("/", "-")
    topk_str = f"_topk{args.top_k}" if args.top_k else ""
    zero_str = "_token" if args.zero else ""
    scale = args.post_norm_scale if args.post_norm_scale is not None else args.moe_scale
    if scale is not None:
        zero_str += f"_alpha{scale:.2f}"
    output_path = output_dir / f"{model_safe}{topk_str}{zero_str}_{args.direction}.jsonl"

    results = []
    for lang_info in languages:
        lang_start = time.time()
        flores_code = lang_info["flores_code"]
        lang_name = lang_info["name"]
        log.info(f"Processing {lang_name} ({flores_code})...")

        # Load target language data
        lang_ds = load_dataset(args.dataset_name, flores_code, split=args.dataset_split)
        lang_sentences = [row["text"] for row in lang_ds]

        # Subsample if requested
        indices = list(range(len(en_sentences)))
        if args.max_sentences and args.max_sentences < len(indices):
            random.seed(42)
            indices = sorted(random.sample(indices, args.max_sentences))

        en_sub = [en_sentences[i] for i in indices]
        lang_sub = [lang_sentences[i] for i in indices]

        # Build prompts based on direction
        if args.direction == "x2en":
            source_lang, target_lang = lang_name, "English"
            source_sents, ref_sents = lang_sub, en_sub
        else:
            source_lang, target_lang = "English", lang_name
            source_sents, ref_sents = en_sub, lang_sub

        prompts = [build_prompt(source_lang, target_lang, s) for s in source_sents]

        # Generate
        hypotheses_raw = generate_translations(
            model, tokenizer, prompts,
            args.batch_size, args.max_new_tokens, device,
        )

        # Post-process: take first line only (lm-eval convention)
        hypotheses = [h.split("\n")[0].strip() for h in hypotheses_raw]

        # Save per-sentence translations
        translations_dir = output_dir / "sentences"
        translations_dir.mkdir(parents=True, exist_ok=True)
        trans_path = translations_dir / f"{model_safe}{topk_str}_{args.direction}_{flores_code}.jsonl"
        with open(trans_path, "w", encoding="utf-8") as tf:
            for i, (src, ref, hyp_raw, hyp) in enumerate(zip(source_sents, ref_sents, hypotheses_raw, hypotheses)):
                tf.write(json.dumps({
                    "id": indices[i],
                    "source": src,
                    "reference": ref,
                    "hypothesis_raw": hyp_raw,
                    "hypothesis": hyp,
                }, ensure_ascii=False) + "\n")

        # Score on cleaned hypotheses
        metrics = compute_metrics(
            hypotheses, ref_sents,
            sources=source_sents if args.use_comet else None,
            use_comet=args.use_comet,
        )

        # Compute average generated token count (on raw output)
        gen_tokens = [len(tokenizer.encode(h, add_special_tokens=False)) for h in hypotheses_raw]
        avg_gen_tokens = sum(gen_tokens) / len(gen_tokens) if gen_tokens else 0
        # Also track cleaned length
        clean_tokens = [len(tokenizer.encode(h, add_special_tokens=False)) for h in hypotheses]
        avg_clean_tokens = sum(clean_tokens) / len(clean_tokens) if clean_tokens else 0

        result = {
            "language": lang_name,
            "flores_code": flores_code,
            "script": lang_info["script"],
            "family": lang_info["family"],
            "resource_level": lang_info["resource_level"],
            "direction": args.direction,
            "model": args.model_name,
            "top_k": args.top_k,
            "num_sentences": len(indices),
            "avg_gen_tokens_raw": round(avg_gen_tokens, 1),
            "avg_gen_tokens_clean": round(avg_clean_tokens, 1),
            **metrics,
        }

        results.append(result)
        elapsed = time.time() - lang_start
        log.info(
            f"  {lang_name}: chrF={metrics['chrf']:.1f}, BLEU={metrics['bleu']:.1f}, "
            f"time={elapsed:.1f}s"
        )

    with open(output_path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log.info(f"Results written to {output_path}")


if __name__ == "__main__":
    main()
