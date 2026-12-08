#!/usr/bin/env python3
"""Norm and direction of the MoE output under top-k reduction.

For each language, runs forward passes at k=8 (reference) and k=7,...,2.
Per batch, computes metrics comparing pruned vs full vectors and accumulates
per-layer means. No raw vectors stored — only summary statistics.

Metrics per measurement point per layer:
- cosine: mean cosine similarity (directional shift)
- norm_ratio: mean ||pruned|| / ||full|| (magnitude change)
- projection: mean (p · f̂) / ||f|| (fraction of full magnitude preserved along original direction)
- residual_frac: mean ||p - (p·f̂)f̂|| / ||f|| (orthogonal deflection as fraction of full magnitude)

Measurement points (architecture-dependent):
- moe_raw: routed expert output before any normalization
- moe_normed: after post-MoE RMSNorm (Gemma4 only)
- combined: MoE + shared/dense expert (Qwen3.5, Gemma4)
- after_residual: residual + feedforward output (final hidden state)

Output: {output_dir}/{output_name}.json (+ {output_name}_per_token.parquet)

Usage:
    python routing/norm_direction_analysis.py \
        --model_name Qwen/Qwen3-30B-A3B --output_name qwen3 \
        --output_dir results/norms \
        --batch_size 4
"""

import argparse
import json
import logging
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE = Path(__file__).resolve().parent.parent


def detect_architecture(model):
    for _, m in model.named_modules():
        cls = type(m).__name__
        if "Gemma4TextDecoderLayer" in cls:
            return "gemma4"
        if "Qwen3_5MoeSparseMoeBlock" in cls:
            return "qwen35"
        if "DeepseekV2Moe" in cls:
            return "deepseek"
        if "OlmoeSparseMoeBlock" in cls:
            return "olmoe"
        if "MixtralSparseMoeBlock" in cls:
            return "mixtral"
        if cls == "GptOssMLP":
            return "gptoss"
    return "qwen3"


class VectorCapture:
    """Captures output vectors from a module during forward pass."""

    def __init__(self):
        self.vectors = {}

    def make_hook(self, layer_idx):
        def hook(module, input, output):
            out = output[0] if isinstance(output, tuple) else output
            self.vectors[layer_idx] = out.detach().float()
        return hook

    def make_input_hook(self, layer_idx):
        """Capture the input to a module (first positional arg)."""
        def hook(module, input, output):
            inp = input[0] if isinstance(input, tuple) else input
            self.vectors[layer_idx] = inp.detach().float()
        return hook

    def clear(self):
        self.vectors.clear()


class RouterCapture:
    """Captures per-token routing entropy and concentration from router output.

    Router returns (logits, scores, indices).
    - entropy: H = -sum(p * log(p)) over top-k scores (after renormalization)
    - concentration: sum of top-k scores before renormalization (from logits)
    """

    def __init__(self):
        self.data = {}  # layer_idx -> {"entropy": tensor, "concentration": tensor}

    def make_hook(self, layer_idx):
        def hook(module, input, output):
            router_logits, router_scores, router_indices = output
            # router_scores are renormalized top-k weights, sorted descending
            p = router_scores.float().clamp(min=1e-12)
            p = p / p.sum(dim=-1, keepdim=True)
            entropy = -(p * p.log()).sum(dim=-1)  # (n_tokens,)
            # concentration: sum of top-k from the full softmax (router_logits)
            topk_from_logits = torch.gather(router_logits.float(), 1, router_indices)
            concentration = topk_from_logits.sum(dim=-1)  # (n_tokens,)
            # sorted weights: (n_tokens, top_k) — already sorted descending from topk
            self.data[layer_idx] = {
                "entropy": entropy.detach().cpu(),
                "concentration": concentration.detach().cpu(),
                "weights": router_scores.detach().float().cpu(),  # (n_tokens, top_k)
                "pre_renorm_weights": topk_from_logits.detach().cpu(),  # (n_tokens, top_k) softmax
            }
        return hook

    def clear(self):
        self.data.clear()


class ZeroExpertHook:
    """Zeros experts below keep_top rank without renormalization.
    Optionally captures the post-zeroing per-token kept-weight sum for layer_idx."""
    def __init__(self, keep_top, capture_dict=None, layer_idx=None):
        self.keep_top = keep_top
        self.capture_dict = capture_dict
        self.layer_idx = layer_idx

    def __call__(self, module, input, output):
        router_logits, router_scores, router_indices = output
        if router_scores.shape[1] > self.keep_top:
            router_scores = router_scores.clone()
            router_scores[:, self.keep_top:] = 0.0
        if self.capture_dict is not None and self.layer_idx is not None:
            # per-token kept-weight sum (post-zeroing)
            self.capture_dict[self.layer_idx] = router_scores.detach().float().sum(dim=-1).cpu()
        return router_logits, router_scores, router_indices


class PostNormScaleHook:
    """Fixed scaling after post-MoE norm."""
    def __init__(self, scale):
        self.scale = scale
    def __call__(self, module, input, output):
        return output * self.scale


class MoeOutputScaleHook:
    """Scales the MoE block output by a fixed factor."""
    def __init__(self, scale):
        self.scale = scale
    def __call__(self, module, input, output):
        if isinstance(output, tuple):
            return (output[0] * self.scale,) + output[1:]
        return output * self.scale


def register_zeroing_hooks(model, keep_top, post_norm_scale=None, moe_scale=None, kept_sum_capture=None):
    """Register zeroing hooks on all routers, optionally with post-norm or MoE output scaling. Returns hook handles.
    If kept_sum_capture is provided (a dict), it will be filled with per-layer post-zeroing kept-weight sums per token."""
    moe_block_classes = {"DeepseekV2Moe", "MixtralSparseMoeBlock", "GptOssMLP"}
    handles = []
    layer_counter = 0
    for _, module in model.named_modules():
        cls_name = type(module).__name__
        is_router = (
            (hasattr(module, "top_k") and cls_name not in moe_block_classes) or
            cls_name == "Gemma4TextRouter"
        )
        if is_router:
            h = module.register_forward_hook(
                ZeroExpertHook(keep_top, capture_dict=kept_sum_capture, layer_idx=layer_counter)
            )
            handles.append(h)
            layer_counter += 1

    if post_norm_scale is not None:
        for _, module in model.named_modules():
            if type(module).__name__ == "Gemma4TextDecoderLayer" and hasattr(module, "post_feedforward_layernorm_2"):
                h = module.post_feedforward_layernorm_2.register_forward_hook(PostNormScaleHook(post_norm_scale))
                handles.append(h)

    if moe_scale is not None:
        for _, module in model.named_modules():
            cls_name = type(module).__name__
            # For models with shared expert (Qwen3.5, DeepseekV2): hook on module.experts so we
            # scale routed experts only, leaving the shared/gated expert unchanged.
            if cls_name == "Qwen3_5MoeSparseMoeBlock" and hasattr(module, "experts"):
                h = module.experts.register_forward_hook(MoeOutputScaleHook(moe_scale))
                handles.append(h)
            elif cls_name == "DeepseekV2Moe" and hasattr(module, "experts"):
                h = module.experts.register_forward_hook(MoeOutputScaleHook(moe_scale))
                handles.append(h)
            # For Qwen3 (no shared expert), Gemma4 routed experts, GPT-OSS: scale block output directly.
            elif cls_name in ("Qwen3MoeSparseMoeBlock", "Gemma4TextExperts", "GptOssMLP", "MixtralSparseMoeBlock", "OlmoeSparseMoeBlock"):
                h = module.register_forward_hook(MoeOutputScaleHook(moe_scale))
                handles.append(h)
    return handles


def set_top_k(model, k):
    """Set top_k on all router modules. Returns list of (module, attr, original_k) for restoration.

    Note: Gemma4 routers share a config object, so we only save/set once to avoid
    the shared-config bug where later routers read the already-changed value.
    """
    originals = []
    gemma4_config_set = False
    for _, module in model.named_modules():
        # Qwen3 / Qwen3.5: router has top_k attribute (per-module)
        if hasattr(module, "top_k"):
            originals.append((module, "top_k", module.top_k))
            module.top_k = k
        # Gemma4: router reads from config.top_k_experts (shared config — set once)
        elif type(module).__name__ == "Gemma4TextRouter" and not gemma4_config_set:
            originals.append((module, "config.top_k_experts", module.config.top_k_experts))
            module.config.top_k_experts = k
            gemma4_config_set = True
    return originals


def restore_top_k(originals):
    """Restore original top_k values."""
    for module, attr, orig_k in originals:
        if attr == "top_k":
            module.top_k = orig_k
        elif attr == "config.top_k_experts":
            module.config.top_k_experts = orig_k


def register_capture_hooks(model, arch):
    captures = {}
    handles = []
    router_capture = RouterCapture()

    if arch == "gemma4":
        captures["residual_input"] = VectorCapture()
        captures["residual_normed"] = VectorCapture()
        captures["moe_raw"] = VectorCapture()
        captures["moe_normed"] = VectorCapture()
        captures["combined"] = VectorCapture()
        captures["after_residual"] = VectorCapture()

        layer_idx = 0
        for name, module in model.named_modules():
            if type(module).__name__ == "Gemma4TextDecoderLayer" and hasattr(module, "experts"):
                idx = layer_idx
                # residual_input: input to pre_feedforward_layernorm_2 = unnormalized residual
                h = module.pre_feedforward_layernorm_2.register_forward_hook(captures["residual_input"].make_input_hook(idx))
                handles.append(h)
                # residual_normed: output of pre_feedforward_layernorm_2 = what the router/experts see
                h = module.pre_feedforward_layernorm_2.register_forward_hook(captures["residual_normed"].make_hook(idx))
                handles.append(h)
                # moe_raw: experts output before post_feedforward_layernorm_2
                h = module.experts.register_forward_hook(captures["moe_raw"].make_hook(idx))
                handles.append(h)
                # moe_normed: after post_feedforward_layernorm_2
                h = module.post_feedforward_layernorm_2.register_forward_hook(captures["moe_normed"].make_hook(idx))
                handles.append(h)
                # combined: post_feedforward_layernorm output = RMSNorm(dense_normed + moe_normed)
                h = module.post_feedforward_layernorm.register_forward_hook(captures["combined"].make_hook(idx))
                handles.append(h)

                def make_layer_hook(capture, layer_id):
                    def hook(module, input, output):
                        out = output[0] if isinstance(output, tuple) else output
                        capture.vectors[layer_id] = out.detach().float()
                    return hook
                h = module.register_forward_hook(make_layer_hook(captures["after_residual"], idx))
                handles.append(h)
                layer_idx += 1

    elif arch == "qwen35":
        captures["residual_input"] = VectorCapture()
        captures["residual_normed"] = VectorCapture()
        captures["moe_raw"] = VectorCapture()
        captures["combined"] = VectorCapture()
        captures["after_residual"] = VectorCapture()

        layer_idx = 0
        for name, module in model.named_modules():
            if type(module).__name__ == "Qwen3_5MoeSparseMoeBlock":
                # moe_raw: routed experts only (before shared expert addition)
                h = module.experts.register_forward_hook(captures["moe_raw"].make_hook(layer_idx))
                handles.append(h)
                # combined: block output (routed + gated shared)
                h = module.register_forward_hook(captures["combined"].make_hook(layer_idx))
                handles.append(h)
                layer_idx += 1

        layer_idx = 0
        for name, module in model.named_modules():
            cls = type(module).__name__
            if "DecoderLayer" in cls and hasattr(module, "mlp") and hasattr(module.mlp, "experts"):
                # residual_input: input to post_attention_layernorm = unnormalized residual
                h = module.post_attention_layernorm.register_forward_hook(captures["residual_input"].make_input_hook(layer_idx))
                handles.append(h)
                # residual_normed: output of post_attention_layernorm = what router sees
                h = module.post_attention_layernorm.register_forward_hook(captures["residual_normed"].make_hook(layer_idx))
                handles.append(h)

                def make_layer_hook(capture, layer_id):
                    def hook(module, input, output):
                        out = output[0] if isinstance(output, tuple) else output
                        capture.vectors[layer_id] = out.detach().float()
                    return hook
                h = module.register_forward_hook(make_layer_hook(captures["after_residual"], layer_idx))
                handles.append(h)
                layer_idx += 1

    elif arch == "deepseek":
        captures["residual_input"] = VectorCapture()
        captures["residual_normed"] = VectorCapture()
        captures["moe_raw"] = VectorCapture()
        captures["combined"] = VectorCapture()
        captures["after_residual"] = VectorCapture()

        layer_idx = 0
        for name, module in model.named_modules():
            if type(module).__name__ == "DeepseekV2Moe":
                # moe_raw: routed experts only (before shared expert addition)
                h = module.experts.register_forward_hook(captures["moe_raw"].make_hook(layer_idx))
                handles.append(h)
                # combined: block output (routed + shared)
                h = module.register_forward_hook(captures["combined"].make_hook(layer_idx))
                handles.append(h)
                layer_idx += 1

        layer_idx = 0
        for name, module in model.named_modules():
            cls = type(module).__name__
            if "DecoderLayer" in cls and hasattr(module, "mlp") and hasattr(module.mlp, "experts"):
                h = module.post_attention_layernorm.register_forward_hook(captures["residual_input"].make_input_hook(layer_idx))
                handles.append(h)
                h = module.post_attention_layernorm.register_forward_hook(captures["residual_normed"].make_hook(layer_idx))
                handles.append(h)

                def make_layer_hook(capture, layer_id):
                    def hook(module, input, output):
                        out = output[0] if isinstance(output, tuple) else output
                        capture.vectors[layer_id] = out.detach().float()
                    return hook
                h = module.register_forward_hook(make_layer_hook(captures["after_residual"], layer_idx))
                handles.append(h)
                layer_idx += 1

    else:  # qwen3, olmoe, mixtral, gptoss
        captures["residual_input"] = VectorCapture()
        captures["residual_normed"] = VectorCapture()
        captures["moe_raw"] = VectorCapture()
        captures["after_residual"] = VectorCapture()

        layer_idx = 0
        for name, module in model.named_modules():
            cls_name = type(module).__name__
            if "SparseMoeBlock" in cls_name or cls_name in ("DeepseekV2Moe", "GptOssMLP"):
                h = module.register_forward_hook(captures["moe_raw"].make_hook(layer_idx))
                handles.append(h)
                layer_idx += 1

        layer_idx = 0
        for name, module in model.named_modules():
            cls = type(module).__name__
            if "DecoderLayer" in cls and hasattr(module, "mlp") and hasattr(module.mlp, "experts"):
                # residual_input: input to post_attention_layernorm = unnormalized residual
                h = module.post_attention_layernorm.register_forward_hook(captures["residual_input"].make_input_hook(layer_idx))
                handles.append(h)
                # residual_normed: output of post_attention_layernorm = what router sees
                h = module.post_attention_layernorm.register_forward_hook(captures["residual_normed"].make_hook(layer_idx))
                handles.append(h)
                def make_layer_hook(capture, layer_id):
                    def hook(module, input, output):
                        out = output[0] if isinstance(output, tuple) else output
                        capture.vectors[layer_id] = out.detach().float()
                    return hook
                h = module.register_forward_hook(make_layer_hook(captures["after_residual"], layer_idx))
                handles.append(h)
                layer_idx += 1

    # Router hooks for entropy/concentration (all architectures)
    # Only hook actual router modules (return logits, scores, indices),
    # not MoE blocks (return hidden_states tensor)
    moe_block_classes = {"DeepseekV2Moe", "MixtralSparseMoeBlock", "GptOssMLP"}
    router_layer_idx = 0
    for name, module in model.named_modules():
        cls_name = type(module).__name__
        is_router = (
            (hasattr(module, "top_k") and cls_name not in moe_block_classes) or
            cls_name == "Gemma4TextRouter"
        )
        if is_router:
            h = module.register_forward_hook(router_capture.make_hook(router_layer_idx))
            handles.append(h)
            router_layer_idx += 1

    log.info(f"Capture hooks: {list(captures.keys())}, {router_layer_idx} router hooks, {len(handles)} total")
    return captures, handles, router_capture




def compute_metrics(ref_vec, test_vec, mask):
    """Compute directional shift metrics between ref and test vectors.

    Args:
        ref_vec: (batch, seq, hidden) reference vectors (k=8)
        test_vec: (batch, seq, hidden) pruned vectors
        mask: (batch, seq) attention mask

    Returns:
        summary: dict with mean metrics (cosine, norm_ratio, projection, residual_frac, ref_norm)
        per_token: dict of 1D tensors (same keys), for optional streaming to disk
    """
    # Flatten to (n_tokens, hidden)
    r = ref_vec.reshape(-1, ref_vec.shape[-1])
    t = test_vec.reshape(-1, test_vec.shape[-1])
    m = mask.reshape(-1).bool().to(r.device)

    r, t = r[m], t[m]
    if r.shape[0] == 0:
        return None, None

    r_norm = r.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    t_norm = t.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    r_hat = r / r_norm  # unit direction of full output

    # Cosine similarity
    cosine = (r_hat * (t / t_norm)).sum(dim=-1)

    # Norm ratio
    norm_ratio = (t_norm / r_norm).squeeze(-1)

    # Projection of pruned onto full direction (as fraction of full magnitude)
    proj = (t * r_hat).sum(dim=-1) / r_norm.squeeze(-1)

    # Residual (orthogonal component, as fraction of full magnitude)
    proj_vec = (t * r_hat).sum(dim=-1, keepdim=True) * r_hat
    residual = (t - proj_vec).norm(dim=-1) / r_norm.squeeze(-1)

    summary = {
        "cosine": float(cosine.mean().item()),
        "norm_ratio": float(norm_ratio.mean().item()),
        "projection": float(proj.mean().item()),
        "residual_frac": float(residual.mean().item()),
        "ref_norm": float(r_norm.squeeze(-1).mean().item()),
    }
    per_token = {
        "cosine": cosine.cpu(),
        "norm_ratio": norm_ratio.cpu(),
        "projection": proj.cpu(),
        "residual_frac": residual.cpu(),
        "ref_norm": r_norm.squeeze(-1).cpu(),
    }
    return summary, per_token


def run_analysis(model, tokenizer, args):
    arch = detect_architecture(model)
    log.info(f"Architecture: {arch}")

    # Per-token streaming setup
    sample_rate = args.sample_rate
    token_rows = []  # buffer, flush to parquet periodically
    token_parquet_path = None
    if sample_rate > 0:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        token_parquet_path = output_dir / f"{args.output_name}_per_token.parquet"
        log.info(f"Per-token streaming at {sample_rate*100:.0f}% to {token_parquet_path}")
    rng = np.random.default_rng(42)

    with open(args.languages_file) as f:
        languages = json.load(f)
    if args.lang_subset != "all":
        subset = set(args.lang_subset.split(","))
        languages = [l for l in languages if l["flores_code"] in subset]

    captures, capture_handles, router_capture = register_capture_hooks(model, arch)
    point_names = list(captures.keys())
    analysis_points = [p for p in point_names if p not in ("residual_input", "residual_normed")]
    log.info(f"Measurement points: {point_names}")
    log.info(f"Analysis points: {analysis_points}")

    results = []

    for lang_info in languages:
        lang_start = time.time()
        code = lang_info["flores_code"]
        log.info(f"Processing {lang_info['name']} ({code})...")

        ds = load_dataset(args.dataset_name, code, split=args.dataset_split)
        sentences = [row["text"] for row in ds]

        # Tokenize per sentence (avoid massive padding)
        encodings = [
            tokenizer(s, return_tensors="pt", truncation=True, max_length=256)
            for s in sentences
        ]

        # Process batch by batch: run ref_k then each pruned k, compute metrics on the fly
        # Detect default top_k from model
        ref_k = 8
        for _, m in model.named_modules():
            if hasattr(m, "top_k"):
                ref_k = m.top_k
                break
            if hasattr(m, "config") and hasattr(m.config, "top_k_experts"):
                ref_k = m.config.top_k_experts
                break
        if args.k_values:
            k_values = [int(x) for x in args.k_values.split(",")]
        else:
            k_values = list(range(ref_k - 1, 0, -1))  # ref_k-1 down to 1
        # accum[k][point][layer] = {metric: (sum, count)}
        accum = {
            k: {p: defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
                for p in point_names if p not in ("residual_input", "residual_normed")}
            for k in k_values
        }
        # Rank-contribution alignment: accum_rank[rank][layer] = {metric: (sum, count)}
        # rank 1 = cos(moe_raw@k=1, residual) directly
        # rank N (2-ref_k) = contribution of expert at position N (= moe_raw@k=N - moe_raw@k=N-1)
        accum_rank = {
            rank: defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
            for rank in range(1, ref_k + 1)
        }
        # Per-layer sorted routing weights at k=8: accum_weights[layer] = (sum_of_weight_vectors, count)
        accum_weights = defaultdict(lambda: [None, 0])
        # Pairwise token-to-token cosine baseline at k=8: accum_pairwise[layer] = (sum, sum_sq, count)
        accum_pairwise = defaultdict(lambda: [0.0, 0.0, 0])

        n = len(encodings)
        for batch_start in range(0, n, args.batch_size):
            batch_end = min(batch_start + args.batch_size, n)
            batch_encs = encodings[batch_start:batch_end]

            # Pad batch
            max_len = max(e["input_ids"].shape[1] for e in batch_encs)
            pad_id = tokenizer.pad_token_id
            batch_ids = []
            batch_mask = []
            for e in batch_encs:
                ids = e["input_ids"].squeeze(0)
                seq_len = ids.shape[0]
                pad_len = max_len - seq_len
                if pad_len > 0:
                    batch_ids.append(torch.cat([torch.full((pad_len,), pad_id, dtype=ids.dtype), ids]))
                    batch_mask.append(torch.cat([torch.zeros(pad_len, dtype=torch.long), torch.ones(seq_len, dtype=torch.long)]))
                else:
                    batch_ids.append(ids)
                    batch_mask.append(torch.ones(seq_len, dtype=torch.long))

            input_ids = torch.stack(batch_ids).to(model.device)
            attention_mask = torch.stack(batch_mask).to(model.device)
            mask_float = attention_mask.float()
            bs = input_ids.shape[0]
            seq = input_ids.shape[1]

            # Shared per-token sampling across all (k, point, layer) for this batch.
            # Identical mask + identical batch-local token indices, so per-token rows can be
            # joined across (point, k) by (lang, layer, k, token_idx) later.
            if sample_rate > 0:
                n_tok_batch = int(mask_float.sum().item())
                batch_mask_sample = rng.random(n_tok_batch) < sample_rate
                batch_sampled_idx = np.flatnonzero(batch_mask_sample)
            else:
                batch_mask_sample = None
                batch_sampled_idx = None

            # k=8 reference pass
            for c in captures.values():
                c.clear()
            router_capture.clear()
            with torch.no_grad():
                model(input_ids=input_ids, attention_mask=attention_mask)

            # Save reference vectors for this batch (all points)
            ref_batch = {
                p: {l: captures[p].vectors[l].clone() for l in captures[p].vectors}
                for p in point_names
            }

            # Save router data from k=8 (entropy, concentration per token per layer)
            ref_router = {l: {k2: v.clone() for k2, v in d.items()}
                          for l, d in router_capture.data.items()}

            # Pairwise token-to-token cosine baseline at k=8 (moe_raw)
            if "moe_raw" in ref_batch:
                n_pairs_per_layer = 100
                for layer_idx, vec in ref_batch["moe_raw"].items():
                    v = vec
                    if v.dim() == 2:
                        v = v.reshape(bs, seq, -1)
                    v_flat = v.reshape(-1, v.shape[-1])
                    m_bool = mask_float.reshape(-1).bool().to(v_flat.device)
                    v_valid = v_flat[m_bool]
                    n_tok = v_valid.shape[0]
                    if n_tok >= 2:
                        n_sample = min(n_pairs_per_layer, n_tok * (n_tok - 1) // 2)
                        idx_a = torch.randint(0, n_tok, (n_sample,), device=v_valid.device)
                        idx_b = torch.randint(0, n_tok - 1, (n_sample,), device=v_valid.device)
                        idx_b[idx_b >= idx_a] += 1  # ensure different tokens
                        cos = F.cosine_similarity(v_valid[idx_a], v_valid[idx_b], dim=-1)
                        accum_pairwise[layer_idx][0] += float(cos.sum().item())
                        accum_pairwise[layer_idx][1] += float((cos ** 2).sum().item())
                        accum_pairwise[layer_idx][2] += n_sample

            # Save moe_raw per k for rank-contribution analysis
            # ref_k moe_raw is in ref_batch["moe_raw"]
            moe_raw_by_k = {ref_k: {l: ref_batch["moe_raw"][l].clone()
                                for l in ref_batch.get("moe_raw", {})}}

            # Pruned passes
            for keep_top in k_values:
                kept_sum_capture = {}  # layer_idx -> per-token kept-weight sum tensor
                if args.method == "token":
                    zero_handles = register_zeroing_hooks(model, keep_top,
                                                          post_norm_scale=args.post_norm_scale,
                                                          moe_scale=args.moe_scale,
                                                          kept_sum_capture=kept_sum_capture)
                else:
                    saved_topk = set_top_k(model, keep_top)
                    # Apply moe_scale / post_norm_scale hooks under top-k reduction too
                    extra_handles = []
                    if args.moe_scale is not None or args.post_norm_scale is not None:
                        for _, module in model.named_modules():
                            cls_name = type(module).__name__
                            if args.moe_scale is not None:
                                # Models with shared expert: scale routed experts only
                                if cls_name in ("Qwen3_5MoeSparseMoeBlock", "DeepseekV2Moe") and hasattr(module, "experts"):
                                    extra_handles.append(
                                        module.experts.register_forward_hook(MoeOutputScaleHook(args.moe_scale))
                                    )
                                elif cls_name in ("Qwen3MoeSparseMoeBlock", "Gemma4TextExperts", "GptOssMLP", "MixtralSparseMoeBlock", "OlmoeSparseMoeBlock"):
                                    extra_handles.append(
                                        module.register_forward_hook(MoeOutputScaleHook(args.moe_scale))
                                    )
                            if args.post_norm_scale is not None and cls_name == "Gemma4TextDecoderLayer" and hasattr(module, "post_feedforward_layernorm_2"):
                                extra_handles.append(
                                    module.post_feedforward_layernorm_2.register_forward_hook(
                                        PostNormScaleHook(args.post_norm_scale)
                                    )
                                )

                for c in captures.values():
                    c.clear()
                router_capture.clear()
                with torch.no_grad():
                    model(input_ids=input_ids, attention_mask=attention_mask)

                if args.method == "token":
                    for h in zero_handles:
                        h.remove()
                else:
                    restore_top_k(saved_topk)
                    for h in extra_handles:
                        h.remove()

                # Save moe_raw for this k
                if "moe_raw" in captures:
                    moe_raw_by_k[keep_top] = {
                        l: captures["moe_raw"].vectors[l].clone()
                        for l in captures["moe_raw"].vectors
                    }

                # Snapshot per-k router data (pruned-pass routing for cum_weight_at_k)
                pruned_router = {l: {k2: v.clone() for k2, v in d.items()}
                                 for l, d in router_capture.data.items()}
                # Snapshot per-token kept-weight sums (token alpha only)
                kept_sum_pruned = {l: t.clone() for l, t in kept_sum_capture.items()}

                # Compute directional shift metrics per point per layer
                for p in analysis_points:
                    for layer_idx in ref_batch[p]:
                        if layer_idx not in captures[p].vectors:
                            continue
                        ref_v = ref_batch[p][layer_idx]
                        test_v = captures[p].vectors[layer_idx]

                        # Handle shape: moe_raw might be (batch*seq, hidden) vs (batch, seq, hidden)
                        if ref_v.dim() == 2 and test_v.dim() == 2:
                            ref_v = ref_v.reshape(bs, seq, -1)
                            test_v = test_v.reshape(bs, seq, -1)

                        summary, per_token = compute_metrics(ref_v, test_v, mask_float)
                        if summary:
                            for metric_name, val in summary.items():
                                accum[keep_top][p][layer_idx][metric_name][0] += val
                                accum[keep_top][p][layer_idx][metric_name][1] += 1

                            # Stream per-token samples (wide format).
                            # Use the batch-level mask_sample so the same tokens are sampled
                            # for every (point, layer, k) and per-token joins remain valid.
                            if sample_rate > 0 and per_token is not None and batch_mask_sample is not None:
                                n_tok = per_token["cosine"].shape[0]
                                if n_tok != batch_mask_sample.shape[0]:
                                    log.warning(f"token count mismatch: per_token n={n_tok} vs batch n={batch_mask_sample.shape[0]}")
                                mask_sample = batch_mask_sample[:n_tok]
                                n_sampled = int(mask_sample.sum())
                                if n_sampled > 0:
                                    # Get router entropy/concentration for this layer
                                    r_data = ref_router.get(layer_idx, {})
                                    r_entropy = r_data.get("entropy")
                                    r_conc = r_data.get("concentration")

                                    # Router data is (batch*seq,) flat on CPU; mask same way as metrics
                                    m_bool_cpu = mask_float.reshape(-1).bool().cpu()
                                    if r_entropy is not None and r_entropy.shape[0] == m_bool_cpu.shape[0]:
                                        r_entropy_valid = r_entropy[m_bool_cpu][mask_sample].numpy()
                                        r_conc_valid = r_conc[m_bool_cpu][mask_sample].numpy()
                                    else:
                                        r_entropy_valid = np.full(n_sampled, np.nan)
                                        r_conc_valid = np.full(n_sampled, np.nan)

                                    # Post-zeroing kept-weight sum per token (the actual α the experts see)
                                    ks_t = kept_sum_pruned.get(layer_idx)
                                    if ks_t is not None and ks_t.shape[0] == m_bool_cpu.shape[0]:
                                        kept_sum_valid = ks_t[m_bool_cpu][mask_sample].numpy()
                                    else:
                                        kept_sum_valid = np.full(n_sampled, np.nan)

                                    # Cumulative softmax weight (before renormalization) on the kept top-keep_top,
                                    # using the pruned-pass router (captures cumulative depth effects).
                                    pr_data = pruned_router.get(layer_idx, {})
                                    r_pre = pr_data.get("pre_renorm_weights")
                                    if r_pre is not None and r_pre.shape[0] == m_bool_cpu.shape[0]:
                                        kk = min(keep_top, r_pre.shape[1])
                                        cum_w = r_pre[:, :kk].sum(dim=-1)
                                        cum_w_valid = cum_w[m_bool_cpu][mask_sample].numpy()
                                    else:
                                        cum_w_valid = np.full(n_sampled, np.nan)

                                    # Map each sampled position back to its global token index
                                    # within the valid-token stream of this batch.
                                    sampled_idx_arr = np.flatnonzero(mask_sample)
                                    for t_idx in range(n_sampled):
                                        row = {
                                            "lang": code,
                                            "layer": int(layer_idx),
                                            "point": p,
                                            "k": keep_top,
                                            # Compound (batch_start, token_idx) uniquely identifies
                                            # the same token across (point, k) within a language.
                                            "batch_start": int(batch_start),
                                            "token_idx": int(sampled_idx_arr[t_idx]),
                                            "cosine": float(per_token["cosine"][mask_sample][t_idx]),
                                            "norm_ratio": float(per_token["norm_ratio"][mask_sample][t_idx]),
                                            "projection": float(per_token["projection"][mask_sample][t_idx]),
                                            "residual_frac": float(per_token["residual_frac"][mask_sample][t_idx]),
                                            "ref_norm": float(per_token["ref_norm"][mask_sample][t_idx]),
                                            "entropy": float(r_entropy_valid[t_idx]),
                                            "concentration": float(r_conc_valid[t_idx]),
                                            "cum_weight_at_k": float(cum_w_valid[t_idx]),
                                            "kept_weight_sum": float(kept_sum_valid[t_idx]),
                                        }
                                        token_rows.append(row)

            # Rank-contribution alignment with residual
            if "residual_input" in ref_batch and "moe_raw" in ref_batch:

                def rank_align(contrib_vec, resid_vec, mask_flat):
                    """Compute cos(contrib, resid) and contrib norm, handling devices."""
                    if contrib_vec.dim() == 2:
                        contrib_vec = contrib_vec.reshape(bs, seq, -1)
                    if resid_vec.dim() == 2:
                        resid_vec = resid_vec.reshape(bs, seq, -1)
                    c_flat = contrib_vec.reshape(-1, contrib_vec.shape[-1])
                    r_flat = resid_vec.reshape(-1, resid_vec.shape[-1]).to(c_flat.device)
                    m = mask_flat.to(c_flat.device)
                    c_flat, r_flat = c_flat[m], r_flat[m]
                    if c_flat.shape[0] == 0:
                        return None, None
                    c_norm = c_flat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    r_norm = r_flat.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    cos = ((c_flat / c_norm) * (r_flat / r_norm)).sum(dim=-1)
                    return float(cos.mean().item()), float(c_norm.squeeze(-1).mean().item())

                mask_bool = mask_float.reshape(-1).bool()

                for rank in range(1, ref_k + 1):
                    if rank == 1:
                        if 1 not in moe_raw_by_k:
                            continue
                        for layer_idx in ref_batch["residual_input"]:
                            if layer_idx not in moe_raw_by_k[1]:
                                continue
                            result = rank_align(
                                moe_raw_by_k[1][layer_idx],
                                ref_batch["residual_input"][layer_idx],
                                mask_bool,
                            )
                            if result[0] is not None:
                                cos_val, norm_val = result
                                accum_rank[1][layer_idx]["cos_residual"][0] += cos_val
                                accum_rank[1][layer_idx]["cos_residual"][1] += 1
                                accum_rank[1][layer_idx]["contrib_norm"][0] += norm_val
                                accum_rank[1][layer_idx]["contrib_norm"][1] += 1
                    else:
                        k_upper = rank
                        k_lower = rank - 1
                        if k_upper not in moe_raw_by_k or k_lower not in moe_raw_by_k:
                            continue
                        for layer_idx in ref_batch["residual_input"]:
                            if layer_idx not in moe_raw_by_k[k_upper] or layer_idx not in moe_raw_by_k[k_lower]:
                                continue
                            upper = moe_raw_by_k[k_upper][layer_idx]
                            lower = moe_raw_by_k[k_lower][layer_idx]
                            if upper.dim() == 2:
                                upper = upper.reshape(bs, seq, -1)
                                lower = lower.reshape(bs, seq, -1)
                            contrib = upper - lower
                            result = rank_align(
                                contrib,
                                ref_batch["residual_input"][layer_idx],
                                mask_bool,
                            )
                            if result[0] is not None:
                                cos_val, norm_val = result
                                accum_rank[rank][layer_idx]["cos_residual"][0] += cos_val
                                accum_rank[rank][layer_idx]["cos_residual"][1] += 1
                                accum_rank[rank][layer_idx]["contrib_norm"][0] += norm_val
                                accum_rank[rank][layer_idx]["contrib_norm"][1] += 1

            # Accumulate sorted routing weights at k=8 per layer
            for layer_idx, rdata in ref_router.items():
                w = rdata.get("weights")  # (n_tokens_flat, top_k)
                if w is None:
                    continue
                w_masked = w[mask_float.reshape(-1).bool().cpu()]  # exclude padding
                w_mean = w_masked.mean(dim=0).numpy()  # (top_k,) mean weight per rank
                if accum_weights[layer_idx][0] is None:
                    accum_weights[layer_idx][0] = w_mean
                else:
                    accum_weights[layer_idx][0] = accum_weights[layer_idx][0] + w_mean
                accum_weights[layer_idx][1] += 1

            # Free batch vectors
            del ref_batch, ref_router, moe_raw_by_k

        # Aggregate into per-layer means
        lang_result = {
            "language": lang_info["name"],
            "flores_code": code,
            "metrics": {},
            "rank_alignment": {},
        }

        metric_names = ["cosine", "norm_ratio", "projection", "residual_frac", "ref_norm"]

        for keep_top in k_values:
            k_result = {}
            for p in analysis_points:
                layer_metrics = {}
                for layer_idx in sorted(accum[keep_top][p].keys()):
                    lm = {}
                    for metric_name, (s, c) in accum[keep_top][p][layer_idx].items():
                        lm[metric_name] = round(s / c, 6) if c > 0 else None
                    layer_metrics[int(layer_idx)] = lm

                all_layers = {}
                for metric_name in metric_names:
                    vals = [lm[metric_name] for lm in layer_metrics.values()
                            if lm.get(metric_name) is not None]
                    all_layers[metric_name] = round(np.mean(vals), 6) if vals else None

                k_result[p] = {
                    "layer_mean": all_layers,
                    "per_layer": layer_metrics,
                }

            lang_result["metrics"][f"k{keep_top}"] = k_result

        # Aggregate rank alignment
        for rank in range(1, ref_k + 1):
            rank_layers = {}
            for layer_idx in sorted(accum_rank[rank].keys()):
                rl = {}
                for metric_name, (s, c) in accum_rank[rank][layer_idx].items():
                    rl[metric_name] = round(s / c, 6) if c > 0 else None
                rank_layers[int(layer_idx)] = rl

            layer_mean = {}
            for metric_name in ["cos_residual", "contrib_norm"]:
                vals = [rl[metric_name] for rl in rank_layers.values()
                        if rl.get(metric_name) is not None]
                layer_mean[metric_name] = round(np.mean(vals), 6) if vals else None

            lang_result["rank_alignment"][f"rank{rank}"] = {
                "layer_mean": layer_mean,
                "per_layer": rank_layers,
            }

        # Aggregate sorted routing weights per layer
        weight_profile = {}
        for layer_idx in sorted(accum_weights.keys()):
            w_sum, cnt = accum_weights[layer_idx]
            if cnt > 0 and w_sum is not None:
                weight_profile[int(layer_idx)] = [round(float(v), 6) for v in (w_sum / cnt)]
        # Layer-mean weight profile
        if weight_profile:
            stacked = np.array(list(weight_profile.values()))
            lang_result["weight_profile"] = {
                "layer_mean": [round(float(v), 6) for v in stacked.mean(axis=0)],
                "per_layer": weight_profile,
            }

        # Pairwise baseline
        pairwise = {}
        for layer_idx in sorted(accum_pairwise.keys()):
            s, s2, c = accum_pairwise[layer_idx]
            if c > 0:
                mean = s / c
                std = np.sqrt(max(0, s2 / c - mean ** 2))
                pairwise[int(layer_idx)] = {"mean": round(mean, 6), "std": round(std, 6), "n": c}
        if pairwise:
            pw_means = [v["mean"] for v in pairwise.values()]
            lang_result["pairwise_baseline"] = {
                "layer_mean": round(float(np.mean(pw_means)), 6),
                "per_layer": pairwise,
            }

        results.append(lang_result)
        elapsed = time.time() - lang_start

        # Print summary
        for p in analysis_points:
            k4 = lang_result["metrics"].get("k4", {}).get(p, {}).get("layer_mean", {})
            if k4:
                log.info(f"  {p} k=4: cos={k4.get('cosine','?'):.4f} "
                         f"norm={k4.get('norm_ratio','?'):.4f} "
                         f"proj={k4.get('projection','?'):.4f} "
                         f"resid={k4.get('residual_frac','?'):.4f} "
                         f"ref_norm={k4.get('ref_norm','?'):.1f}")
        # Print rank alignment summary
        rank_cos = []
        for rank in range(1, ref_k + 1):
            ra = lang_result["rank_alignment"].get(f"rank{rank}", {}).get("layer_mean", {})
            c = ra.get("cos_residual")
            norm = ra.get("contrib_norm")
            if c is not None:
                rank_cos.append(f"r{rank}={c:.3f}(n={norm:.1f})")
        if rank_cos:
            log.info(f"  rank-resid cos: {' '.join(rank_cos)}")
        # Print weight profile
        pw = lang_result.get("pairwise_baseline", {}).get("layer_mean")
        if pw is not None:
            log.info(f"  pairwise baseline: {pw:.4f}")
        wp = lang_result.get("weight_profile", {}).get("layer_mean")
        if wp:
            log.info(f"  weights: {' '.join(f'w{i+1}={v:.3f}' for i, v in enumerate(wp))}")
        log.info(f"  {lang_info['name']}: {elapsed:.1f}s")

    for h in capture_handles:
        h.remove()

    # Flush per-token data to parquet
    if token_rows and token_parquet_path:
        df = pd.DataFrame(token_rows)
        df.to_parquet(token_parquet_path, index=False)
        log.info(f"Saved {len(df)} per-token rows to {token_parquet_path}")

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="results/norms")
    parser.add_argument("--output_name", type=str, default=None,
                        help="output file stem (default: model name, lower-cased)")
    parser.add_argument("--languages_file", type=str, default="configs/languages.json")
    parser.add_argument("--lang_subset", type=str, default="all")
    parser.add_argument("--dataset_name", type=str, default="openlanguagedata/flores_plus")
    parser.add_argument("--dataset_split", type=str, default="devtest")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--sample_rate", type=float, default=0.10,
                        help="Fraction of tokens to stream to parquet (0=disable, 0.10=10%%)")
    parser.add_argument("--method", type=str, default="topk", choices=["topk", "token"],
                        help="topk: top-k reduction (renormalised over r experts); "
                             "token: token alpha (zero the gate weights outside the top r)")
    parser.add_argument("--post_norm_scale", type=float, default=None,
                        help="Scale factor applied after the post-MoE RMSNorm (Gemma4)")
    parser.add_argument("--moe_scale", type=float, default=None,
                        help="Scale factor applied to the MoE output (Qwen3, Qwen3.5, Olmoe, ...)")
    parser.add_argument("--k_values", type=str, default=None,
                        help="Comma-separated k values to test (e.g. '2,1'). Defaults to ref_k-1...1")
    args = parser.parse_args()
    if args.output_name is None:
        args.output_name = args.model_name.split("/")[-1].lower().replace("-", "_")

    log.info(f"Loading {args.model_name}...")
    # DeepSeek V2 Lite custom code has broken imports; use built-in transformers support
    use_remote_code = "DeepSeek-V2" not in args.model_name
    # gpt-oss has lm_head zeroing bug with device_map="auto"; load on single GPU instead
    if "gpt-oss" in args.model_name.lower():
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, dtype=torch.bfloat16, trust_remote_code=use_remote_code
        ).to("cuda:0")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, dtype=torch.bfloat16, device_map="auto", trust_remote_code=use_remote_code
        )
    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=use_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    results = run_analysis(model, tokenizer, args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{args.output_name}.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    log.info(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
