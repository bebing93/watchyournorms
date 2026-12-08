"""Token alpha for Gemma4 (l1 + RMSNorm MoE).

Gemma4 passes the routed-expert sum through ``post_feedforward_layernorm_2``
(RMSNorm) before adding it to the shared MLP branch, so simply zeroing the gate
weights outside the top-r set (as done for Qwen3/Qwen3.5) is washed out by the
RMSNorm. Instead, the per-token token-alpha factor

    alpha_t = sum_{S_r} w / sum_{S_k} w

is applied *after* ``post_feedforward_layernorm_2`` (Eq. "Norm(.)" in Sec. 5).

``w`` are the gate weights returned by ``Gemma4TextRouter`` (top-k, l1-normalised,
then multiplied by ``per_expert_scale``); the top-r subset is the first r columns
(``torch.topk`` order = descending router probability).
"""
import logging

log = logging.getLogger(__name__)


class ZeroAndRecordHook:
    """Forward hook on Gemma4TextRouter: zero gates beyond top-r, store alpha_t."""

    def __init__(self, keep_top):
        self.keep_top = keep_top
        self.last_scale = None

    def __call__(self, module, input, output):
        router_probs, router_scores, router_indices = output
        if router_scores.shape[1] > self.keep_top:
            full_sum = router_scores.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            kept_sum = router_scores[:, : self.keep_top].sum(dim=-1, keepdim=True)
            self.last_scale = kept_sum / full_sum  # (n_tokens, 1)
            router_scores = router_scores.clone()
            router_scores[:, self.keep_top:] = 0.0
        else:
            self.last_scale = None
        return router_probs, router_scores, router_indices


class PostNormTokenScaleHook:
    """Forward hook on post_feedforward_layernorm_2: multiply by alpha_t."""

    def __init__(self, router_hook):
        self.router_hook = router_hook

    def __call__(self, module, input, output):
        scale = self.router_hook.last_scale
        if scale is None:
            return output
        if output.dim() == 3:
            scale = scale.view(output.shape[0], output.shape[1], 1)
        return output * scale.to(output.device, output.dtype)


def register_gemma4_token_alpha(model, keep_top):
    """Register token-alpha hooks on every Gemma4 MoE layer; returns hook handles."""
    hooks = []
    for _, layer in model.named_modules():
        if type(layer).__name__ != "Gemma4TextDecoderLayer" or not hasattr(layer, "router"):
            continue
        rh = ZeroAndRecordHook(keep_top)
        hooks.append(layer.router.register_forward_hook(rh))
        hooks.append(layer.post_feedforward_layernorm_2.register_forward_hook(PostNormTokenScaleHook(rh)))
    log.info(f"Registered Gemma4 token-alpha hooks on {len(hooks) // 2} layers (r={keep_top})")
    return hooks
