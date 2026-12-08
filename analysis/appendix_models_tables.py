#!/usr/bin/env python3
"""Appendix "Results for Mixtral, GPT-OSS, Olmoe" (tab:mixtral_belebele_eng,
tab:gptoss_belebele_eng, tab:olmoe_belebele_eng).

Inputs (all English-only, produced by scripts/appendix/*.sh):
  results/belebele_eng/{mixtral,olmoe}_topk_r{r}.json      top-k reduction (lm-eval, acc)
  results/belebele_eng/mixtral_token_r{r}.json              token alpha
  results/belebele_eng/gptoss_{topk,token}_r{r}.json        generative Belebele (exact match)
  results/belebele_eng/olmoe_global_r{r}_alpha{a}.json      global alpha
  results/norms_appendix/{mixtral,gptoss}.json              MoE/residual norm ratio
  results/global_alpha_grid/alpha_{a}/olmoe*                Olmoe alpha grid (alpha >= 1)
"""
import json

import numpy as np
import pandas as pd

from paths import (TABLE_DIR, TEXT_DIR, NORMS_APPENDIX, GLOBAL_ALPHA_GRID,
                   alpha_dirs, result_path)
from norm_overshoot_table import (
    aggregate, per_lang_layer_ratio_at_k, per_lang_layer_ratio_unpruned,
)



def bel(model, method, r, alpha=None):
    return result_path("belebele_eng", model, method, r, alpha)


def acc(path):
    if not path.exists():
        return None
    d = json.load(open(path))
    d = d.get("results", d)
    v = next(iter(d.values()))
    for key in ("acc,none", "exact_match,letter-extract"):
        if key in v:
            return 100.0 * v[key]
    raise KeyError(f"no accuracy field in {path}")


def norm_ratios(p):
    """{r: (ratio, overshoot)} incl. the unreduced reference (overshoot 1)."""
    if not p.exists():
        return {}
    d = json.load(open(p))
    ref = aggregate(per_lang_layer_ratio_unpruned(d))
    out = {"ref": (ref, 1.0)}
    for k_key in d[0]["metrics"]:
        r = aggregate(per_lang_layer_ratio_at_k(d, k_key))
        out[int(k_key[1:])] = (r, r / ref)
    return out


def olmoe_alpha(k, min_alpha=1.0):
    """Median-cosine (after_residual) optimum over the alpha >= 1 grid."""
    best, best_v = None, -np.inf
    for a_str, p in alpha_dirs(GLOBAL_ALPHA_GRID, "olmoe").items():
        a = float(a_str)
        if a < min_alpha:
            continue
        df = pd.read_parquet(p, columns=["point", "k", "cosine"])
        v = df[(df.point == "after_residual") & (df.k == k)].cosine.median()
        if v > best_v:
            best, best_v = a, v
    return best


def fmt(x, spec):
    return "-" if x is None else format(x, spec)


def table(name, ref_r, rs, std_fn, int_fn, ratios, with_alpha=False):
    base = std_fn(ref_r)
    lines = []
    for r in [ref_r] + rs:
        s = std_fn(r)
        ret = 100 * s / base if (s is not None and base) else None
        rat, over = ratios.get("ref" if r == ref_r else r, (None, None))
        if r == ref_r:
            iv = (None, None, None) if with_alpha else (None, None)
        else:
            iv = int_fn(r)
        if with_alpha:
            a, ia = iv[0], iv[1]
            iret = 100 * ia / base if (ia is not None and base) else None
            cells = [fmt(s, ".1f"), fmt(ret, ".1f"), fmt(a, ".2f"), fmt(ia, ".1f"), fmt(iret, ".1f")]
        else:
            ia = iv[0]
            iret = 100 * ia / base if (ia is not None and base) else None
            cells = [fmt(s, ".1f"), fmt(ret, ".1f"), fmt(ia, ".1f"), fmt(iret, ".1f")]
        cells += [fmt(rat, ".3f"), fmt(over, ".3f")]
        lines.append(f"{r} & " + " & ".join(cells) + r" \\")
    return name, lines


def main():
    blocks = []

    # Mixtral: top-2 of 8, token alpha at r=1.
    blocks.append(table(
        "mixtral", 2, [1],
        std_fn=lambda r: acc(bel("mixtral", "topk", r)),
        int_fn=lambda r: (acc(bel("mixtral", "token", r)), None),
        ratios=norm_ratios(NORMS_APPENDIX / "mixtral.json"),
    ))

    # GPT-OSS: softmax over top-4, generative Belebele.
    blocks.append(table(
        "gptoss", 4, [3, 2, 1],
        std_fn=lambda r: acc(bel("gptoss", "topk", r)),
        int_fn=lambda r: (acc(bel("gptoss", "token", r)), None),
        ratios=norm_ratios(NORMS_APPENDIX / "gptoss.json"),
    ))

    # Olmoe: no renormalisation, global alpha >= 1.
    def olmoe_int(r):
        a = olmoe_alpha(r)
        if a is None:
            return (None, None, None)
        # alpha = 1 is the standard forward pass (result_path returns the top-k file)
        return (a, acc(bel("olmoe", "global", r, a)), None)

    blocks.append(table(
        "olmoe", 8, [7, 6, 5, 4, 3, 2],
        std_fn=lambda r: acc(bel("olmoe", "topk", r)),
        int_fn=olmoe_int,
        ratios=norm_ratios(GLOBAL_ALPHA_GRID / "alpha_1.00" / "olmoe.json"),
        with_alpha=True,
    ))

    text = []
    for name, lines in blocks:
        text.append(f"% {name}: r & Std Abs & Std Ret & [alpha &] Int Abs & Int Ret & MoE/Res & Over.")
        text.extend(lines)
        text.append("")
        (TABLE_DIR / f"appendix_{name}_belebele_eng_rows.tex").write_text("\n".join(lines) + "\n")
    out = "\n".join(text)
    print(out)
    (TEXT_DIR / "appendix_models_tables.txt").write_text(out)


if __name__ == "__main__":
    main()
