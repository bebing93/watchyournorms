#!/usr/bin/env python3
"""Appendix "Robustness of Multilingual Gap" (tab:gap_3task_intersection).

T5-T1 retention gap (pp) on Belebele + Translation + GlobalMMLU, restricted to
the 39 languages covered by GlobalMMLU (all also in Belebele / Flores+). Per-language retention is the mean
over the three tasks; tiers are averaged per language. Qwen3 is additionally
restricted to its supported languages and r=2 is omitted (collapse).
"""
import numpy as np

from paths import TABLE_DIR, TEXT_DIR
from plot_retention_interventions import (
    per_lang_retention, QWEN3_SUPPORTED, CFG,
)
from retention_helpers import FC2TIER

TASKS = ["belebele", "translation", "mmlu"]
KS = [7, 6, 5, 4, 3, 2]
COLUMNS = [  # (model, condition, header)
    ("qwen3", "topk", "Std"), ("qwen3", "global", r"Glo $\alpha$"), ("qwen3", "token", r"Tok $\alpha$"),
    ("qwen35", "topk", "Std"), ("qwen35", "global", r"Glo $\alpha$"), ("qwen35", "token", r"Tok $\alpha$"),
    ("gemma4", "topk", "Std"), ("gemma4", "global", r"Glo $\alpha$"),
]
SKIP = {("qwen3", 2)}


def intersection_langs():
    """The 39 GlobalMMLU languages (all of them are also in Belebele/Flores+).
    A language with a missing translation result is averaged over the
    remaining two tasks."""
    return {l["flores_code"] for l in CFG if l.get("mmlu_code")}


def gap(model, cond, k, langs):
    pl = per_lang_retention(model, cond, k, tasks=TASKS)
    tiers = {}
    for fc, r in pl.items():
        if fc not in langs:
            continue
        if model == "qwen3" and fc not in QWEN3_SUPPORTED:
            continue
        tiers.setdefault(FC2TIER.get(fc), []).append(r)
    if not tiers.get(5) or not tiers.get(1):
        return None
    return (np.mean(tiers[5]) - np.mean(tiers[1])) * 100


def main():
    langs = intersection_langs()
    print(f"{len(langs)} languages covered by Belebele, Translation and GlobalMMLU")
    rows = []
    for k in KS:
        cells = []
        for model, cond, _ in COLUMNS:
            v = None if (model, k) in SKIP else gap(model, cond, k, langs)
            cells.append(f"{v:4.1f}" if v is not None else " -- ")
        rows.append((k, cells))

    plain = ["r | " + " | ".join(f"{m}:{c}" for m, c, _ in COLUMNS)]
    plain += [f"{k} | " + " | ".join(c) for k, c in rows]
    print("\n".join(plain))

    tex = [r"\begin{tabular}{l ccc ccc cc}", r"\toprule",
           r" & \multicolumn{3}{c}{\textbf{Qwen3}} & \multicolumn{3}{c}{\textbf{Qwen3.5}} & \multicolumn{2}{c}{\textbf{Gemma4}} \\",
           r"\cmidrule(lr){2-4} \cmidrule(lr){5-7} \cmidrule(lr){8-9}",
           r"\textbf{r} & " + " & ".join(h for _, _, h in COLUMNS) + r" \\", r"\midrule"]
    tex += [f"{k} & " + " & ".join(c) + r" \\" for k, c in rows]
    tex += [r"\bottomrule", r"\end{tabular}"]
    (TABLE_DIR / "gap_3task_intersection.tex").write_text("\n".join(tex) + "\n")
    (TEXT_DIR / "gap_3task_intersection.txt").write_text("\n".join(plain) + "\n")
    print(f"Wrote {TABLE_DIR / 'gap_3task_intersection.tex'}")


if __name__ == "__main__":
    main()
