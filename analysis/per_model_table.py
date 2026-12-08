#!/usr/bin/env python3
"""Per-model retention tables with three methods side-by-side per table:
  - Standard top-k reduction ("topk")
  - Global alpha ("global")
  - Token alpha ("token")

Layout per table: one model. Three multicolumn blocks (one per method).
Each block has Ret_k for k=7..2. Rows: T5..T1 with per-language rows underneath, then Avg.

Aggregation matches main_table.py:
  per-task pruned/baseline -> per-lang mean over available tasks -> per-tier mean.
Qwen3 is restricted to its 73 supported languages.

CLI:
  --tasks 5    -> all 5 tasks (default)
  --tasks bt   -> Belebele + Translation only
Both options share the same code path; the second writes to a separate .tex file.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np

from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG  # noqa: F401
sys.path.insert(0, str(ROOT / "analysis"))
from plot_retention_interventions import (
    files_for, _bel, _mmlu, _xstory, _trans,
    QWEN3_SUPPORTED, NAME2FC, ALPHA_BY_K, KS,
)

CFG = json.load(open(ROOT / "configs/languages.json"))
FC2NAME = {l["flores_code"]: l["name"] for l in CFG}
agg = TIER_AGG
FC2TIER = {NAME2FC.get(n): info["tier"]
           for n, info in agg["languages"].items() if NAME2FC.get(n)}

MODELS = [
    ("qwen3",  "Qwen3-30B-A3B",   True,  ("topk", "global", "token")),
    ("qwen35", "Qwen3.5-35B-A3B", False, ("topk", "global", "token")),
    ("gemma4", "Gemma4-26B-A4B",  False, ("topk", "global")),  # no Token α
]

METHOD_LABELS = {
    "topk": "Standard",
    "global": r"Global $\alpha$",
    "token": r"Token $\alpha$",
}

KS_RET = [7, 6, 5, 4, 3, 2]
TIERS = [(5, "T5"), (4, "T4"), (3, "T3"), (2, "T2"), (1, "T1"), (None, "Avg")]


TASK_LOADERS_ALL = [
    ("belebele",    lambda fp: _bel(fp[0])),
    ("mmlu",        lambda fp: _mmlu(fp[1])),
    ("xcopa",       lambda fp: _xstory(fp[2], "xcopa_")),
    ("xstorycloze", lambda fp: _xstory(fp[2], "xstorycloze_")),
    ("translation", lambda fp: _trans(fp[3])),
]
TASK_LOADERS_BT = [
    ("belebele",    lambda fp: _bel(fp[0])),
    ("translation", lambda fp: _trans(fp[3])),
]


def lang_retention(model, cond, k, loaders):
    """Per-lang retention: per-task pruned/baseline ratio, mean across available tasks."""
    fb = files_for(model, "topk", 8)
    fp = files_for(model, cond, k)
    per_lang = {}
    for _, load in loaders:
        base = load(fb); pruned = load(fp)
        for fc, vb in base.items():
            if vb is None or vb <= 0: continue
            vp = pruned.get(fc)
            if vp is None: continue
            per_lang.setdefault(fc, []).append(vp / vb)
    return {fc: float(np.mean(rs)) for fc, rs in per_lang.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", choices=["5", "bt"], default="5")
    args = ap.parse_args()
    loaders = TASK_LOADERS_ALL if args.tasks == "5" else TASK_LOADERS_BT
    suffix = "5task" if args.tasks == "5" else "beltrans"

    out_tex = TABLE_DIR / f"per_model_table_methods_{suffix}.tex"
    out_tex.parent.mkdir(parents=True, exist_ok=True)
    out_txt = TEXT_DIR / f"per_model_table_methods_{suffix}.txt"

    plain = []
    tex = []
    for mkey, mlabel, restrict, methods in MODELS:
        # Compute per-language retention for each method × k
        # cache: per (method, k) -> {fc: retention}
        cache = {(m, k): lang_retention(mkey, m, k, loaders) for m in methods for k in KS_RET}

        def tier_mean(method, k, tier_id):
            d = cache[(method, k)]
            vals = []
            for fc, v in d.items():
                if restrict and fc not in QWEN3_SUPPORTED: continue
                if tier_id is not None and FC2TIER.get(fc) != tier_id: continue
                vals.append(v)
            return float(np.mean(vals)) * 100 if vals else None

        # Per-tier baseline ordering for per-lang rows (sort by k=8 abs)
        per_lang_baseline = {}
        for _, load in loaders:
            for fc, v in load(files_for(mkey, "topk", 8)).items():
                if v is None: continue
                per_lang_baseline.setdefault(fc, []).append(v)
        per_lang_baseline = {fc: np.mean(vs) for fc, vs in per_lang_baseline.items()}

        tier_langs = {}
        for tier_id, _ in TIERS:
            if tier_id is None: continue
            fcs = []
            for fc, v in per_lang_baseline.items():
                if restrict and fc not in QWEN3_SUPPORTED: continue
                if FC2TIER.get(fc) != tier_id: continue
                fcs.append((fc, v))
            fcs.sort(key=lambda x: -x[1])
            tier_langs[tier_id] = [fc for fc, _ in fcs]

        # Plain
        plain.append(f"\n=== {mlabel} (tasks: {args.tasks}) ===")
        hdr = f"{'Tier/Lang':<14} | " + " | ".join(
            f"{METHOD_LABELS[m]:<{6*len(KS_RET)+5}}" for m in methods)
        plain.append(hdr)
        sub = " | ".join(" ".join(f"Ret{k}".rjust(6) for k in KS_RET) for _ in methods)
        plain.append(f"{'':<14} | " + sub)
        for tier_id, tlabel in TIERS:
            row_cells = []
            for m in methods:
                row_cells.append(" ".join(
                    (f"{tier_mean(m, k, tier_id):>6.1f}" if tier_mean(m, k, tier_id) is not None else "    --")
                    for k in KS_RET))
            plain.append(f"{tlabel:<14} | " + " | ".join(row_cells))
            if tier_id is None: continue
            for fc in tier_langs.get(tier_id, []):
                cells = []
                for m in methods:
                    cs = []
                    for k in KS_RET:
                        v = cache[(m, k)].get(fc)
                        cs.append(f"{v*100:>6.1f}" if v is not None else "    --")
                    cells.append(" ".join(cs))
                name = FC2NAME.get(fc, fc)[:13]
                plain.append(f"  {name:<12} | " + " | ".join(cells))

        # LaTeX
        ncols_per_method = len(KS_RET)
        ncols_total = 1 + ncols_per_method * len(methods)
        tex.append(r"\begin{table*}[t]")
        tex.append(r"\centering")
        tex.append(r"\small")
        tex.append(r"\begin{tabular}{l" + "r" * (ncols_per_method * len(methods)) + "}")
        tex.append(r"\toprule")
        mc = " & ".join(rf"\multicolumn{{{ncols_per_method}}}{{c}}{{{METHOD_LABELS[m]}}}"
                        for m in methods)
        tex.append(r" & " + mc + r" \\")
        cm = " ".join(
            rf"\cmidrule(lr){{{2 + i * ncols_per_method}-{1 + (i + 1) * ncols_per_method}}}"
            for i in range(len(methods)))
        tex.append(cm)
        hdr_cells = " & ".join(" & ".join(rf"Ret$_{k}$" for k in KS_RET) for _ in methods)
        tex.append(r"\textbf{Tier/Language} & " + hdr_cells + r" \\")
        tex.append(r"\midrule")
        for tier_id, tlabel in TIERS:
            if tier_id is None:
                tex.append(r"\midrule")
            cells = []
            for m in methods:
                for k in KS_RET:
                    v = tier_mean(m, k, tier_id)
                    cells.append(f"{v:.1f}" if v is not None else "--")
            tex.append(rf"\textbf{{{tlabel}}} & " + " & ".join(cells) + r" \\")
            if tier_id is None: continue
            for fc in tier_langs.get(tier_id, []):
                cells = []
                for m in methods:
                    for k in KS_RET:
                        v = cache[(m, k)].get(fc)
                        cells.append(f"{v*100:.1f}" if v is not None else "--")
                tex.append(rf"\quad {FC2NAME.get(fc, fc)} & " + " & ".join(cells) + r" \\")
        tex.append(r"\bottomrule")
        tex.append(r"\end{tabular}")
        task_caption = ("Belebele + MMLU + XCOPA + XStoryCloze + Translation"
                        if args.tasks == "5" else "Belebele + Translation")
        method_caption = ("top-$k$ reduction, global $\\alpha$, and "
                          "token $\\alpha$")
        if "token" not in methods:
            method_caption = "top-$k$ reduction and global $\\alpha$"
        tex.append(rf"\caption{{{mlabel}: per-tier and per-language retention (\%) at "
                   rf"$k{{=}}7..2$ under three methods ({method_caption}). "
                   rf"Aggregated over {task_caption}. "
                   + ("Qwen3 restricted to its 73 supported languages." if restrict else "")
                   + r"}")
        tex.append(rf"\label{{tab:retention_{suffix}_{mkey}}}")
        tex.append(r"\end{table*}")
        tex.append("")

    out_txt.write_text("\n".join(plain) + "\n")
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote {out_txt}")
    print(f"Wrote {out_tex}")


if __name__ == "__main__":
    main()
