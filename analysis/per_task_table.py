#!/usr/bin/env python3
"""Per-(model, task) retention tables with three methods side-by-side per table:
  - Standard top-k reduction ("topk")
  - Global alpha ("global")
  - Token alpha ("token")
Restricted to k=4..2 (the aggressive-pruning regime).
Gemma4 has only top-k reduction + Global alpha (no Token alpha).

Aggregation per (model, task, method, k):
  per-lang retention = pruned/baseline (single-task, no cross-task averaging)
  per-tier mean over languages (with Qwen3 73-lang filter where applicable)
Rows: T5..T1 + Avg, with per-language rows under each tier (sorted by k=8 abs).

Writes tables/per_task_model_table_methods.tex and a plain-text cache.
"""
import json, re, sys
from pathlib import Path
import numpy as np

from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG  # noqa: F401
sys.path.insert(0, str(ROOT / "analysis"))
from plot_retention_interventions import (
    files_for, _bel, _mmlu, _xstory, _trans, QWEN3_SUPPORTED, NAME2FC,
)

CFG = json.load(open(ROOT / "configs/languages.json"))
FC2NAME = {l["flores_code"]: l["name"] for l in CFG}
agg = TIER_AGG
FC2TIER = {NAME2FC.get(n): info["tier"]
           for n, info in agg["languages"].items() if NAME2FC.get(n)}

MODELS = [
    ("qwen3",  "Qwen3-30B-A3B",   True,  ("topk", "global", "token")),
    ("qwen35", "Qwen3.5-35B-A3B", False, ("topk", "global", "token")),
    ("gemma4", "Gemma4-26B-A4B",  False, ("topk", "global")),
]

TASKS = [
    ("Belebele",    lambda fp: _bel(fp[0])),
    ("MMLU",        lambda fp: _mmlu(fp[1])),
    ("XCOPA",       lambda fp: _xstory(fp[2], "xcopa_")),
    ("XStoryCloze", lambda fp: _xstory(fp[2], "xstorycloze_")),
    ("Translation", lambda fp: _trans(fp[3])),
]

METHOD_LABELS = {
    "topk": "Standard",
    "global": r"Global $\alpha$",
    "token": r"Token $\alpha$",
}

KS_RET = [4, 3, 2]   # pruned ks shown as (abs, Ret) pairs
K_REF = 8            # baseline absolute column at the left of each method block
TIERS = [(5, "T5"), (4, "T4"), (3, "T3"), (2, "T2"), (1, "T1"), (None, "Avg")]


def single_task_retention(model, cond, k, loader):
    fb = files_for(model, "topk", 8)
    fp = files_for(model, cond, k)
    base = loader(fb); pruned = loader(fp)
    out = {}
    for fc, vb in base.items():
        if vb is None or vb <= 0: continue
        vp = pruned.get(fc)
        if vp is None: continue
        out[fc] = vp / vb
    return out


def single_task_abs(model, cond, k, loader):
    """Per-lang absolute task score at (model, method, k).
    At k=8 every method reduces to the unpruned forward, so we read the top-k files."""
    fp = files_for(model, "topk" if k == 8 else cond, k)
    return {fc: v for fc, v in loader(fp).items() if v is not None}


def main():
    out_txt = TEXT_DIR / "per_task_model_table_methods.txt"
    out_tex = TABLE_DIR / "per_task_model_table_methods.tex"
    out_tex.parent.mkdir(parents=True, exist_ok=True)

    plain, tex = [], []

    for mkey, mlabel, restrict, methods in MODELS:
        for tname, loader in TASKS:
            fb = files_for(mkey, "topk", 8)
            base = loader(fb)
            if restrict:
                base = {fc: v for fc, v in base.items() if fc in QWEN3_SUPPORTED}
            if not base:
                continue

            cache_ret = {(m, k): single_task_retention(mkey, m, k, loader)
                         for m in methods for k in KS_RET}
            cache_abs = {(m, k): single_task_abs(mkey, m, k, loader)
                         for m in methods for k in KS_RET + [K_REF]}

            def tier_mean(d, tier_id, scale=100.0):
                vals = []
                for fc, v in d.items():
                    if restrict and fc not in QWEN3_SUPPORTED: continue
                    if tier_id is not None and FC2TIER.get(fc) != tier_id: continue
                    vals.append(v)
                return float(np.mean(vals)) * scale if vals else None

            def method_row_cells(method, tier_id, *, latex):
                """Per-method cells: k=8 abs, then for each k in KS_RET: abs, Ret."""
                cells = []
                v8 = tier_mean(cache_abs[(method, K_REF)], tier_id)
                cells.append(f"{v8:.1f}" if v8 is not None else "--")
                for k in KS_RET:
                    va = tier_mean(cache_abs[(method, k)], tier_id)
                    vr = tier_mean(cache_ret[(method, k)], tier_id)
                    cells.append(f"{va:.1f}" if va is not None else "--")
                    cells.append(f"{vr:.1f}" if vr is not None else "--")
                return cells

            def method_row_cells_lang(method, fc):
                v8 = cache_abs[(method, K_REF)].get(fc)
                cells = [f"{v8*100:.1f}" if v8 is not None else "--"]
                for k in KS_RET:
                    va = cache_abs[(method, k)].get(fc)
                    vr = cache_ret[(method, k)].get(fc)
                    cells.append(f"{va*100:.1f}" if va is not None else "--")
                    cells.append(f"{vr*100:.1f}" if vr is not None else "--")
                return cells

            tier_langs = {}
            for tier_id, _ in TIERS:
                if tier_id is None: continue
                fcs = sorted(
                    [(fc, v) for fc, v in base.items() if FC2TIER.get(fc) == tier_id],
                    key=lambda x: -x[1],
                )
                tier_langs[tier_id] = [fc for fc, _ in fcs]

            # Plain
            plain.append(f"\n=== {mlabel} -- {tname} ===")
            cols_per_method = 1 + 2 * len(KS_RET)  # k=8 + (abs, Ret) per pruned k
            head_meth = " | ".join(
                f"{METHOD_LABELS[m]:<{6 * cols_per_method + 4}}" for m in methods)
            plain.append(f"{'Tier/Lang':<14} | " + head_meth)
            sub_cols = "  k=8 " + " ".join(f"k={k}  Ret{k}" for k in KS_RET)
            sub = " | ".join(sub_cols for _ in methods)
            plain.append(f"{'':<14} | " + sub)
            for tier_id, tlabel in TIERS:
                row_cells = []
                for m in methods:
                    row_cells.append("  ".join(method_row_cells(m, tier_id, latex=False)))
                plain.append(f"{tlabel:<14} | " + " | ".join(row_cells))
                if tier_id is None: continue
                for fc in tier_langs.get(tier_id, []):
                    cs_all = []
                    for m in methods:
                        cs_all.append("  ".join(method_row_cells_lang(m, fc)))
                    name = FC2NAME.get(fc, fc)[:13]
                    plain.append(f"  {name:<12} | " + " | ".join(cs_all))

            # LaTeX
            ncols_per_method = 1 + 2 * len(KS_RET)  # k=8 abs + (abs, Ret) per pruned k
            total_data = ncols_per_method * len(methods)
            tex.append(r"\begin{table*}[t]")
            tex.append(r"\centering")
            tex.append(r"\small")
            tex.append(r"\begin{tabular}{l" + "r" * total_data + "}")
            tex.append(r"\toprule")
            tex.append(rf"\multicolumn{{{1 + total_data}}}{{l}}"
                       rf"{{\textbf{{{mlabel} -- {tname}}}}} \\")
            tex.append(r"\midrule")
            mc = " & ".join(rf"\multicolumn{{{ncols_per_method}}}{{c}}{{{METHOD_LABELS[m]}}}"
                            for m in methods)
            tex.append(r" & " + mc + r" \\")
            cm = " ".join(rf"\cmidrule(lr){{{2 + i * ncols_per_method}-{1 + (i + 1) * ncols_per_method}}}"
                          for i in range(len(methods)))
            tex.append(cm)
            sub_hdr = " & ".join(
                "$k{=}8$ & " + " & ".join(rf"$k{{=}}{k}$ & Ret$_{k}$" for k in KS_RET)
                for _ in methods)
            tex.append(r"\textbf{Tier/Language} & " + sub_hdr + r" \\")
            tex.append(r"\midrule")
            for tier_id, tlabel in TIERS:
                if tier_id is None:
                    tex.append(r"\midrule")
                cells = []
                for m in methods:
                    cells.extend(method_row_cells(m, tier_id, latex=True))
                tex.append(rf"\textbf{{{tlabel}}} & " + " & ".join(cells) + r" \\")
                if tier_id is None: continue
                for fc in tier_langs.get(tier_id, []):
                    cells = []
                    for m in methods:
                        cells.extend(method_row_cells_lang(m, fc))
                    tex.append(rf"\quad {FC2NAME.get(fc, fc)} & "
                               + " & ".join(cells) + r" \\")
            tex.append(r"\bottomrule")
            tex.append(r"\end{tabular}")
            method_caption = ("top-$k$ reduction, global $\\alpha$, and "
                              "token $\\alpha$"
                              if "token" in methods
                              else "top-$k$ reduction and global $\\alpha$")
            tex.append(rf"\caption{{{mlabel} on {tname}: per-tier and per-language task "
                       rf"absolute scores (\%) and retention (Ret$_k$, \% of $k{{=}}8$) at "
                       rf"$k{{\in}}\\{{4, 3, 2\\}}$ under {method_caption}. "
                       rf"Each method block shows the $k{{=}}8$ baseline followed by "
                       rf"absolute/retention pairs at the pruned $k$.}}")
            tex.append(rf"\label{{tab:retention_methods_{mkey}_{tname.lower()}}}")
            tex.append(r"\end{table*}")
            tex.append("")

    out_txt.write_text("\n".join(plain) + "\n")
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"Wrote {out_txt}")
    print(f"Wrote {out_tex}")


if __name__ == "__main__":
    main()
