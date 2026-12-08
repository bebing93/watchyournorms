#!/usr/bin/env python3
"""Two single figures (Qwen3 and Qwen3.5) at 0.5 linewidth: mean retention vs k
for three conditions:
  - Standard:  top-k reduction ("topk")
  - Global α:  top-k reduction + global alpha ("global")
  - Token α:   token alpha ("token")
Aggregation matches main_table.py (per-lang mean over available tasks,
then mean over languages; Qwen3 restricted to 73 supported langs).
"""
import json, re
from pathlib import Path
import numpy as np
from retention_helpers import set_size, LINE_WIDTH_PT, apply_paper_style, save_paper_fig
apply_paper_style()
import matplotlib.pyplot as plt
from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG, GLOBAL_ALPHA, result_path  # noqa: F401

CLEAN = RESULTS
CFG = json.load(open(ROOT / "configs/languages.json"))

NAME2FC = {l["name"]: l["flores_code"] for l in CFG}
BEL2FC = {l["belebele_code"]: l["flores_code"] for l in CFG}
_mm = {l["flores_code"]: l.get("mmlu_code") for l in CFG if l.get("mmlu_code")}
MM2FC = {v: k for k, v in _mm.items()}
QWEN3_SUPPORTED = {l["flores_code"] for l in CFG if l.get("qwen3_supported", False)}

XCOPA2FC = {
    "xcopa_et": "ekk_Latn", "xcopa_ht": "hat_Latn", "xcopa_id": "ind_Latn",
    "xcopa_it": "ita_Latn", "xcopa_qu": "gug_Latn", "xcopa_sw": "swh_Latn",
    "xcopa_ta": "tam_Taml", "xcopa_th": "tha_Thai", "xcopa_tr": "tur_Latn",
    "xcopa_vi": "vie_Latn", "xcopa_zh": "cmn_Hans",
    "xstorycloze_ar": "arb_Arab", "xstorycloze_en": "eng_Latn", "xstorycloze_es": "spa_Latn",
    "xstorycloze_eu": "eus_Latn", "xstorycloze_hi": "hin_Deva", "xstorycloze_id": "ind_Latn",
    "xstorycloze_my": "mya_Mymr", "xstorycloze_ru": "rus_Cyrl", "xstorycloze_sw": "swh_Latn",
    "xstorycloze_te": "tel_Telu", "xstorycloze_zh": "cmn_Hans",
}

# Global alpha per model and r, from configs/experiments.json. Gemma4 uses
# post_norm_scale; at alpha = 1.00 (r = 6, 7) the top-k files are used.
ALPHA_BY_K = GLOBAL_ALPHA
KS = [2, 3, 4, 5, 6, 7]


def _bel(p):
    if not p.exists(): return {}
    d = json.load(open(p)); out = {}
    for t, v in d.items():
        fc = BEL2FC.get(t.replace("belebele_", ""))
        if fc and v.get("acc,none") is not None: out[fc] = v["acc,none"]
    return out


def _mmlu(p):
    if not p.exists(): return {}
    d = json.load(open(p)); out = {}
    for t, v in d.items():
        if re.match(r"global_mmlu_full_[a-z]+$", t):
            fc = MM2FC.get(t.replace("global_mmlu_full_", ""))
            if fc and v.get("acc,none") is not None: out[fc] = v["acc,none"]
    return out


def _xstory(p, kind):
    if not p.exists(): return {}
    raw = json.load(open(p)); out = {}
    for task, v in raw.items():
        if not task.startswith(kind): continue
        fc = XCOPA2FC.get(task)
        acc = v.get("acc,none", v.get("acc_norm,none"))
        if fc and acc is not None: out[fc] = acc
    return out


def _trans(p):
    if not p.exists(): return {}
    out = {}
    for line in open(p):
        r = json.loads(line.strip())
        fc = NAME2FC.get(r["language"])
        if fc and r.get("chrf") is not None: out[fc] = r["chrf"] / 100.0
    return out


def files_for(model, method, r):
    """(belebele, mmlu, xcopa_xstory, translation) result files of `model`
    under `method` (topk | global | token) at r."""
    return tuple(result_path(t, model, method, r)
                 for t in ("belebele", "mmlu", "xcopa_xstory", "translation"))


def per_lang_retention(model, cond, k, tasks=None):
    """Per-lang mean retention. tasks: optional iterable from
    {'belebele','mmlu','xcopa','xstorycloze','translation'} to restrict aggregation."""
    bel_b, mml_b, xs_b, tr_b = files_for(model, "topk", 8)
    bel_p, mml_p, xs_p, tr_p = files_for(model, cond, k)
    task_pairs = [
        ("belebele",    _bel(bel_b),                       _bel(bel_p)),
        ("mmlu",        _mmlu(mml_b),                      _mmlu(mml_p)),
        ("xcopa",       _xstory(xs_b, "xcopa_"),           _xstory(xs_p, "xcopa_")),
        ("xstorycloze", _xstory(xs_b, "xstorycloze_"),     _xstory(xs_p, "xstorycloze_")),
        ("translation", _trans(tr_b),                      _trans(tr_p)),
    ]
    task_filter = set(tasks) if tasks is not None else None
    per_lang = {}
    for tname, b, p in task_pairs:
        if task_filter is not None and tname not in task_filter:
            continue
        for fc, vb in b.items():
            if vb is None or vb <= 0: continue
            vp = p.get(fc)
            if vp is None: continue
            per_lang.setdefault(fc, []).append(vp / vb)
    return {fc: float(np.mean(rs)) for fc, rs in per_lang.items()}


def overall_mean(per_lang, model):
    vals = []
    for fc, r in per_lang.items():
        if model == "qwen3" and fc not in QWEN3_SUPPORTED: continue
        vals.append(r)
    return float(np.mean(vals)) * 100 if vals else None


# Okabe-Ito palette
CONDS = [
    ("topk",  "Standard",                 "#D55E00", "o"),
    ("global",  r"Global $\alpha$",         "#009E73", "^"),
    ("token",  r"Token $\alpha$",          "#0072B2", "s"),
]


def main():
    # Single-figure version: 3 conditions × 2 models on one axis.
    # Color encodes condition; linestyle + marker encode model.
    MODELS_LS = [
        ("qwen3",  "Qwen3",   "--", "o"),
        ("qwen35", "Qwen3.5", "-",  "s"),
    ]
    fig, ax = plt.subplots(figsize=set_size(LINE_WIDTH_PT, fraction=0.5))
    cond_handles = {}
    model_handles = {}
    for model, mlabel, ls, marker in MODELS_LS:
        for cond, clabel, color, _ in CONDS:
            ks_x, ys = [], []
            for k in KS:
                pl = per_lang_retention(model, cond, k)
                v = overall_mean(pl, model)
                if v is not None:
                    ks_x.append(k); ys.append(v)
            ks_x.append(8); ys.append(100.0)
            ln, = ax.plot(ks_x, ys, linestyle=ls, marker=marker,
                          color=color, markerfacecolor=color)
            cond_handles.setdefault(clabel, plt.Line2D([], [], color=color, linestyle="-"))
        model_handles.setdefault(mlabel, plt.Line2D([], [], color="black", linestyle=ls, marker=marker))
    ax.invert_xaxis()
    ax.set_xlabel(r"No. of ret. experts $r$")
    ax.set_ylabel("Mean performance ret. (%)")
    leg1 = ax.legend(cond_handles.values(), cond_handles.keys(),
                     loc="lower left", bbox_to_anchor=(0.0, 0.0),
                     handlelength=3.5)
    ax.add_artist(leg1)
    ax.legend(model_handles.values(), model_handles.keys(),
              loc="lower left", bbox_to_anchor=(0.0, 0.33),
              handlelength=3.5)
    plt.subplots_adjust(bottom=0.15, top=0.97, left=0.12, right=0.97)
    save_paper_fig(fig, "retention_three_methods_combined")
    plt.close(fig)

    # Separate Gemma4 plot — only top-k reduction (Standard) and global α.
    fig, ax = plt.subplots(figsize=set_size(LINE_WIDTH_PT, fraction=0.5))
    for cond, clabel, color, marker in CONDS:
        if cond == "token":
            continue
        ks_x, ys = [], []
        for k in KS:
            pl = per_lang_retention("gemma4", cond, k)
            v = overall_mean(pl, "gemma4")
            if v is not None:
                ks_x.append(k); ys.append(v)
        ks_x.append(8); ys.append(100.0)
        ax.plot(ks_x, ys, marker + "-", color=color, label=clabel)
    ax.invert_xaxis()
    ax.set_xlabel(r"No. of ret. experts $r$")
    ax.set_ylabel("Mean performance ret. (%)")
    ax.legend(loc="lower left", handlelength=3.5)
    plt.subplots_adjust(bottom=0.15, top=0.97, left=0.12, right=0.97)
    save_paper_fig(fig, "retention_three_methods_gemma4")
    plt.close(fig)


if __name__ == "__main__":
    main()
