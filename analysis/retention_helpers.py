"""Shared retention computation helpers.

Per-task loaders + per-language retention aggregation matching `main_table.py`:
  - Per task: per-language pruned/baseline ratio.
  - Per language: mean across available tasks.
  - Per tier: mean across languages in tier.

Tasks included for retention: Belebele, MMLU, XCOPA, XStoryCloze, Translation (chrF/100).

Also provides `set_size()` for LaTeX-aware figure sizing.
"""
import json
import re
from pathlib import Path
import numpy as np
from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG, result_path  # noqa: F401


# LaTeX \linewidth (single-column layout) in pts.
LINE_WIDTH_PT = 435.0
COL_WIDTH_PT = LINE_WIDTH_PT  # alias used by existing plot scripts


GOLDEN_RATIO = (5 ** .5 - 1) / 2  # ≈ 0.618


def set_size(width, fraction=1, ratio=GOLDEN_RATIO):
    """Set figure dimensions to avoid scaling in LaTeX.

    width: textwidth/linewidth/columnwidth in pts.
    fraction: fraction of width the figure should occupy.
    ratio: height/width aspect ratio (default golden). Use ratio=1.0 for square.
    Returns (width_in, height_in).
    """
    fig_width_pt = width * fraction
    inches_per_pt = 1 / 72.27
    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in * ratio
    return (fig_width_in, fig_height_in)


# Latex-friendly fonts. Sizes tuned for 0.25-linewidth plots in a 10pt paper.
TEX_FONTS = {
    "text.usetex": False,
    "font.family": "serif",
    "axes.labelsize": 8,
    "font.size": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.labelpad": 1.5,
    "xtick.major.pad": 1.5,
    "ytick.major.pad": 1.5,
    "xtick.major.size": 1.6,
    "ytick.major.size": 1.6,
    "legend.frameon": False,
    "legend.handlelength": 1.0,
    "legend.handletextpad": 0.3,
    "legend.borderaxespad": 0.2,
    "axes.linewidth": 0.4,
    "xtick.major.width": 0.4,
    "ytick.major.width": 0.4,
    "lines.linewidth": 0.9,
    "lines.markersize": 2.5,
    "grid.linewidth": 0.3,
}


def apply_paper_style(ggplot=False):
    """Apply paper-friendly style + fonts. Call before creating figures.
    ggplot=True restores the ggplot background style; default is matplotlib's default
    with a light grid added on top."""
    import matplotlib.pyplot as plt
    if ggplot:
        plt.style.use("ggplot")
    else:
        plt.style.use("default")
        plt.rcParams.update({
            "axes.grid": True,
            "grid.color": "#cccccc",
            "grid.linewidth": 0.3,
            "grid.linestyle": "-",
            "axes.axisbelow": True,
        })
    plt.rcParams.update(TEX_FONTS)





def save_paper_fig(fig, name):
    """Write PNG + PDF of `fig` to PLOT_DIR/<name>.{png,pdf}.
    `name` should be the basename without extension."""
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    png = PLOT_DIR / f"{name}.png"
    pdf = PLOT_DIR / f"{name}.pdf"
    fig.savefig(png, dpi=300)
    fig.savefig(pdf)
    print(f"wrote {png} and {pdf}")

CLEAN = RESULTS

_agg = TIER_AGG
_cfg = json.load(open(ROOT / "configs/languages.json"))
_n2f = {l["name"]: l["flores_code"] for l in _cfg}

FC2TIER = {_n2f.get(n): info["tier"] for n, info in _agg["languages"].items() if _n2f.get(n)}
BEL2FC = {l["belebele_code"]: l["flores_code"] for l in _cfg}
_mmlu_codes = {l["flores_code"]: l.get("mmlu_code") for l in _cfg if l.get("mmlu_code")}
MMLU2FC = {v: k for k, v in _mmlu_codes.items()}
NAME2FC = {l["name"]: l["flores_code"] for l in _cfg}
QWEN3_SUPPORTED = {l["flores_code"] for l in _cfg if l.get("qwen3_supported", False)}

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


def _load_bel(p):
    if not p.exists():
        return {}
    d = json.load(open(p))
    out = {}
    for t, v in d.items():
        fc = BEL2FC.get(t.replace("belebele_", ""))
        if fc and v.get("acc,none") is not None:
            out[fc] = v["acc,none"]
    return out


def _load_mmlu(p):
    if not p.exists():
        return {}
    d = json.load(open(p))
    out = {}
    for t, v in d.items():
        if re.match(r"global_mmlu_full_[a-z]+$", t):
            fc = MMLU2FC.get(t.replace("global_mmlu_full_", ""))
            if fc and v.get("acc,none") is not None:
                out[fc] = v["acc,none"]
    return out


def _load_translation(p):
    if not p.exists():
        return {}
    out = {}
    for line in open(p):
        r = json.loads(line.strip())
        fc = NAME2FC.get(r["language"])
        if fc and r.get("chrf") is not None:
            out[fc] = r["chrf"] / 100.0
    return out


def _xstory_xcopa(p, kind):
    if not p.exists():
        return {}
    raw = json.load(open(p))
    out = {}
    for task, v in raw.items():
        if not task.startswith(kind):
            continue
        fc = XCOPA2FC.get(task)
        acc = v.get("acc,none", v.get("acc_norm,none"))
        if fc and acc is not None:
            out[fc] = acc
    return out


# (task_name, loader, result directory)
TASK_LOADERS = [
    ("belebele", _load_bel, "belebele"),
    ("mmlu", _load_mmlu, "mmlu"),
    ("translation", _load_translation, "translation"),
    ("xcopa", lambda p: _xstory_xcopa(p, "xcopa_"), "xcopa_xstory"),
    ("xstorycloze", lambda p: _xstory_xcopa(p, "xstorycloze_"), "xcopa_xstory"),
]


def per_lang_retention(model, method, r, tasks=None):
    """Per-language mean retention across available tasks of `model` under
    `method` (topk | global | token) at r, relative to top-k reduction at r=8.
    tasks: optional iterable of task names to restrict aggregation, e.g. ['belebele','translation'].
    """
    task_filter = set(tasks) if tasks is not None else None
    per_lang = {}
    for tname, loader, task_dir in TASK_LOADERS:
        if task_filter is not None and tname not in task_filter:
            continue
        base = loader(result_path(task_dir, model, "topk", 8))
        pruned = loader(result_path(task_dir, model, method, r))
        for fc, b in base.items():
            if b is None or b <= 0:
                continue
            p = pruned.get(fc)
            if p is None:
                continue
            per_lang.setdefault(fc, []).append(p / b)
    return {fc: np.mean(rs) for fc, rs in per_lang.items()}


def tier_mean(per_lang_rets, tier=None, supported_only=False):
    """Mean across languages in tier (or all if tier=None). Returns % (0-100)."""
    vals = []
    for fc, r in per_lang_rets.items():
        if tier is not None and FC2TIER.get(fc) != tier:
            continue
        if supported_only and fc not in QWEN3_SUPPORTED:
            continue
        vals.append(r)
    return np.mean(vals) * 100 if vals else None
