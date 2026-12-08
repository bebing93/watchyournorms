#!/usr/bin/env python3
"""Four single plots (top-k reduction), each at 0.5 linewidth:
  (a) overall retention vs FFN active params fraction
  (b) overall retention vs k
  (c) T5-T1 retention gap vs k
  (d) T5-T1 retention gap vs FFN active fraction
Qwen3 restricted to 73 supported langs; Qwen3.5/Gemma4 full 100.
Aggregation matches main_table.py.
"""
import json, re
import numpy as np
from pathlib import Path
from retention_helpers import set_size, LINE_WIDTH_PT, apply_paper_style, save_paper_fig
apply_paper_style()
import matplotlib.pyplot as plt
from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG, result_path  # noqa: F401

CLEAN = RESULTS
LANG_CFG = ROOT / "configs" / "languages.json"
OUT_A = ROOT / "results" / "retention_overall_vs_active.png"
OUT_B = ROOT / "results" / "retention_overall_vs_k.png"
OUT_C = ROOT / "results" / "retention_gap_vs_k.png"
OUT_D = ROOT / "results" / "retention_gap_vs_active.png"

langs_cfg = json.load(open(LANG_CFG))
flores_to_tier = {l["flores_code"]: l.get("tier", 0) for l in langs_cfg}
if not any(flores_to_tier.values()):
    agg = TIER_AGG
    name_to_flores = {l["name"]: l["flores_code"] for l in langs_cfg}
    for name, info in agg["languages"].items():
        fc = name_to_flores.get(name)
        if fc:
            flores_to_tier[fc] = info.get("tier", 0)

bel_to_flores = {l["belebele_code"]: l["flores_code"] for l in langs_cfg}
flores_to_mmlu = {l["flores_code"]: l.get("mmlu_code") for l in langs_cfg if l.get("mmlu_code")}
mmlu_to_flores = {v: k for k, v in flores_to_mmlu.items()}
name_to_flores_full = {l["name"]: l["flores_code"] for l in langs_cfg}
qwen3_supported = {l["flores_code"] for l in langs_cfg if l.get("qwen3_supported", False)}

xcopa_to_flores = {
    "xcopa_et": "ekk_Latn", "xcopa_ht": "hat_Latn", "xcopa_id": "ind_Latn",
    "xcopa_it": "ita_Latn", "xcopa_qu": "gug_Latn", "xcopa_sw": "swh_Latn",
    "xcopa_ta": "tam_Taml", "xcopa_th": "tha_Thai", "xcopa_tr": "tur_Latn",
    "xcopa_vi": "vie_Latn", "xcopa_zh": "cmn_Hans",
    "xstorycloze_ar": "arb_Arab", "xstorycloze_en": "eng_Latn", "xstorycloze_es": "spa_Latn",
    "xstorycloze_eu": "eus_Latn", "xstorycloze_hi": "hin_Deva", "xstorycloze_id": "ind_Latn",
    "xstorycloze_my": "mya_Mymr", "xstorycloze_ru": "rus_Cyrl", "xstorycloze_sw": "swh_Latn",
    "xstorycloze_te": "tel_Telu", "xstorycloze_zh": "cmn_Hans",
}


def load_bel(prefix, k):
    p = result_path("belebele", prefix, "topk", k)
    if not p.exists(): return {}
    d = json.load(open(p))
    out = {}
    for t, v in d.items():
        bc = t.replace("belebele_", "")
        fc = bel_to_flores.get(bc)
        if fc and v.get("acc,none") is not None:
            out[fc] = v["acc,none"]
    return out


def load_mmlu(prefix, k):
    p = result_path("mmlu", prefix, "topk", k)
    if not p.exists(): return {}
    d = json.load(open(p))
    out = {}
    for t, v in d.items():
        if re.match(r"global_mmlu_full_[a-z]+$", t):
            mc = t.replace("global_mmlu_full_", "")
            fc = mmlu_to_flores.get(mc)
            if fc and v.get("acc,none") is not None:
                out[fc] = v["acc,none"]
    return out


def load_translation(prefix, k):
    p = result_path("translation", prefix, "topk", k)
    if not p.exists(): return {}
    out = {}
    for line in open(p):
        r = json.loads(line.strip())
        fc = name_to_flores_full.get(r["language"])
        if fc and r.get("chrf") is not None:
            out[fc] = r["chrf"] / 100.0
    return out


def _xstory_xcopa(prefix, k, kind):
    p = result_path("xcopa_xstory", prefix, "topk", k)
    if not p.exists(): return {}
    raw = json.load(open(p))
    out = {}
    for task, v in raw.items():
        if not task.startswith(kind): continue
        fc = xcopa_to_flores.get(task)
        acc = v.get("acc,none", v.get("acc_norm,none"))
        if fc and acc is not None:
            out[fc] = acc
    return out


def load_xcopa(prefix, k): return _xstory_xcopa(prefix, k, "xcopa_")
def load_xstory(prefix, k): return _xstory_xcopa(prefix, k, "xstorycloze_")


TASK_LOADERS = [
    ("belebele", load_bel),
    ("mmlu", load_mmlu),
    ("translation", load_translation),
    ("xcopa", load_xcopa),
    ("xstorycloze", load_xstory),
]


# Okabe-Ito colorblind-safe palette
MODELS = [
    {"name": "Qwen3",   "prefix": "qwen3",  "shared": 0, "color": "#D55E00", "marker": "o", "filter_qwen3_supported": True},
    {"name": "Qwen3.5", "prefix": "qwen35", "shared": 1, "color": "#0072B2", "marker": "s", "filter_qwen3_supported": False},
    {"name": "Gemma4",  "prefix": "gemma4", "shared": 3, "color": "#009E73", "marker": "^", "filter_qwen3_supported": False},
]
KS = [2, 3, 4, 5, 6, 7, 8]
# In the T5-T1 gap plots, Qwen3 at k=2 is excluded (the gap inverts at k=2
# because Qwen3 is restricted to 73 supported langs; the remaining T1 langs
# collapse so hard that their per-task ratios are degenerate).
GAP_EXCLUDE = {"Qwen3": {2}}


def per_lang_ret(model, k, k_baseline=8, tier=None, tasks=None):
    pref = model["prefix"]
    per_lang = {}
    for tn, loader in TASK_LOADERS:
        if tasks is not None and tn not in tasks:
            continue
        d_base = loader(pref, k_baseline)
        d_prun = loader(pref, k)
        for fc, vb in d_base.items():
            if vb is None or vb <= 0: continue
            if model["filter_qwen3_supported"] and fc not in qwen3_supported: continue
            if tier is not None and flores_to_tier.get(fc) != tier: continue
            vp = d_prun.get(fc)
            if vp is None: continue
            per_lang.setdefault(fc, []).append(vp / vb)
    return [sum(v) / len(v) for v in per_lang.values()]


def _compute(model):
    xs_act, ys_overall = [], []
    ks_p, ret_y = [], []
    ks_x, gap_y, gap_x_active = [], [], []
    for k in KS:
        x_active = (k + model["shared"]) / (8 + model["shared"]) * 100
        if k == 8:
            xs_act.append(x_active); ys_overall.append(100.0)
            ks_p.append(k); ret_y.append(100.0)
            ks_x.append(k); gap_y.append(0.0); gap_x_active.append(x_active)
            continue
        rs = per_lang_ret(model, k)
        if rs:
            xs_act.append(x_active); ys_overall.append(np.mean(rs) * 100)
            ks_p.append(k); ret_y.append(np.mean(rs) * 100)
        if k in GAP_EXCLUDE.get(model["name"], set()):
            continue
        # Gap uses Belebele + Translation only (consistent 100-lang coverage per tier).
        r5 = per_lang_ret(model, k, tier=5, tasks={"belebele", "translation"})
        r1 = per_lang_ret(model, k, tier=1, tasks={"belebele", "translation"})
        if r5 and r1:
            ks_x.append(k)
            gap_y.append((np.mean(r5) - np.mean(r1)) * 100)
            gap_x_active.append(x_active)
    return xs_act, ys_overall, ks_p, ret_y, ks_x, gap_y, gap_x_active


def _save(fig, ax, out):
    plt.subplots_adjust(bottom=0.15, top=0.97, left=0.12, right=0.97)
    save_paper_fig(fig, Path(out).stem)
    plt.close(fig)


def main():
    data = {m["name"]: _compute(m) for m in MODELS}

    # (a) overall retention vs FFN active fraction
    fig, ax = plt.subplots(figsize=set_size(LINE_WIDTH_PT, fraction=0.5))
    for m in MODELS:
        xs_act, ys_overall, *_ = data[m["name"]]
        ax.plot(xs_act, ys_overall, m["marker"] + "-", color=m["color"], label=m["name"])
    ax.set_xlim(105, 30)
    ax.set_xlabel("FFN active params (%)")
    ax.set_ylabel("Mean performance ret. (%)")
    _save(fig, ax, OUT_A)

    # (b) overall retention vs k
    fig, ax = plt.subplots(figsize=set_size(LINE_WIDTH_PT, fraction=0.5))
    for m in MODELS:
        _, _, ks_p, ret_y, *_ = data[m["name"]]
        ax.plot(ks_p, ret_y, m["marker"] + "-", color=m["color"], label=m["name"])
    ax.invert_xaxis()
    ax.set_xlabel(r"No. of ret. experts $r$")
    ax.set_ylabel("Mean performance ret. (%)")
    ax.legend(loc="lower left")
    _save(fig, ax, OUT_B)

    # (c) T5-T1 gap vs k
    fig, ax = plt.subplots(figsize=set_size(LINE_WIDTH_PT, fraction=0.5))
    for m in MODELS:
        *_, ks_x, gap_y, _ = data[m["name"]]
        ax.plot(ks_x, gap_y, m["marker"] + "-", color=m["color"], label=m["name"])
    ax.invert_xaxis()
    ax.set_xlabel(r"No. of ret. experts $r$")
    ax.set_ylabel("T5-T1 ret. gap (pp)")
    ax.legend(loc="upper left")
    _save(fig, ax, OUT_C)

    # (d) T5-T1 gap vs FFN active fraction
    fig, ax = plt.subplots(figsize=set_size(LINE_WIDTH_PT, fraction=0.5))
    for m in MODELS:
        *_, gap_y, gap_x_active = data[m["name"]]
        ax.plot(gap_x_active, gap_y, m["marker"] + "-", color=m["color"], label=m["name"])
    ax.set_xlim(105, 30)
    ax.set_xlabel("FFN active params (%)")
    ax.set_ylabel("T5-T1 ret. gap (pp)")
    _save(fig, ax, OUT_D)


if __name__ == "__main__":
    main()
