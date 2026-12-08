#!/usr/bin/env python3
"""Generate LaTeX main table: performance at k=8, k=6, k=5 and retentions.

Rows: Eng, T5, T4, T3, T2, T1, Avg
Columns: 3 models × (k=8, k=6, ret@6)

Averages Belebele, MMLU, XCOPA+XStory per language, then per tier.
"""

import json, re
import numpy as np
from pathlib import Path
from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG, result_path  # noqa: F401

BASE = Path(__file__).resolve().parent.parent
CLEAN = RESULTS

langs_cfg = json.load(open(BASE / "configs" / "languages.json"))
agg = TIER_AGG
name_to_flores = {l["name"]: l["flores_code"] for l in langs_cfg}
bel_to_flores = {l["belebele_code"]: l["flores_code"] for l in langs_cfg}
flores_to_mmlu = {l["flores_code"]: l.get("mmlu_code") for l in langs_cfg if l.get("mmlu_code")}
flores_to_tier = {}
for name, info in agg["languages"].items():
    fc = name_to_flores.get(name)
    if fc:
        flores_to_tier[fc] = info.get("tier", 0)

qwen3_supported = {l["flores_code"] for l in langs_cfg if l.get("qwen3_supported", False)}
SUPPORTED_ONLY = {"qwen3": True, "gemma4": False, "qwen35": False}

eng_flores = "eng_Latn"


def load_bel(model, k):
    p = result_path("belebele", model, "topk", k)
    if not p.exists():
        return {}
    d = json.load(open(p))
    out = {}
    for t, v in d.items():
        bc = t.replace("belebele_", "")
        fc = bel_to_flores.get(bc)
        if fc:
            out[fc] = v.get("acc,none")
    return out


def load_mmlu(model, k):
    p = result_path("mmlu", model, "topk", k)
    if not p.exists():
        return {}
    d = json.load(open(p))
    mmlu_to_flores = {v: k2 for k2, v in flores_to_mmlu.items()}
    out = {}
    for t, v in d.items():
        if re.match(r"global_mmlu_full_[a-z]+$", t):
            mc = t.replace("global_mmlu_full_", "")
            fc = mmlu_to_flores.get(mc)
            if fc:
                out[fc] = v.get("acc,none")
    return out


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


def _load_xstory_xcopa(model, k, prefix):
    p = result_path("xcopa_xstory", model, "topk", k)
    if not p.exists():
        return {}
    raw = json.load(open(p))
    out = {}
    for task, v in raw.items():
        if not task.startswith(prefix):
            continue
        fc = xcopa_to_flores.get(task)
        acc = v.get("acc,none", v.get("acc_norm,none"))
        if fc and acc is not None:
            out[fc] = acc
    return out


def load_xcopa(model, k):
    return _load_xstory_xcopa(model, k, "xcopa_")


def load_xstory(model, k):
    return _load_xstory_xcopa(model, k, "xstorycloze_")


name_to_flores_full = {l["name"]: l["flores_code"] for l in langs_cfg}


def load_translation(model, k):
    """Translation x2en chrF/100 from translation/{model}_topk_r{k}_x2en.jsonl."""
    p = result_path("translation", model, "topk", k)
    if not p.exists():
        return {}
    out = {}
    for line in open(p):
        r = json.loads(line.strip())
        fc = name_to_flores_full.get(r["language"])
        if fc and r.get("chrf") is not None:
            out[fc] = r["chrf"] / 100.0  # rescale to 0-1
    return out


task_loaders = [
    ("belebele", load_bel),
    ("mmlu", load_mmlu),
    ("xcopa", load_xcopa),
    ("xstorycloze", load_xstory),
    ("translation", load_translation),
]

models = [
    ("qwen3", "Qwen3-30B-A3B"),
    ("gemma4", "Gemma4-26B-A4B"),
    ("qwen35", "Qwen3.5-35B-A3B"),
]

# Collect per-language data for each model
model_data = {}
for model_key, model_label in models:
    lang_data = {}
    for task_name, load_fn in task_loaders:
        d8 = load_fn(model_key, 8)
        d6 = load_fn(model_key, 6)
        d5 = load_fn(model_key, 5)
        is_translation = task_name == "translation"
        for fc in d8:
            if d8[fc] is None or d8[fc] <= 0:
                continue
            if fc not in lang_data:
                lang_data[fc] = {"k8": [], "k6": [], "k5": [], "k6_ret": [], "k5_ret": []}
            # Exclude translation from both absolute and retention columns.
            if is_translation:
                continue
            lang_data[fc]["k8"].append(d8[fc])
            if fc in d6 and d6[fc] is not None:
                lang_data[fc]["k6"].append(d6[fc])
                lang_data[fc]["k6_ret"].append(d6[fc] / d8[fc])
            if fc in d5 and d5[fc] is not None:
                lang_data[fc]["k5"].append(d5[fc])
                lang_data[fc]["k5_ret"].append(d5[fc] / d8[fc])
    model_data[model_key] = lang_data

# Compute tier averages
groups = [
    (5, "T5", lambda fc: flores_to_tier.get(fc) == 5),
    (4, "T4", lambda fc: flores_to_tier.get(fc) == 4),
    (3, "T3", lambda fc: flores_to_tier.get(fc) == 3),
    (2, "T2", lambda fc: flores_to_tier.get(fc) == 2),
    (1, "T1", lambda fc: flores_to_tier.get(fc) == 1),
    ("avg", "Avg", lambda fc: True),
]

table = {}  # (group_id, model_key) -> (k8, k6, ret6, k5, ret5)
for group_id, label, filter_fn in groups:
    for model_key, model_label in models:
        # Language-mean: per-lang mean over tasks, then mean over langs
        k8s, k6s, k6rs, k5s, k5rs = [], [], [], [], []
        for fc, d in model_data[model_key].items():
            if not filter_fn(fc):
                continue
            if SUPPORTED_ONLY.get(model_key) and fc not in qwen3_supported:
                continue
            if d["k8"]: k8s.append(np.mean(d["k8"]))
            if d["k6"]: k6s.append(np.mean(d["k6"]))
            if d["k6_ret"]: k6rs.append(np.mean(d["k6_ret"]))
            if d["k5"]: k5s.append(np.mean(d["k5"]))
            if d["k5_ret"]: k5rs.append(np.mean(d["k5_ret"]))
        table[(group_id, model_key)] = (
            np.mean(k8s) * 100 if k8s else 0,
            np.mean(k6s) * 100 if k6s else 0,
            np.mean(k6rs) * 100 if k6rs else 0,
            np.mean(k5s) * 100 if k5s else 0,
            np.mean(k5rs) * 100 if k5rs else 0,
        )

# Generate LaTeX
print(r"\begin{table}[t]")
print(r"\centering")
print(r"\small")
print(r"\begin{tabular}{l" + "rrrrr" * len(models) + "}")
print(r"\toprule")

# Header row 1: model names
header1 = " "
for _, model_label in models:
    header1 += rf" & \multicolumn{{5}}{{c}}{{\textbf{{{model_label}}}}}"
header1 += r" \\"
print(header1)

# Header row 2: k=8, k=6, Ret6, k=5, Ret5
header2 = r"\textbf{Tier}"
for _ in models:
    header2 += r" & $k{=}8$ & $k{=}6$ & Ret$_6$ & $k{=}5$ & Ret$_5$"
header2 += r" \\"
print(r"\cmidrule(lr){2-6} \cmidrule(lr){7-11} \cmidrule(lr){12-16}")
print(header2)
print(r"\midrule")

for group_id, label, filter_fn in groups:
    if group_id == "avg":
        print(r"\midrule")
    row = rf"\textbf{{{label}}}"
    for model_key, _ in models:
        k8, k6, ret6, k5, ret5 = table[(group_id, model_key)]
        row += rf" & {k8:.1f} & {k6:.1f} & {ret6:.1f} & {k5:.1f} & {ret5:.1f}"
    row += r" \\"
    print(row)

print(r"\bottomrule")
print(r"\end{tabular}")
print(r"\caption{Mean task performance at $k{=}8$ (full), $k{=}6$, and $k{=}5$, with retentions Ret$_6$, Ret$_5$ (\%). Averaged across Belebele, MMLU, XCOPA, XStoryCloze (translation excluded). Per-language mean across available tasks, then mean across languages within tier. Qwen3 restricted to its 73 supported languages.}")
print(r"\label{tab:main}")
print(r"\end{table}")
