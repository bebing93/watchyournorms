#!/usr/bin/env python3
"""Per-language coverage matrix across the benchmarks used in the paper.

Rows: 100 FLORES languages (from configs/languages.json), sorted by tier then name.
Cols: Supported Qwen3 / Belebele / Translation / MMLU / XCOPA / XStoryCloze.
Cell: "x" if supported, blank otherwise.

Writes plain text + LaTeX to language_coverage_table.txt and
results/paper_latex/language_coverage_table.tex.
"""
import json
import re
from pathlib import Path
from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG, result_path  # noqa: F401

CLEAN = RESULTS
CFG = json.load(open(ROOT / "configs/languages.json"))
agg = TIER_AGG
NAME2FC = {l["name"]: l["flores_code"] for l in CFG}
FC2NAME = {l["flores_code"]: l["name"] for l in CFG}
FC2TIER = {NAME2FC.get(n): info["tier"]
           for n, info in agg["languages"].items() if NAME2FC.get(n)}

# XCOPA / XStoryCloze langs (task is fixed; lang set is fixed)
XCOPA_FC = {"ekk_Latn", "hat_Latn", "ind_Latn", "ita_Latn", "gug_Latn",
            "swh_Latn", "tam_Taml", "tha_Thai", "tur_Latn", "vie_Latn", "cmn_Hans"}
XSTORY_FC = {"arb_Arab", "eng_Latn", "spa_Latn", "eus_Latn", "hin_Deva", "ind_Latn",
             "mya_Mymr", "rus_Cyrl", "swh_Latn", "tel_Telu", "cmn_Hans"}


def _belebele_langs():
    p = result_path("belebele", "qwen35", "topk", 8)
    if not p.exists(): return set()
    d = json.load(open(p))
    BEL2FC = {l["belebele_code"]: l["flores_code"] for l in CFG}
    out = set()
    for t, v in d.items():
        fc = BEL2FC.get(t.replace("belebele_", ""))
        if fc and v.get("acc,none") is not None: out.add(fc)
    return out


def _mmlu_langs():
    p = result_path("mmlu", "qwen35", "topk", 8)
    if not p.exists(): return set()
    d = json.load(open(p))
    _mm = {l["flores_code"]: l.get("mmlu_code") for l in CFG if l.get("mmlu_code")}
    MM2FC = {v: k for k, v in _mm.items()}
    out = set()
    for t, v in d.items():
        if re.match(r"global_mmlu_full_[a-z]+$", t):
            fc = MM2FC.get(t.replace("global_mmlu_full_", ""))
            if fc and v.get("acc,none") is not None: out.add(fc)
    return out


def _translation_langs():
    p = result_path("translation", "qwen35", "topk", 8)
    if not p.exists(): return set()
    out = set()
    for line in open(p):
        r = json.loads(line.strip())
        fc = NAME2FC.get(r["language"])
        if fc and r.get("chrf") is not None: out.add(fc)
    return out


def main():
    bel = _belebele_langs()
    mml = _mmlu_langs()
    trn = _translation_langs()
    qwen3 = {l["flores_code"] for l in CFG if l.get("qwen3_supported", False)}

    rows = []
    for l in CFG:
        fc = l["flores_code"]
        rows.append({
            "fc":   fc,
            "name": l["name"],
            "tier": FC2TIER.get(fc, 0),
            "Qwen3":   "x" if fc in qwen3 else "",
            "Belebele": "x" if fc in bel else "",
            "Translation": "x" if fc in trn else "",
            "MMLU":    "x" if fc in mml else "",
            "XCOPA":   "x" if fc in XCOPA_FC else "",
            "XStory":  "x" if fc in XSTORY_FC else "",
        })
    # Alphabetical by language name
    rows.sort(key=lambda r: r["name"].lower())

    out_txt = TEXT_DIR / "language_coverage_table.txt"
    out_tex = TABLE_DIR / "language_coverage_table.tex"
    out_tex.parent.mkdir(parents=True, exist_ok=True)

    cols = ["Qwen3", "Belebele", "Translation", "MMLU", "XCOPA", "XStory"]

    # Plain
    plain_lines = []
    hdr = f"{'Tier':<4} {'Language':<26} " + " ".join(f"{c:>11}" for c in cols)
    plain_lines.append(hdr)
    plain_lines.append("-" * len(hdr))
    for r in rows:
        cells = " ".join(f"{r[c]:>11}" for c in cols)
        plain_lines.append(f"T{r['tier']:<3} {r['name'][:25]:<26} {cells}")
    out_txt.write_text("\n".join(plain_lines) + "\n")
    print("\n".join(plain_lines))

    # LaTeX
    tex_lines = []
    e = tex_lines.append
    e(r"\begin{table*}[t]")
    e(r"\centering")
    e(r"\small")
    e(r"\begin{tabular}{ll" + "c" * len(cols) + "}")
    e(r"\toprule")
    e(r"\textbf{Tier} & \textbf{Language} & " + " & ".join(rf"\textbf{{{c}}}" for c in cols) + r" \\")
    e(r"\midrule")
    for r in rows:
        cells = " & ".join(r[c] for c in cols)
        e(f"T{r['tier']} & {r['name']} & " + cells + r" \\")
    e(r"\bottomrule")
    e(r"\end{tabular}")
    e(r"\caption{Per-language benchmark coverage. Qwen3 = officially supported in Qwen3-30B-A3B (subset of 73 langs). "
      r"Other columns mark task-eval coverage (Belebele, MMLU, XCOPA, XStoryCloze, FLORES Translation). "
      r"Sorted by tier then language name.}")
    e(r"\label{tab:lang_coverage}")
    e(r"\end{table*}")
    out_tex.write_text("\n".join(tex_lines) + "\n")
    print(f"\nWrote {out_txt}\nWrote {out_tex}")


if __name__ == "__main__":
    main()
