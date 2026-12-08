#!/usr/bin/env python3
"""Per-tier cosine between the top-8 and the top-r MoE outputs (moe_raw) for the
3 main models (Table 2, top)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG, NORMS  # noqa: F401

BASE = Path(__file__).resolve().parent.parent
CLEAN = RESULTS

TIERS_RAW = {
    "T5": "arb_Arab,cmn_Hans,eng_Latn,fra_Latn,deu_Latn,jpn_Jpan,spa_Latn",
    "T4": "eus_Latn,cat_Latn,hrv_Latn,ces_Latn,nld_Latn,fin_Latn,hin_Deva,hun_Latn,ita_Latn,kor_Hang,pes_Arab,pol_Latn,por_Latn,rus_Cyrl,srp_Cyrl,swe_Latn,tur_Latn,vie_Latn",
    "T3": "afr_Latn,ben_Beng,bul_Cyrl,ceb_Latn,dan_Latn,ekk_Latn,fil_Latn,kat_Geor,ell_Grek,heb_Hebr,ind_Latn,kaz_Cyrl,lvs_Latn,lit_Latn,zsm_Latn,ron_Latn,slk_Latn,slv_Latn,tam_Taml,tha_Thai,ukr_Cyrl,urd_Arab,uzn_Latn",
    "T2": "amh_Ethi,hat_Latn,hau_Latn,isl_Latn,lao_Laoo,mlt_Latn,mar_Deva,pan_Guru,swh_Latn,tir_Ethi,tsn_Latn,wol_Latn,xho_Latn,yor_Latn,zul_Latn",
    "T1": "als_Latn,hye_Armn,asm_Beng,azj_Latn,bam_Latn,mya_Mymr,nya_Latn,gug_Latn,guj_Gujr,ibo_Latn,jav_Latn,kan_Knda,khm_Khmr,kin_Latn,ckb_Arab,kir_Cyrl,lin_Latn,lug_Latn,mkd_Cyrl,plt_Latn,mal_Mlym,mri_Latn,khk_Cyrl,npi_Deva,nob_Latn,ory_Orya,gaz_Latn,pbt_Arab,sna_Latn,sin_Sinh,som_Latn,sot_Latn,sun_Latn,ssw_Latn,tgk_Cyrl,tel_Telu,bod_Tibt",
}
TIER_MAP = {c: t for t, codes in TIERS_RAW.items() for c in codes.split(",")}
TIERS = ["T5", "T4", "T3", "T2", "T1"]

MODELS = [
    ("Qwen3-30B-A3B",   "qwen3"),
    ("Qwen3.5-35B-A3B", "qwen35"),
    ("Gemma4-26B-A4B",  "gemma4"),
]


def per_tier_cosine(shift_key):
    p = NORMS / f"{shift_key}.json"
    if not p.exists():
        return {}
    data = json.load(open(p))
    out = {}
    # collect cosines per (tier, k)
    by_tier_k = {t: {} for t in TIERS}
    for ld in data:
        tier = TIER_MAP.get(ld["flores_code"])
        if not tier:
            continue
        for k_key, m in ld["metrics"].items():
            cos = m.get("moe_raw", {}).get("layer_mean", {}).get("cosine")
            if cos is not None:
                by_tier_k[tier].setdefault(k_key, []).append(cos)
    for tier in TIERS:
        out[tier] = {k: float(np.mean(v)) for k, v in by_tier_k[tier].items()}
    return out


def per_tier_cosine_from_json(shift_key, point="moe_raw"):
    """Per-tier cosine via the same 3-level pipeline used for MoE/Res:
    per (lang, layer) cosine (token-mean over the FULL devtest; no subsampling) ->
    mean over layers per lang -> mean over langs per tier.
    Source: norms/{model}.json (full devtest, all valid tokens)."""
    p = NORMS / f"{shift_key}.json"
    if not p.exists():
        return {}
    data = json.load(open(p))
    # Collect per (tier, lang, k, layer) -> token-mean cosine
    tier_lang_k_layer = {}
    for ld in data:
        tier = TIER_MAP.get(ld["flores_code"])
        if tier is None:
            continue
        lang = ld["flores_code"]
        for k_key, entry in ld["metrics"].items():
            per_layer = entry.get(point, {}).get("per_layer", {})
            if not per_layer:
                continue
            for li_str, vals in per_layer.items():
                cos = vals.get("cosine")
                if cos is None:
                    continue
                tier_lang_k_layer.setdefault((tier, lang, k_key), {})[int(li_str)] = float(cos)
    # Per-lang mean over layers, then per-tier mean over langs.
    out = {t: {} for t in TIERS}
    by_tier_k = {}
    for (tier, lang, k_key), layers in tier_lang_k_layer.items():
        per_lang_mean = float(np.mean(list(layers.values())))
        by_tier_k.setdefault((tier, k_key), []).append(per_lang_mean)
    for (tier, k_key), vals in by_tier_k.items():
        out[tier][k_key] = float(np.mean(vals))
    return out


# Backwards-compatible alias for any external callers.
per_tier_cosine_from_parquet = per_tier_cosine_from_json


def main():
    print("\n=== Cosine(k_ref, k=N) at moe_raw, by tier — recomputed from per-token parquet ===")
    for name, shift_key in MODELS:
        cos = per_tier_cosine_from_parquet(shift_key)
        ks = sorted({k for tv in cos.values() for k in tv}, key=lambda x: int(x[1:]))
        print(f"\n{name}")
        print(f"  {'k':>4s} | " + "  ".join(f"{t:>7s}" for t in TIERS) + "  | T1-T5 (pp)")
        for k in ks:
            cells = "  ".join(f"{cos[t].get(k, float('nan')):7.4f}" for t in TIERS)
            t1 = cos["T1"].get(k); t5 = cos["T5"].get(k)
            d = (t1 - t5) * 100 if (t1 is not None and t5 is not None) else None
            print(f"  {k:>4s} | {cells}  | " + (f"{d:+5.2f}" if d is not None else "  —"))

    print("\n=== k=4 cosine across models (single table, CSV) ===")
    print("Model," + ",".join(TIERS) + ",T1-T5(pp)")
    for name, shift_key in MODELS:
        cos = per_tier_cosine_from_parquet(shift_key)
        row = [name]
        for t in TIERS:
            v = cos.get(t, {}).get("k4")
            row.append(f"{v:.4f}" if v is not None else "")
        t1 = cos.get("T1", {}).get("k4"); t5 = cos.get("T5", {}).get("k4")
        row.append(f"{(t1-t5)*100:+.2f}" if (t1 is not None and t5 is not None) else "")
        print(",".join(row))

    # LaTeX version
    tex_out = TABLE_DIR / "cosine_tier_k4.tex"
    tex_out.parent.mkdir(parents=True, exist_ok=True)
    tex = []
    tex.append(r"\begin{table}[t]")
    tex.append(r"\centering")
    tex.append(r"\small")
    tex.append(r"\begin{tabular}{l" + "r" * len(TIERS) + "}")
    tex.append(r"\toprule")
    tex.append(r"\textbf{Model} & " + " & ".join(rf"\textbf{{{t}}}" for t in TIERS) + r" \\")
    tex.append(r"\midrule")
    for name, shift_key in MODELS:
        cos = per_tier_cosine_from_parquet(shift_key)
        cells = []
        for t in TIERS:
            v = cos.get(t, {}).get("k4")
            cells.append(f"{v:.3f}" if v is not None else "--")
        tex.append(rf"{name} & " + " & ".join(cells) + r" \\")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\caption{Mean cosine similarity between full ($k{=}8$) and pruned ($k{=}4$) "
               r"MoE block outputs (\texttt{moe\_raw}, layer-mean), per resource tier.}")
    tex.append(r"\label{tab:cosine_tier_k4}")
    tex.append(r"\end{table}")
    tex_out.write_text("\n".join(tex) + "\n")
    print(f"\nWrote {tex_out}")
    print("\n".join(tex))


if __name__ == "__main__":
    main()
