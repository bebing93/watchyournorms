#!/usr/bin/env python3
"""Per-tier MoE/Residual norm ratio at r=k=8 (Table 2, bottom).
Uses moe_raw (routed-experts output before any post-block normalization) for all models.
"""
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


# LaTeX label suffixes used in the paper
PAPER_LABEL = {"qwen3": "qwen3_30b_a3b", "qwen35": "qwen3.5_35b_a3b", "gemma4": "gemma_4_26b_a4b"}


def collect(data, fields):
    per_tier = {t: {f: [] for f in fields} for t in TIERS}
    for ld in data:
        tier = TIER_MAP.get(ld["flores_code"])
        if tier is None:
            continue
        for k_key in ld["metrics"]:
            entry = ld["metrics"][k_key]
            vals = {f: entry.get(f, {}).get("layer_mean", {}).get("ref_norm") for f in fields}
            if all(v is not None for v in vals.values()):
                for f, v in vals.items():
                    per_tier[tier][f].append(v)
                break
    return per_tier


def main():
    rows = []
    for name, fkey in MODELS:
        path = NORMS / f"{fkey}.json"
        data = json.load(open(path))
        per_tier = collect(data, ["moe_raw", "after_residual"])
        moe = {t: np.mean(per_tier[t]["moe_raw"]) if per_tier[t]["moe_raw"] else None for t in TIERS}
        res = {t: np.mean(per_tier[t]["after_residual"]) if per_tier[t]["after_residual"] else None for t in TIERS}
        rows.append((name, moe, res))

    # Absolute values
    print("\n=== Absolute norms (raw moe_raw / after_residual ref_norm) ===")
    print(f"{'Model':<18s} | " + "  ".join(f"{f'{m}_{t}':>9s}" for m in ["MoE","Res"] for t in TIERS))
    for name, moe, res in rows:
        cells = [f"{moe[t]:9.3f}" for t in TIERS] + [f"{res[t]:9.3f}" for t in TIERS]
        print(f"{name:<18s} | " + "  ".join(cells))

    # Relative to T5 + MoE/Res T1/T5 ratio
    print("\n=== Relative to T5 + (MoE/Res)_T1 / (MoE/Res)_T5 ===")
    hdr = ["Model"] + [f"MoE/T5_{t}" for t in TIERS] + [f"Res/T5_{t}" for t in TIERS] + ["MoE/Res T1/T5"]
    print(",".join(hdr))
    for name, moe, res in rows:
        moe_rel = [moe[t] / moe["T5"] for t in TIERS]
        res_rel = [res[t] / res["T5"] for t in TIERS]
        ratio_t1_t5 = (moe["T1"] / res["T1"]) / (moe["T5"] / res["T5"])
        cells = [name] + [f"{v:.2f}" for v in moe_rel] + [f"{v:.2f}" for v in res_rel] + [f"{ratio_t1_t5:.2f}"]
        print(",".join(cells))

    # Per-layer breakdown (MoE/Residual ratio at each layer per tier).
    # Aggregation: per-(lang, layer) ratio, then mean over langs in tier per layer.
    # Headline table additionally averages over layers per lang, then over langs per tier
    # (language-as-final-observation, consistent with the cosine table).
    print("\n=== Per-layer MoE/Residual ratio per tier ===")
    tex_out = TABLE_DIR / "moe_res_ratio_per_layer.tex"
    tex_out.parent.mkdir(parents=True, exist_ok=True)
    tex_blocks = []
    mean_ratios = {}  # name -> {tier: per-tier mean over langs of (per-lang mean over layers of ratio)}
    for name, fkey in MODELS:
        path = NORMS / f"{fkey}.json"
        data = json.load(open(path))
        # Sample to learn layer indices
        sample = data[0]
        kk = next(iter(sample["metrics"]))
        layers = sorted(int(li) for li in sample["metrics"][kk]["moe_raw"].get("per_layer", {}).keys())
        # Per-(lang, layer) ratio = moe_raw_norm / after_residual_norm.
        # Then per-layer per-tier = mean over langs of those ratios.
        # Headline per-tier = mean over langs of (per-lang mean over layers of the ratio).
        tier_lang_layer_ratio = {t: {} for t in TIERS}
        for ld in data:
            tier = TIER_MAP.get(ld["flores_code"])
            if tier is None: continue
            lang = ld["flores_code"]
            for k_key in ld["metrics"]:
                entry = ld["metrics"][k_key]
                moe_pl = entry.get("moe_raw", {}).get("per_layer", {})
                res_pl = entry.get("after_residual", {}).get("per_layer", {})
                if not moe_pl or not res_pl: continue
                for li in layers:
                    mv = moe_pl.get(str(li), {}).get("ref_norm")
                    rv = res_pl.get(str(li), {}).get("ref_norm")
                    if mv is not None and rv is not None and rv > 0:
                        tier_lang_layer_ratio[tier].setdefault(lang, {})[li] = mv / rv
                break

        print(f"\n--- {name} ({len(layers)} layers) ---")
        print(f" layer | " + " ".join(f"{t}".rjust(7) for t in TIERS) + "   T1/T5")
        layer_ratios = {}  # li -> {tier: ratio (mean over langs at that layer)}
        for li in layers:
            ratios = {}
            for t in TIERS:
                vs = [tier_lang_layer_ratio[t][lang][li]
                      for lang in tier_lang_layer_ratio[t]
                      if li in tier_lang_layer_ratio[t][lang]]
                ratios[t] = float(np.mean(vs)) if vs else None
            layer_ratios[li] = ratios
            cells = " ".join(f"{ratios[t]:7.3f}" if ratios[t] is not None else "   --  " for t in TIERS)
            t1t5 = (ratios["T1"]/ratios["T5"]) if (ratios["T1"] and ratios["T5"]) else None
            t1t5_str = f"{t1t5:6.2f}" if t1t5 is not None else "    --"
            print(f"  {li:>3}  | {cells}   {t1t5_str}")

        # Headline: per-lang mean over layers, then mean across langs in tier.
        mean_ratios[name] = {}
        for t in TIERS:
            per_lang_means = [np.mean(list(by_layer.values()))
                              for by_layer in tier_lang_layer_ratio[t].values() if by_layer]
            mean_ratios[name][t] = float(np.mean(per_lang_means)) if per_lang_means else None

        # Per-(lang, layer) cosine at k=4, point=moe_raw, from the JSON layer_means
        # (full devtest, all valid tokens — matches the MoE/Res aggregation).
        layer_cos = {li: {t: None for t in TIERS} for li in layers}
        for ld in data:
            tier = TIER_MAP.get(ld["flores_code"])
            if tier is None: continue
            entry = ld["metrics"].get("k4", {}).get("moe_raw", {}).get("per_layer", {})
            for li_str, vals in entry.items():
                li = int(li_str)
                if li in layer_cos and vals.get("cosine") is not None:
                    layer_cos[li].setdefault("_acc", {t: [] for t in TIERS})
                    layer_cos[li]["_acc"][tier].append(float(vals["cosine"]))
        for li in layers:
            acc = layer_cos[li].pop("_acc", {})
            for t in TIERS:
                vs = acc.get(t, [])
                layer_cos[li][t] = float(np.mean(vs)) if vs else None

        # Combined LaTeX table: cosine block then MoE/Res ratio block.
        tex_blocks.append(r"\begin{table}[t]")
        tex_blocks.append(r"\centering")
        tex_blocks.append(r"\small")
        ncos = len(TIERS); nrat = len(TIERS)
        tex_blocks.append(r"\begin{tabular}{l" + "r" * ncos + "r" * nrat + "}")
        tex_blocks.append(r"\toprule")
        tex_blocks.append(r" & " + rf"\multicolumn{{{ncos}}}{{c}}{{Cosine ($k{{=}}4$ vs $k{{=}}8$)}}"
                          + r" & " + rf"\multicolumn{{{nrat}}}{{c}}{{MoE/Res ratio}} \\")
        tex_blocks.append(rf"\cmidrule(lr){{2-{1+ncos}}} \cmidrule(lr){{{2+ncos}-{1+ncos+nrat}}}")
        tex_blocks.append(r"\textbf{Layer} & "
                          + " & ".join(rf"\textbf{{{t}}}" for t in TIERS) + " & "
                          + " & ".join(rf"\textbf{{{t}}}" for t in TIERS) + r" \\")
        tex_blocks.append(r"\midrule")
        for li in layers:
            r = layer_ratios[li]; c = layer_cos[li]
            cos_cells = " & ".join(f"{c[t]:.3f}" if c[t] is not None else "--" for t in TIERS)
            rat_cells = " & ".join(f"{r[t]:.3f}" if r[t] is not None else "--" for t in TIERS)
            tex_blocks.append(f"{li} & " + cos_cells + " & " + rat_cells + r" \\")
        tex_blocks.append(r"\bottomrule")
        tex_blocks.append(r"\end{tabular}")
        tex_blocks.append(rf"\caption{{{name}: per-layer cosine between unpruned ($k{{=}}8$) and "
                          rf"pruned ($k{{=}}4$) \texttt{{moe\_raw}} outputs (left block) and "
                          rf"MoE/Residual reference-norm ratio at $k{{=}}8$ (right block), per resource tier.}}")
        tex_blocks.append(rf"\label{{tab:moe_res_per_layer_{PAPER_LABEL[fkey]}}}")
        tex_blocks.append(r"\end{table}")
        tex_blocks.append("")

    tex_out.write_text("\n".join(tex_blocks) + "\n")
    print(f"\nWrote {tex_out}")

    # LaTeX: headline MoE/Residual ratio per tier — mean of per-layer ratios.
    main_tex_out = TABLE_DIR / "moe_res_ratio_tier.tex"
    main_blocks = []
    main_blocks.append(r"\begin{table}[t]")
    main_blocks.append(r"\centering")
    main_blocks.append(r"\small")
    main_blocks.append(r"\begin{tabular}{l" + "r" * len(TIERS) + "}")
    main_blocks.append(r"\toprule")
    main_blocks.append(r"\textbf{Model} & " +
                       " & ".join(rf"\textbf{{{t}}}" for t in TIERS) +
                       r" \\")
    main_blocks.append(r"\midrule")
    for name, _ in MODELS:
        r = mean_ratios[name]
        cells = [f"{r[t]:.3f}" for t in TIERS]
        main_blocks.append(rf"{name} & " + " & ".join(cells) + r" \\")
    main_blocks.append(r"\bottomrule")
    main_blocks.append(r"\end{tabular}")
    main_blocks.append(r"\caption{Per-tier MoE/Residual reference-norm ratio at $k{=}8$. "
                       r"Per (language, layer) ratio is $\|\text{moe\_raw}\|/\|\text{after\_residual}\|$; "
                       r"averaged over layers within each language, then over languages within tier. "
                       r"Increasing values from T5 to T1 indicate that the MoE branch occupies a larger "
                       r"fraction of the residual stream for low-resource languages, exposing them to "
                       r"greater signal loss under top-$k$ pruning.}")
    main_blocks.append(r"\label{tab:moe_res_ratio}")
    main_blocks.append(r"\end{table}")
    main_tex_out.write_text("\n".join(main_blocks) + "\n")
    print(f"Wrote {main_tex_out}")
    print("\n".join(main_blocks))


if __name__ == "__main__":
    main()
