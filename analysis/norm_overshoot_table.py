#!/usr/bin/env python3
"""Per-k MoE/Residual norm-overshoot table.

For each (model, k): same per-layer quantity as the norm-overshoot plot
(pruned ||moe_raw|| / pruned ||after_residual|| per layer), then averaged
over layers using the same recipe as the cosine and MoE/Res tier tables:
  per (lang, layer) ratio -> mean over layers per lang -> mean over langs.

Outputs both plain text and LaTeX (rows=k, columns=model). The k=8 row is
the unpruned baseline; the overshoot row reports the ratio of the pruned
MoE/Res ratio to the k=8 baseline.
"""
import json
from pathlib import Path
import numpy as np
from paths import ROOT, RESULTS, TABLE_DIR, PLOT_DIR, TEXT_DIR, TIER_AGG, NORMS  # noqa: F401

CLEAN = RESULTS

MODELS = [
    ("Qwen3-30B-A3B",   "qwen3"),
    ("Qwen3.5-35B-A3B", "qwen35"),
    ("Gemma4-26B-A4B",  "gemma4"),
]

KS_PRUNED = [7, 6, 5, 4, 3, 2]


def per_lang_layer_ratio_at_k(data, k_key):
    """Per (lang, layer) pruned ratio: ||moe_raw_pruned|| / ||after_residual_pruned||."""
    out = {}  # lang -> {layer: ratio}
    for ld in data:
        lang = ld["flores_code"]
        entry = ld["metrics"].get(k_key, {})
        moe_pl = entry.get("moe_raw", {}).get("per_layer", {})
        res_pl = entry.get("after_residual", {}).get("per_layer", {})
        if not moe_pl or not res_pl:
            continue
        for li_str, mvals in moe_pl.items():
            r = res_pl.get(li_str)
            if r is None: continue
            li = int(li_str)
            m_ref = mvals.get("ref_norm"); r_ref = r.get("ref_norm")
            m_nr  = mvals.get("norm_ratio"); r_nr  = r.get("norm_ratio")
            if None in (m_ref, r_ref, m_nr, r_nr): continue
            mk = m_ref * m_nr
            rk = r_ref * r_nr
            if rk > 0:
                out.setdefault(lang, {})[li] = mk / rk
    return out


def per_lang_layer_ratio_unpruned(data):
    """Per (lang, layer) unpruned ratio: ||moe_raw|| / ||after_residual|| (k=8)."""
    out = {}
    for ld in data:
        lang = ld["flores_code"]
        for k_key in ld["metrics"]:
            entry = ld["metrics"][k_key]
            moe_pl = entry.get("moe_raw", {}).get("per_layer", {})
            res_pl = entry.get("after_residual", {}).get("per_layer", {})
            if not moe_pl or not res_pl: continue
            for li_str, mvals in moe_pl.items():
                r = res_pl.get(li_str)
                if r is None: continue
                li = int(li_str)
                m_ref = mvals.get("ref_norm"); r_ref = r.get("ref_norm")
                if m_ref is None or r_ref is None or r_ref <= 0: continue
                out.setdefault(lang, {})[li] = m_ref / r_ref
            break  # ref_norm is identical across k_keys for the same (lang, layer)
    return out


def aggregate(lang_layer):
    """Mean over layers per lang, then mean over langs."""
    if not lang_layer: return None
    per_lang_means = []
    for lang, layers in lang_layer.items():
        if layers:
            per_lang_means.append(np.mean(list(layers.values())))
    return float(np.mean(per_lang_means)) if per_lang_means else None


def main():
    out_txt = TEXT_DIR / "norm_overshoot_table.txt"
    out_tex = TABLE_DIR / "norm_overshoot_table.tex"
    out_tex.parent.mkdir(parents=True, exist_ok=True)

    # Aggregate per (model, k)
    per_model = {}  # name -> {k: ratio}, plus key "ref" for k=8
    for name, fkey in MODELS:
        data = json.load(open(NORMS / f"{fkey}.json"))
        per_model[name] = {"ref": aggregate(per_lang_layer_ratio_unpruned(data))}
        for k in KS_PRUNED:
            per_model[name][k] = aggregate(per_lang_layer_ratio_at_k(data, f"k{k}"))

    # Plain text
    lines = []
    e = lines.append
    e(f"\n=== Per-k MoE/Residual norm ratio (pruned forward), averaged over layers and languages ===")
    e(f"{'k':>4} | " + " ".join(f"{name:>20}" for name, _ in MODELS))
    e(f"{'8':>4} | " + " ".join(f"{per_model[name]['ref']:>20.3f}" for name, _ in MODELS))
    for k in KS_PRUNED:
        e(f"{k:>4} | " + " ".join(f"{per_model[name][k]:>20.3f}" for name, _ in MODELS))

    # Overshoot factor: pruned_ratio / k=8 baseline (>=1 means overshoot)
    e(f"\n=== Overshoot factor (pruned / k=8 baseline) ===")
    e(f"{'k':>4} | " + " ".join(f"{name:>20}" for name, _ in MODELS))
    for k in KS_PRUNED:
        e(f"{k:>4} | " + " ".join(
            f"{per_model[name][k]/per_model[name]['ref']:>20.3f}" for name, _ in MODELS))

    print("\n".join(lines))
    out_txt.write_text("\n".join(lines) + "\n")

    # LaTeX — two columns per model (raw ratio, overshoot factor)
    tex = []
    a = tex.append
    ncols = 2 * len(MODELS)
    a(r"\begin{table}[t]")
    a(r"\centering")
    a(r"\small")
    a(r"\begin{tabular}{l" + "rr" * len(MODELS) + "}")
    a(r"\toprule")
    a(r" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{\textbf{{{name}}}}}"
                          for name, _ in MODELS) + r" \\")
    a(" ".join(rf"\cmidrule(lr){{{2+2*i}-{3+2*i}}}" for i in range(len(MODELS))))
    a(r"\textbf{$k$} & " + " & ".join(["ratio & overshoot"] * len(MODELS)) + r" \\")
    a(r"\midrule")
    # k=8 baseline row: ratio shown, overshoot = 1 by definition
    ref_row = "8 (ref)"
    for name, _ in MODELS:
        ref_row += f" & {per_model[name]['ref']:.3f} & 1.000"
    a(ref_row + r" \\")
    a(r"\midrule")
    for k in KS_PRUNED:
        row = str(k)
        for name, _ in MODELS:
            ratio = per_model[name][k]
            ovr = ratio / per_model[name]["ref"]
            row += f" & {ratio:.3f} & {ovr:.3f}"
        a(row + r" \\")
    a(r"\bottomrule")
    a(r"\end{tabular}")
    a(r"\caption{Per-$k$ MoE/Residual norm-overshoot, by model. "
      r"\textit{ratio} = $\|\text{moe\_raw}_{k}\| / \|\text{after\_residual}_{k}\|$ averaged "
      r"over (language, layer); \textit{overshoot} = ratio at $k$ divided by ratio at $k{=}8$.}")
    a(r"\label{tab:norm_overshoot_k}")
    a(r"\end{table}")
    out_tex.write_text("\n".join(tex) + "\n")
    print(f"\nWrote {out_txt}\nWrote {out_tex}")


if __name__ == "__main__":
    main()
