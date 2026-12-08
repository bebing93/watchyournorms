"""Central paths for the analysis scripts.

RESULTS  -- root of the experiment outputs (default: <repo>/results).
            Override with the env var WYN_RESULTS.
OUT      -- where LaTeX tables / figures are written (default: <repo>/paper_out).
            Override with the env var WYN_OUT.
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(os.environ.get("WYN_RESULTS", ROOT / "results"))
OUT = Path(os.environ.get("WYN_OUT", ROOT / "paper_out"))
TABLE_DIR = OUT / "tables"
PLOT_DIR = OUT / "plots"
TEXT_DIR = OUT / "text"

LANG_CFG = ROOT / "configs" / "languages.json"
LANGUAGES = json.load(open(LANG_CFG))

# Global-alpha values per model and r (single source: configs/experiments.json)
import sys as _sys
_sys.path.insert(0, str(ROOT / "eval"))
from experiment_config import global_alpha as _global_alpha, result_name  # noqa: E402
GLOBAL_ALPHA = {m: _global_alpha(m) for m in ("qwen3", "qwen35", "gemma4")}

# Result directories written by scripts/ (see README).
NORMS = RESULTS / "norms"                              # {model}.json, {model}_per_token.parquet
NORMS_APPENDIX = RESULTS / "norms_appendix"            # {model}.json (Mixtral, GPT-OSS)
GLOBAL_ALPHA_GRID = RESULTS / "global_alpha_grid"      # alpha_{a}/{model}[_per_token.parquet|.json]
TOKEN_ALPHA_GRID = RESULTS / "token_alpha_grid"        # alpha_{a}/{model}_per_token.parquet
TOKEN_ALPHA_WEIGHTS = RESULTS / "token_alpha_weights"  # {model}_per_token.parquet


def result_path(task, model, method, r, alpha=None):
    """Evaluation result of `model` under `method` (topk | global | token) at r.

    task: belebele | mmlu | xcopa_xstory | belebele_eng | translation.
    Global alpha defaults to configs/experiments.json; alpha = 1.00 is plain
    top-k reduction, so the top-k result is returned.
    """
    if method == "global":
        if alpha is None:
            alpha = _global_alpha(model)[int(r)]
        if round(float(alpha), 2) == 1.0:
            method, alpha = "topk", None
    stem = result_name(model, method, r, alpha)
    if task == "translation":
        return RESULTS / "translation" / f"{stem}_x2en.jsonl"
    return RESULTS / task / f"{stem}.json"


def alpha_dirs(grid_dir, model, suffix="_per_token.parquet"):
    """{alpha string: path} of the grid runs of `model` in grid_dir/alpha_{a}/."""
    out = {}
    for d in sorted(Path(grid_dir).glob("alpha_*")):
        p = d / f"{model}{suffix}"
        if p.exists():
            out[d.name.replace("alpha_", "")] = p
    return out

# Language-tier lookup: {"languages": {name: {"tier": t}}}
TIER_AGG = {"languages": {l["name"]: {"tier": l["tier"]} for l in LANGUAGES}}

for _d in (TABLE_DIR, PLOT_DIR, TEXT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
