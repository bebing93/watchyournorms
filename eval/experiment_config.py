"""Loads configs/experiments.json: model names, lm-eval task sets, global-alpha values.

This file is the single source of truth shared by the eval runners, the
launchers (scripts/common.sh) and the analysis scripts.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
_CFG = json.load(open(REPO / "configs" / "experiments.json"))
_LANGS = json.load(open(REPO / "configs" / "languages.json"))


def hf_name(model_key):
    return _CFG["models"][model_key]["hf_name"]


def router_cls(model_key):
    return _CFG["models"][model_key]["router_cls"]


def model_keys():
    return list(_CFG["models"])


def task_set(name):
    """Return (list of lm-eval task names, num_fewshot) for a task set."""
    ts = _CFG["task_sets"][name]
    tasks = ts["tasks"]
    if tasks == "from_languages":
        tasks = [f"belebele_{l['belebele_code']}" for l in _LANGS]
    return list(tasks), ts["num_fewshot"]


def task_set_names():
    return list(_CFG["task_sets"])


def global_alpha(model_key):
    """{r: alpha} for the reduced r values of a model."""
    return {int(k): float(v) for k, v in _CFG["global_alpha"][model_key].items()
            if not k.startswith("_")}


def alpha_grid(name):
    return [float(a) for a in _CFG["alpha_grid"][name]]


METHODS = ("topk", "global", "token")  # top-k reduction, global alpha, token alpha


def result_name(model_key, method, r, alpha=None):
    """File stem of an evaluation result: {model}_{method}_r{r}[_alpha{a}].

    method: "topk" (standard top-k reduction to r experts), "global" (global
    alpha) or "token" (token alpha). For "global", alpha defaults to the value
    in configs/experiments.json.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    name = f"{model_key}_{method}_r{r}"
    if method == "global":
        if alpha is None:
            alpha = global_alpha(model_key)[int(r)]
        name += f"_alpha{float(alpha):.2f}"
    return name


if __name__ == "__main__":
    # Tiny CLI for the bash launchers, e.g.
    #   python eval/experiment_config.py hf_name qwen3
    #   python eval/experiment_config.py tasks mmlu        -> comma-separated task list
    #   python eval/experiment_config.py fewshot mmlu
    #   python eval/experiment_config.py alpha qwen3 4     -> 0.7
    #   python eval/experiment_config.py alpha_grid global -> space-separated, 2 decimals
    #   python eval/experiment_config.py result_name qwen3 global 4 [alpha] -> qwen3_global_r4_alpha0.70
    import sys
    cmd, *args = sys.argv[1:]
    if cmd == "hf_name":
        print(hf_name(args[0]))
    elif cmd == "tasks":
        print(",".join(task_set(args[0])[0]))
    elif cmd == "fewshot":
        print(task_set(args[0])[1])
    elif cmd == "alpha":
        print(f"{global_alpha(args[0])[int(args[1])]:.2f}")
    elif cmd == "alpha_grid":
        print(" ".join(f"{a:.2f}" for a in alpha_grid(args[0])))
    elif cmd == "result_name":
        print(result_name(args[0], args[1], int(args[2]), float(args[3]) if len(args) > 3 else None))
    else:
        sys.exit(f"unknown command: {cmd}")
