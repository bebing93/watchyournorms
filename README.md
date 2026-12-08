# Watch Your Norms: On Test-Time Expert Reduction in Multilingual MoEs

Code for the paper [*Watch Your Norms: On Test-Time Expert Reduction in
Multilingual MoEs*](https://aclanthology.org/2026.emnlp-main.2389/)
(Benedikt Ebing and Goran Glavaš, University of Würzburg).

All commands run from the repository root. Model keys: `qwen3`, `qwen35`,
`gemma4` (main paper); `mixtral`, `gptoss`, `olmoe` (appendix).
Task sets: `belebele`, `mmlu`, `xcopa_xstory`.

## Step 1: Install

```bash
uv venv --python 3.13
source .venv/bin/activate
uv pip install -e .            # pinned versions used for the paper
```

## Step 2: Log in to the Hugging Face Hub

The models and `openlanguagedata/flores_plus` are gated:

```bash
huggingface-cli login
```

The main models were run on 4x H100 80GB (`device_map="auto"`).

## Step 3: Run the evaluations

For each model and task set:

```bash
# top-k reduction, r = 8..2
bash scripts/eval/topk_lmeval.sh         MODEL TASKSET
bash scripts/eval/translation.sh         MODEL topk

# global alpha, r = 7..2
bash scripts/eval/global_alpha_lmeval.sh MODEL TASKSET
bash scripts/eval/translation.sh         MODEL global

# token alpha, r = 7..2
bash scripts/eval/token_alpha_lmeval.sh  MODEL TASKSET
bash scripts/eval/translation.sh         MODEL token
```

Results are written to `results/<task set>/` and `results/translation/` as
`{model}_{topk|global|token}_r{r}[_alpha{a}]`.

## Step 4: Run the routing analysis

```bash
bash scripts/routing/norms.sh               MODEL   # cosine and norm statistics
bash scripts/routing/global_alpha_grid.sh   MODEL   # global-alpha grid search
bash scripts/routing/token_alpha_weights.sh MODEL   # token-alpha statistics
bash scripts/routing/token_alpha_grid.sh    MODEL   # optional, Section 5 cosines (qwen3, qwen35)
```

## Step 5: Run the appendix models

```bash
bash scripts/appendix/mixtral.sh
bash scripts/appendix/gptoss.sh
bash scripts/appendix/olmoe.sh
```

## Step 6: Build all tables and figures

```bash
bash scripts/make_paper_artifacts.sh    # -> paper_out/{tables,plots,text}/
```

The analysis scripts run on CPU. To use results stored elsewhere, set
`WYN_RESULTS=/path/to/results`; to write somewhere else, set `WYN_OUT=/path`.
Each script in `analysis/` can also be run on its own, e.g.
`python analysis/main_table.py`.

| Paper | Script (`analysis/`) |
|---|---|
| Fig. 1 | `plot_qwen35_overall_retention.py`, `plot_qwen35_t5t1_gap.py` |
| Table 1 | `main_table.py` |
| Fig. 2, Fig. 3 | `plot_retention_topk.py` |
| Table 2 | `cosine_tier_table.py`, `norm_ratio_tier_table.py` |
| Fig. 4 | `plot_norm_ratio_per_layer.py` |
| Fig. 5 | `plot_retention_interventions.py` |
| Table 3 | `alpha_values_table.py` |
| Fig. 6 | `plot_gap_interventions.py` |
| Appendix tables | `norm_overshoot_table.py`, `gap_robustness_table.py`, `appendix_models_tables.py`, `language_coverage_table.py`, `per_model_table.py`, `per_task_table.py` |

## License

This code is released under the [Apache License 2.0](LICENSE).

## Citation

```bibtex
@inproceedings{ebing-glavas-2026-watch,
    title = "Watch Your Norms: On Test-Time Expert Reduction in Multilingual {M}o{E}s",
    author = "Ebing, Benedikt  and
      Glava{\v{s}}, Goran",
    editor = "Lee, Hung-Yi  and
      Dev, Sunipa  and
      Li, Junyi Jessy  and
      Elliott, Desmond",
    booktitle = "Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing",
    month = oct,
    year = "2026",
    address = "Budapest, Hungary",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.emnlp-main.2389/",
    doi = "10.18653/2026.emnlp-main.2389",
    pages = "54296--54341",
    ISBN = "979-8-89176-459-0"
}
```
