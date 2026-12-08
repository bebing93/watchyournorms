# Shared settings and helpers, sourced by every launcher in scripts/.
#
# Launchers run from the repository root (so configs/, results/ and tasks/
# resolve) and are plain bash: run them directly or wrap them in your
# scheduler (e.g. `sbatch --gres=gpu:4 ...`). Main-body models were run on
# 4x H100 80GB with device_map="auto".
#
# Models, task sets and global-alpha values come from configs/experiments.json.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON="${PYTHON:-python}"
KS_ALL="8 7 6 5 4 3 2"

cfg() { ${PYTHON} eval/experiment_config.py "$@"; }   # see eval/experiment_config.py
model_name()     { cfg hf_name "$1"; }
lmeval_tasks()   { cfg tasks "$1"; }
lmeval_fewshot() { cfg fewshot "$1"; }
global_alpha()   { cfg alpha "$1" "$2"; }
alpha_grid()     { cfg alpha_grid "$1"; }
result_name()    { cfg result_name "$@"; }   # MODEL METHOD R [ALPHA] -> {model}_{method}_r{r}[_alpha{a}]

# Top-k reduction to r experts with eval/run_topk.py, copied to
# results/{task_set}/{model}_topk_r{r}.json.
#   lmeval_topk MODEL_KEY TASK_SET R
lmeval_topk() {
    local key=$1 task_set=$2 k=$3
    local raw="results/raw/${task_set}/${key}_topk_r${k}"
    local out="results/${task_set}/$(result_name "${key}" topk "${k}").json"
    ${PYTHON} eval/run_topk.py \
        --model_name "$(model_name "${key}")" --top_k "${k}" \
        --tasks "$(lmeval_tasks "${task_set}")" --num_fewshot "$(lmeval_fewshot "${task_set}")" \
        --batch_size 4 --output_dir "${raw}"
    mkdir -p "$(dirname "${out}")"
    cp "${raw}/results.json" "${out}"
}

# Norm/direction analysis (routing/norm_direction_analysis.py) of one model,
# written to OUT_DIR/{model}.json.
#   norm_analysis MODEL_KEY OUT_DIR [extra args...]
norm_analysis() {
    local key=$1 out_dir=$2; shift 2
    ${PYTHON} routing/norm_direction_analysis.py --model_name "$(model_name "${key}")" \
        --output_name "${key}" --output_dir "${out_dir}" --batch_size 4 "$@"
}

# One norm_analysis run per alpha of a grid in configs/experiments.json,
# written to OUT_BASE/alpha_{a}/{model}.json.
#   run_alpha_grid MODEL_KEY GRID_NAME OUT_BASE SCALE_FLAG [extra args...]
# alpha = 1.00 is run without the scale flag (the unscaled pass).
run_alpha_grid() {
    local key=$1 grid=$2 out_base=$3 flag=$4; shift 4
    local a scale
    for a in $(alpha_grid "${grid}"); do
        scale=(); [ "${a}" != "1.00" ] && scale=("${flag}" "${a}")
        norm_analysis "${key}" "${out_base}/alpha_${a}" "$@" "${scale[@]}"
    done
}
