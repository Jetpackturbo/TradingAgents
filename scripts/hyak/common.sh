# Shared settings for the Hyak (klone) jobs. Sourced by every script in scripts/hyak/.
# Override any of these by exporting it before calling sbatch / the submit script.

: "${HYAK_ROOT:=/gscratch/socialrl/$USER}"                  # big, fast storage (home quota is small)
: "${REPO_DIR:=$(pwd)}"                                      # this repository (callers cd here first)
: "${CONDA_DIR:=$HYAK_ROOT/miniforge3}"
: "${ENV_PREFIX:=$HYAK_ROOT/envs/trading-agents-rft}"
: "${MODEL_ID:=Qwen/Qwen3-1.7B}"
: "${MODEL_DIR:=$HYAK_ROOT/models/Qwen3-1.7B}"
# Post-run portfolio-memo judge (see SPEC.md). Writer defaults to MODEL_DIR.
: "${JUDGE_MODEL_ID:=Qwen/Qwen3-8B}"
: "${JUDGE_MODEL_DIR:=$HYAK_ROOT/models/Qwen3-8B}"
: "${WRITER_MODEL_DIR:=$MODEL_DIR}"
: "${HF_HOME:=$HYAK_ROOT/hf_cache}"
export HYAK_ROOT REPO_DIR CONDA_DIR ENV_PREFIX MODEL_ID MODEL_DIR \
    JUDGE_MODEL_ID JUDGE_MODEL_DIR WRITER_MODEL_DIR HF_HOME

# After posteval: generate analyst memo + Qwen~8B judge. Skips if judge weights missing.
run_portfolio_memo_if_available() {
    local run_dir="$1"
    if [[ ! -f "$JUDGE_MODEL_DIR/config.json" ]]; then
        echo "== portfolio_memo SKIP (no judge weights at $JUDGE_MODEL_DIR); download with setup or snapshot_download"
        return 0
    fi
    local writer="${WRITER_MODEL_DIR}"
    [[ -f "$writer/config.json" ]] || writer="$MODEL_DIR"
    echo "== portfolio_memo (writer=$writer judge=$JUDGE_MODEL_DIR)"
    python scripts/run_portfolio_memo.py --run-dir "$run_dir" \
        --writer-model "$writer" --judge-model "$JUDGE_MODEL_DIR"
}

activate_env() {
    # conda's activate scripts read unset variables, which `set -u` would turn into errors.
    set +u
    # shellcheck disable=SC1091
    source "$CONDA_DIR/etc/profile.d/conda.sh"
    conda activate "$ENV_PREFIX"
    set -u
    export PYTHONPATH="$REPO_DIR/third_party/QuantEvolver:$REPO_DIR:${PYTHONPATH:-}"
}
