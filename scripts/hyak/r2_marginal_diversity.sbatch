#!/bin/bash
# Diversity VARIANT of the R² nohint GRPO ladder (baseline scripts/configs untouched).
# Reward = blend of train-standalone R² and incremental multi-factor archive R².
# Prompts identical to baseline nohint (no hints / seeds / oracle). Sampling: higher
# temperature + small entropy bonus + larger group size.
#
#   WORLD=uwtc_resting_vwap_noisy_r2 ORACLE_KEY=vwap_deviation \
#     sbatch --export=ALL,WORLD,ORACLE_KEY scripts/hyak/r2_marginal_diversity.sbatch
#
#SBATCH --job-name=qe-r2-margdiv
#SBATCH --account=gpu-l40-socialrl
#SBATCH --partition=gpu-l40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source scripts/hyak/common.sh
activate_env

WORLD="${WORLD:?set WORLD}"
ORACLE_KEY="${ORACLE_KEY:-}"
PLANTED_FAMILY="${PLANTED_FAMILY:-}"
STEPS="${STEPS:-60}"
REWARD="${REWARD:-return_pred}"
TEMPERATURE="${TEMPERATURE:-1.3}"
ENTROPY_COEFF="${ENTROPY_COEFF:-0.01}"
ROLLOUT_N="${ROLLOUT_N:-16}"
MARGINAL_ALPHA="${MARGINAL_ALPHA:-0.7}"
SEED="${SEED:-0}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    NGPU="$(echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}')"
elif [[ -n "${SLURM_GPUS_ON_NODE:-}" ]]; then
    NGPU="$(echo "$SLURM_GPUS_ON_NODE" | grep -oE '[0-9]+' | tail -1)"
else
    NGPU="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
fi
NGPU="${NGPU:-2}"
CPUS="${SLURM_CPUS_PER_TASK:-16}"
WORLD_DIR="$REPO_DIR/runs/worlds/$WORLD"
RUN_NAME="${WORLD}_r2_margdiv_${SLURM_JOB_ID:-local}"
RUN_DIR="$REPO_DIR/runs/hyak/$RUN_NAME"
mkdir -p "$RUN_DIR" logs

if [[ ! -d "$WORLD_DIR/train/data" ]]; then
    echo "FATAL: missing existing world at $WORLD_DIR"
    exit 1
fi

export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
unset ROCR_VISIBLE_DEVICES
export RAY_TMPDIR="/tmp/ray_${SLURM_JOB_ID:-$$}"
mkdir -p "$RAY_TMPDIR"
trap 'ray stop --force >/dev/null 2>&1 || true; rm -rf "$RAY_TMPDIR"' EXIT

echo "== $(date -Is) R2_MARGDIV world=$WORLD alpha=$MARGINAL_ALPHA temp=$TEMPERATURE entropy=$ENTROPY_COEFF rollout_n=$ROLLOUT_N run=$RUN_DIR"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

echo "== [1/5] R² CPU precheck"
python scripts/return_pred_precheck.py --worlds-root "$REPO_DIR/runs/worlds" \
    --only "$WORLD" --out "$RUN_DIR/precheck.json"

echo "== [2/5] make blind OCD config (reward_impl=marginal_r2)"
PROJECT="trading_agents_${WORLD}_r2_margdiv"
python scripts/make_nohint_rft_config.py --world-dir "$WORLD_DIR" --run-dir "$RUN_DIR" \
    --model-path "$MODEL_DIR" --n-gpus "$NGPU" --steps "$STEPS" --reward-workers 1 \
    --ray-cpus "$(( CPUS > 4 ? CPUS - 4 : CPUS ))" --project-name "$PROJECT" --reward "$REWARD" \
    --reward-impl marginal_r2 --temperature "$TEMPERATURE" --entropy-coeff "$ENTROPY_COEFF" \
    --rollout-n "$ROLLOUT_N" --marginal-alpha "$MARGINAL_ALPHA" --seed "$SEED"

# Mark variant explicitly (baseline rft_config_nohint archive also written by maker).
cp "$RUN_DIR/rft_config.yaml" "$RUN_DIR/rft_config_marginal_diversity.yaml"

export RUN_DIR
python - <<'PY'
"""Prompt hygiene (same as baseline); allow reward_impl=marginal_r2."""
from pathlib import Path
import json, os, re, sys
import pandas as pd
from quant_evolver.rft.config import RFTConfig
from quant_evolver.rft.dataset import write_prompt_parquet
from quant_evolver.utils.config import load_config
from synth_eval.prompt_hygiene import assert_no_leaks, find_oracle_decoy_fields

run = Path(os.environ["RUN_DIR"])
raw = load_config(run / "rft_config.yaml")
rft = RFTConfig.from_dict(raw.get("rft", raw))
assert rft.mode == "ocd", rft.mode
assert rft.reward_impl == "marginal_r2", rft.reward_impl
sample = run / "prompt_leak_check"
sample.mkdir(exist_ok=True)
path = write_prompt_parquet(rft, sample / "train_sample.parquet", "train", n_tasks=8)
df = pd.read_parquet(path)
leaks = []
prompt0 = ""
for i, row in df.iterrows():
    prompt = row["prompt"]
    if isinstance(prompt, str):
        try:
            prompt = json.loads(prompt)
        except Exception:
            pass
    if isinstance(prompt, (list, tuple)):
        text = "\n".join((m.get("content") if isinstance(m, dict) else str(m)) for m in prompt)
    else:
        text = str(prompt)
    if i == 0:
        prompt0 = text
        (sample / "prompt0.txt").write_text(text)
    try:
        assert_no_leaks(text, role="policy", where=f"row{i}")
    except AssertionError as exc:
        leaks.append((i, str(exc)))
    if find_oracle_decoy_fields(text):
        leaks.append((i, "oracle_decoy"))
    for pat in (r"\bdecoy\b", r"\bplanted\b", r"Seed expression:", r"Mutation hints:"):
        if re.search(pat, text, flags=re.IGNORECASE):
            leaks.append((i, pat))
if leaks:
    print("PROMPT_LEAK_FAIL", leaks[:40])
    sys.exit(2)
assert "buy_orders" in prompt0 and "sell_orders" in prompt0
assert re.search(r"\bvwap\b", prompt0)
print("PROMPT_LEAK_OK", path)
print("reward_impl", rft.reward_impl, "temperature", rft.temperature)
PY

echo "== [3/5] GRPO training ($STEPS steps, marginal_r2)"
python -m quant_evolver.rft.verl_main --config "$RUN_DIR/rft_config.yaml" 2>&1 | tee "$RUN_DIR/train.log"

echo "== [4/5] return-pred posteval + dominant families"
PE_ARGS=(--rollout-dir "$RUN_DIR/pure_verl/experiments/$RUN_NAME/rollout_log"
         --world-dir "$WORLD_DIR" --precheck "$RUN_DIR/precheck.json"
         --out "$RUN_DIR/posteval" --run-dir "$RUN_DIR" --workers 16)
[[ -n "$ORACLE_KEY" ]] && PE_ARGS+=(--oracle-key "$ORACLE_KEY")
[[ -n "$PLANTED_FAMILY" ]] && PE_ARGS+=(--planted-family-substr "$PLANTED_FAMILY")
set +e
python scripts/return_pred_posteval.py "${PE_ARGS[@]}"
pe_rc=$?
set -e

echo "== [5/5] blind portfolio memo + judge"
run_portfolio_memo_if_available "$RUN_DIR" || echo "portfolio_memo non-fatal FAIL"

echo "== $(date -Is) done run=$RUN_DIR pe_rc=$pe_rc"
[[ -f "$RUN_DIR/posteval/report.md" ]] && head -40 "$RUN_DIR/posteval/report.md" || true
exit 0
