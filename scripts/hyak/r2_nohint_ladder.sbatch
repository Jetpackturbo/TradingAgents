#!/bin/bash
# Blind GRPO ladder with train-OLS R² reward (no hints / seeds / scenario / oracle).
# Reuses existing planted worlds. Uniform DSL op list for every WORLD.
#
#   WORLD=uwtc_resting_vwap ORACLE_KEY=vwap_deviation PLANTED_FAMILY=vwap \
#     sbatch --export=ALL,WORLD,ORACLE_KEY,PLANTED_FAMILY scripts/hyak/r2_nohint_ladder.sbatch
#
#SBATCH --job-name=qe-r2-nohint
# Default target: gpu-l40 / gpu-l40-socialrl (same as successful hint-free VWAP 43906337).
# Override with sbatch --account/--partition/--gpus as needed for GrpTRES headroom.
#SBATCH --account=gpu-l40-socialrl
#SBATCH --partition=gpu-l40
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=10:00:00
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

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    NGPU="$(echo "$CUDA_VISIBLE_DEVICES" | awk -F, '{print NF}')"
elif [[ -n "${SLURM_GPUS_ON_NODE:-}" ]]; then
    NGPU="$(echo "$SLURM_GPUS_ON_NODE" | grep -oE '[0-9]+' | tail -1)"
else
    NGPU="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
fi
NGPU="${NGPU:-4}"
CPUS="${SLURM_CPUS_PER_TASK:-32}"
WORLD_DIR="$REPO_DIR/runs/worlds/$WORLD"
RUN_NAME="${WORLD}_r2_nohint_${SLURM_JOB_ID:-local}"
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

echo "== $(date -Is) R2_NOHINT world=$WORLD reward=$REWARD run=$RUN_DIR host=$(hostname) ngpu=$NGPU"
nvidia-smi --query-gpu=index,name,memory.total --format=csv

echo "== [1/5] R² CPU precheck (oracle / always-long / surrogates)"
python scripts/return_pred_precheck.py --worlds-root "$REPO_DIR/runs/worlds" \
    --only "$WORLD" --out "$RUN_DIR/precheck.json"

echo "== [2/5] make blind OCD config (reward=$REWARD)"
PROJECT="trading_agents_${WORLD}_r2_nohint"
python scripts/make_nohint_rft_config.py --world-dir "$WORLD_DIR" --run-dir "$RUN_DIR" \
    --model-path "$MODEL_DIR" --n-gpus "$NGPU" --steps "$STEPS" --reward-workers 16 \
    --ray-cpus $((CPUS - 16)) --project-name "$PROJECT" --reward "$REWARD"

export RUN_DIR
python - <<'PY'
"""Assert policy prompts have no planted labels / oracle / decoy / seed."""
from pathlib import Path
import json, os, re, sys
import pandas as pd
from quant_evolver.rft.config import RFTConfig
from quant_evolver.rft.dataset import write_prompt_parquet
from quant_evolver.utils.config import load_config
from synth_eval.prompt_hygiene import assert_no_leaks, find_oracle_decoy_fields, messages_blob

run = Path(os.environ["RUN_DIR"])
raw = load_config(run / "rft_config.yaml")
rft = RFTConfig.from_dict(raw.get("rft", raw))
assert rft.mode == "ocd", rft.mode
assert rft.reward_impl == "ground_truth"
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
        msgs = prompt
        text = "\n".join((m.get("content") if isinstance(m, dict) else str(m)) for m in prompt)
    else:
        msgs = [{"role": "user", "content": str(prompt)}]
        text = str(prompt)
    if i == 0:
        prompt0 = text
        (sample / "prompt0.txt").write_text(text)
    try:
        assert_no_leaks(text, role="policy", where=f"row{i}")
    except AssertionError as exc:
        leaks.append((i, str(exc)))
    od = find_oracle_decoy_fields(text)
    if od:
        leaks.append((i, f"oracle_decoy:{od}"))
    for pat in (r"\bdecoy\b", r"\bplanted\b", r"Seed expression:", r"Mutation hints:",
                r"You are given a seed factor"):
        if re.search(pat, text, flags=re.IGNORECASE):
            leaks.append((i, pat))
    ex = row["extra_info"]
    if hasattr(ex, "item"):
        ex = ex.item()
    if not isinstance(ex, dict):
        try:
            ex = dict(ex)
        except Exception:
            ex = {}
    if ex.get("seed_expr") or ex.get("seed_id"):
        leaks.append((i, f"seed_meta={ex.get('seed_expr')!r}/{ex.get('seed_id')!r}"))
if leaks:
    print("PROMPT_LEAK_FAIL", leaks[:40])
    sys.exit(2)
# Uniform op catalog: book ops + vwap always present (not world-gated).
assert "buy_orders" in prompt0 and "sell_orders" in prompt0
assert re.search(r"\bvwap\b", prompt0)
print("PROMPT_LEAK_OK", path)
print("uniform_ops buy_orders/sell_orders/vwap present")
print("reward_evaluator", rft.reward_evaluator)
PY

echo "== [3/5] GRPO training ($STEPS steps, mode=ocd, reward=$REWARD)"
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
if [[ -f "$RUN_DIR/posteval/report.md" ]]; then
    head -40 "$RUN_DIR/posteval/report.md" || true
fi
# Training success matters more than the optional gate; keep job green if train finished.
exit 0
