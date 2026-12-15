#!/bin/bash
# Submit marginal-R² diversity variant on noisy VWAP then joint 80/20 (baseline untouched).
#
#   bash scripts/hyak/submit_marginal_diversity_r2.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source scripts/hyak/common.sh
mkdir -p logs

ACCOUNT="${ACCOUNT:-gpu-l40-socialrl}"
PARTITION="${PARTITION:-gpu-l40}"
GPUS="${GPUS:-2}"
CPUS="${CPUS:-16}"
MEM="${MEM:-128G}"
SEED="${SEED:-0}"

submit_one() {
    local world="$1" oracle="$2" planted="$3" dep="${4:-}"
    local export="ALL,WORLD=${world},ORACLE_KEY=${oracle},PLANTED_FAMILY=${planted},REWARD=return_pred,SEED=${SEED},TEMPERATURE=1.3,ENTROPY_COEFF=0.01,ROLLOUT_N=16,MARGINAL_ALPHA=0.7"
    local args=(
        --parsable
        --account="$ACCOUNT"
        --partition="$PARTITION"
        --gpus="$GPUS"
        --cpus-per-task="$CPUS"
        --mem="$MEM"
        --export="$export"
    )
    if [[ -n "$dep" ]]; then
        args+=(--dependency="afterany:${dep}")
    fi
    args+=(scripts/hyak/r2_marginal_diversity.sbatch)
    sbatch "${args[@]}"
}

echo "Submitting marginal-R² diversity variant on account=$ACCOUNT partition=$PARTITION gpus=$GPUS seed=$SEED…"
J_NOISY=$(submit_one uwtc_resting_vwap_noisy_r2 vwap_deviation vwap)
echo "  noisy VWAP  job $J_NOISY  (first)"
J_JOINT=$(submit_one uwtc_resting_joint_impulse80_vwap20 book_impulse "book imbalance" "$J_NOISY")
echo "  joint 80/20 job $J_JOINT  (after $J_NOISY)"

cat > logs/marginal_diversity_r2_jobs.txt <<EOF
account=$ACCOUNT
partition=$PARTITION
gpus=$GPUS
seed=$SEED
variant=marginal_r2+temp1.3+entropy0.01+rollout_n16
noisy_vwap=$J_NOISY
joint_impulse80_vwap20=$J_JOINT
baseline_noisy=44076283
baseline_joint=44077029
EOF
echo "wrote logs/marginal_diversity_r2_jobs.txt"
squeue -u "$USER" -o '%.18i %.12P %.10a %.20j %.8T %.6b %R' | head -20
