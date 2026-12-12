#!/bin/bash
# Submit noisy VWAP then joint impulse80/VWAP20 R² nohint GRPO jobs (2 GPUs, chained).
#
#   bash scripts/hyak/submit_noisy_joint_r2.sh
#   GPUS=2 bash scripts/hyak/submit_noisy_joint_r2.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source scripts/hyak/common.sh
mkdir -p logs

ACCOUNT="${ACCOUNT:-gpu-l40-socialrl}"
PARTITION="${PARTITION:-gpu-l40}"
GPUS="${GPUS:-2}"
# 16 CPUs / 128G avoids AssocGrpCpuLimit when the account is busy (32/256G matched the clean ladder).
CPUS="${CPUS:-16}"
MEM="${MEM:-128G}"

submit_one() {
    local world="$1" oracle="$2" planted="$3" dep="${4:-}"
    local export="ALL,WORLD=${world},ORACLE_KEY=${oracle},PLANTED_FAMILY=${planted},REWARD=return_pred"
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
    args+=(scripts/hyak/r2_nohint_ladder.sbatch)
    sbatch "${args[@]}"
}

echo "Submitting noisy VWAP + joint impulse/VWAP on account=$ACCOUNT partition=$PARTITION gpus=$GPUS…"
J_NOISY=$(submit_one uwtc_resting_vwap_noisy_r2 vwap_deviation vwap)
echo "  noisy VWAP  job $J_NOISY  (first)"
J_JOINT=$(submit_one uwtc_resting_joint_impulse80_vwap20 book_impulse "book imbalance" "$J_NOISY")
echo "  joint 80/20 job $J_JOINT  (after $J_NOISY)"

cat > logs/noisy_joint_r2_jobs.txt <<EOF
account=$ACCOUNT
partition=$PARTITION
gpus=$GPUS
noisy_vwap=$J_NOISY
joint_impulse80_vwap20=$J_JOINT
EOF
echo "wrote logs/noisy_joint_r2_jobs.txt"
squeue -u "$USER" -o '%.18i %.12P %.10a %.20j %.8T %.6b %R' | head -20
