#!/bin/bash
# Submit sequential blind R² GRPO ladder (VWAP first).
# Default: gpu-l40 / gpu-l40-socialrl. Set GPUS=2 when group GrpTRES cannot fit 4.
#
#   bash scripts/hyak/submit_r2_nohint_ladder.sh
#   GPUS=2 bash scripts/hyak/submit_r2_nohint_ladder.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"
source scripts/hyak/common.sh
mkdir -p logs

ACCOUNT="${ACCOUNT:-gpu-l40-socialrl}"
PARTITION="${PARTITION:-gpu-l40}"
GPUS="${GPUS:-4}"
CPUS="${CPUS:-32}"
MEM="${MEM:-256G}"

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

echo "Submitting R² nohint ladder on account=$ACCOUNT partition=$PARTITION gpus=$GPUS…"
J_VWAP=$(submit_one uwtc_resting_vwap vwap_deviation vwap)
echo "  VWAP     job $J_VWAP  (first)"
J_MOM=$(submit_one uwtc_resting_mom momentum momentum "$J_VWAP")
echo "  momentum job $J_MOM  (after $J_VWAP)"
J_UP=$(submit_one uwtc_resting_up always_long always-long "$J_MOM")
echo "  always-up job $J_UP  (after $J_MOM)"
J_IMP=$(submit_one uwtc_resting_book_impulse book_impulse "book imbalance" "$J_UP")
echo "  impulse  job $J_IMP  (after $J_UP)"
J_RAMP=$(submit_one uwtc_resting_book_ramp book_ramp "book imbalance" "$J_IMP")
echo "  ramp     job $J_RAMP  (after $J_IMP)"

cat > logs/r2_nohint_ladder_jobs.txt <<EOF
account=$ACCOUNT
partition=$PARTITION
gpus=$GPUS
vwap=$J_VWAP
mom=$J_MOM
up=$J_UP
impulse=$J_IMP
ramp=$J_RAMP
cancelled_prior=43911620-43911624
EOF
echo "wrote logs/r2_nohint_ladder_jobs.txt"
squeue -u "$USER" -o '%.18i %.12P %.10a %.20j %.8T %.6b %R' | head -20
