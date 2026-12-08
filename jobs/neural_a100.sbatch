#!/bin/bash
#SBATCH --job-name=fraud-neural
#SBATCH --partition=a100x
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=jobs/%x-%j.out
#SBATCH --error=jobs/%x-%j.err

set -eo pipefail
source /etc/profile
if [ -n "${FRAUD_ENV_MODULE:-}" ]; then
  module load "$FRAUD_ENV_MODULE"
fi
set -u
umask 077
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
BASE="${FRAUD_PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the project root}}"
RESULTS_DIR="${FRAUD_RESULTS_DIR:-$BASE/results/runs}"
mkdir -p "$RESULTS_DIR"
cd "$BASE"
echo "Job: $SLURM_JOB_ID Host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
OUT="$RESULTS_DIR/neural_${SLURM_JOB_ID}"
SMOKE="$RESULTS_DIR/neural_smoke_${SLURM_JOB_ID}"
for attempt in 1 2 3; do
  echo "Neural attempt $attempt"
  if python -u src/neural_oof.py --smoke --data data/creditcard.csv \
      --audit "${FRAUD_AUDIT_DIR:-$RESULTS_DIR/audit_325193}" --config configs/neural_smoke.json --output "$SMOKE" && \
      python scripts/check_experiment.py "$SMOKE" && \
      python -u src/neural_oof.py --data data/creditcard.csv --audit "${FRAUD_AUDIT_DIR:-$RESULTS_DIR/audit_325193}" \
      --config configs/neural.json --output "$OUT" && \
      python scripts/check_experiment.py "$OUT"; then
    exit 0
  fi
done
exit 1
