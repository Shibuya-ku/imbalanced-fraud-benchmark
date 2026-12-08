#!/bin/bash
#SBATCH --job-name=fraud-final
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
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
BASE="${FRAUD_PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the project root}}"
RESULTS_DIR="${FRAUD_RESULTS_DIR:-$BASE/results/runs}"
mkdir -p "$RESULTS_DIR"
cd "$BASE"
echo "Job: $SLURM_JOB_ID Host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
OUT="$RESULTS_DIR/final_${SLURM_JOB_ID}"
for attempt in 1 2 3; do
  echo "Final attempt $attempt"
  if python -u src/final_evaluation.py --data data/creditcard.csv --audit "${FRAUD_AUDIT_DIR:-$RESULTS_DIR/audit_325193}" \
      --config configs/final_frozen.json --output "$OUT" --confirm-frozen && \
      python -u src/bootstrap_final.py --run "$OUT" --output "${OUT}_statistics"; then
    python - "$OUT" <<'PY'
import hashlib,json,sys
from pathlib import Path
import pandas as pd
out=Path(sys.argv[1])
m=json.loads((out/'manifest.json').read_text())
assert m['status']=='complete' and not m['identity']['smoke']
t=pd.read_csv(out/'metrics.csv')
assert len(t)==264 and t.case.nunique()==22
assert set(t.seed)=={42,2026,2027} and set(t['split'])=={'test'}
assert not t.duplicated(['case','seed','threshold_policy']).any()
assert (t[['tn','fp','fn','tp']].sum(axis=1)==56746).all()
for rel,digest in m['artifacts'].items():
 assert hashlib.sha256((out/rel).read_bytes()).hexdigest()==digest,rel
stats=Path(str(out)+'_statistics')
s=json.loads((stats/'manifest.json').read_text())
assert s['status']=='complete' and s['resamples']==2000
for rel,digest in s['artifacts'].items():
 assert hashlib.sha256((stats/rel).read_bytes()).hexdigest()==digest,rel
assert len(pd.read_csv(stats/'confidence_intervals.csv'))==44
assert len(pd.read_csv(stats/'paired_differences.csv'))==24
print('Final evaluation and statistics verified:',out)
PY
    exit 0
  fi
done
exit 1
