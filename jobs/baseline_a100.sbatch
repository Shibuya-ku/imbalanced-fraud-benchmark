#!/bin/bash
#SBATCH --job-name=fraud-baseline
#SBATCH --partition=a100x
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
#SBATCH --output=jobs/%x-%j.out
#SBATCH --error=jobs/%x-%j.err

set -eo pipefail
source /etc/profile
if [ -n "${FRAUD_ENV_MODULE:-}" ]; then
  module load "$FRAUD_ENV_MODULE"
fi
set -u
umask 077
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1

BASE="${FRAUD_PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the project root}}"
RESULTS_DIR="${FRAUD_RESULTS_DIR:-$BASE/results/runs}"
mkdir -p "$RESULTS_DIR"
cd "$BASE"
echo "Job: $SLURM_JOB_ID Host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

# Runs once the preceding audit terminates. No duplicate submission while pending.
AUDIT_OUT="${FRAUD_AUDIT_DIR:-$RESULTS_DIR/audit_325193}"
valid_audit() {
  python - "$1" "$BASE" <<'PY'
import hashlib, json, sys
from pathlib import Path
out, base = map(Path, sys.argv[1:])
m = json.loads((out/'manifest.json').read_text())
a = json.loads((out/'audit.json').read_text())
assert m['status'] == 'complete' and m['stage'] == 'audit' and not m['smoke']
assert a['raw_rows'] == 284807 and a['raw_class_counts']['1'] == 492
assert a['retained_rows'] == 283726 and a['class_counts']['1'] == 473
assert a['missing_values'] == 0
assert a['partitions'] == {'train': {'rows':181584,'positives':302},
 'threshold': {'rows':45396,'positives':76}, 'test': {'rows':56746,'positives':95}}
for rel, expected in m['artifacts'].items():
 assert hashlib.sha256((out/rel).read_bytes()).hexdigest() == expected
assert m['source_sha256'] == hashlib.sha256((base/'src/benchmark.py').read_bytes()).hexdigest()
assert m['config_sha256'] == hashlib.sha256((base/'configs/baseline.json').read_bytes()).hexdigest()
assert m['data']['sha256'] == hashlib.sha256((base/'data/creditcard.csv').read_bytes()).hexdigest()
print('Audit verified:', out)
PY
}

if ! valid_audit "$AUDIT_OUT"; then
  success=0
  for attempt in 1 2 3; do
    AUDIT_OUT="$RESULTS_DIR/audit_${SLURM_JOB_ID}_retry${attempt}"
    echo "Audit retry $attempt: $AUDIT_OUT"
    # The preceding audit script handles verified extraction and environment.
    # Reuse its code while giving this attempt an isolated output directory.
    if FRAUD_PROJECT_DIR="$BASE" FRAUD_RESULTS_DIR="$RESULTS_DIR" SLURM_JOB_ID="${SLURM_JOB_ID}_retry${attempt}" bash "$BASE/jobs/audit_a100.sbatch" && valid_audit "$AUDIT_OUT"; then
      success=1
      break
    fi
  done
  test "$success" -eq 1 || { echo 'Audit retries exhausted'; exit 1; }
fi

for attempt in 1 2 3; do
  OUT="$RESULTS_DIR/baseline_${SLURM_JOB_ID}_attempt${attempt}"
  echo "Baseline attempt $attempt: $OUT"
  if python -u "$BASE/src/benchmark.py" \
    --data "$BASE/data/creditcard.csv" \
    --config "$BASE/configs/baseline.json" \
    --output "$OUT" --stage baseline \
    --dataset-version "not_recorded_local_archive"; then
    python - "$OUT" "$AUDIT_OUT" <<'PY'
import json, sys
from pathlib import Path
import pandas as pd
out, audit = map(Path, sys.argv[1:])
m=json.loads((out/'manifest.json').read_text())
assert m['status']=='complete' and m['stage']=='baseline' and not m['smoke']
assert m['split_sha256']==json.loads((audit/'manifest.json').read_text())['split_sha256']
t=pd.read_csv(out/'metrics.csv')
assert len(t)==6 and t['model'].nunique()==6 and set(t['split'])=={'train_oof'}
assert (t[['tn','fp','fn','tp']].sum(axis=1)==181584).all()
assert len(pd.read_csv(out/'costs.csv'))==18
print(t.to_string(index=False))
print('Baseline verified:', out)
PY
    exit 0
  fi
  echo "Baseline attempt $attempt failed"
done
echo 'Baseline retries exhausted'
exit 1
