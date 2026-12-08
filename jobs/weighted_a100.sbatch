#!/bin/bash
#SBATCH --job-name=fraud-weights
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
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export PYTHONDONTWRITEBYTECODE=1
BASE="${FRAUD_PROJECT_DIR:-${SLURM_SUBMIT_DIR:?Submit from the project root}}"
RESULTS_DIR="${FRAUD_RESULTS_DIR:-$BASE/results/runs}"
mkdir -p "$RESULTS_DIR"
cd "$BASE"
export FRAUD_BASELINE_DIR="${FRAUD_BASELINE_DIR:-$RESULTS_DIR/baseline_325230_attempt1}"
echo "Job: $SLURM_JOB_ID Host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

python - "$BASE" <<'PY'
import hashlib, json, os, sys
from pathlib import Path
base=Path(sys.argv[1])
prior=Path(os.environ['FRAUD_BASELINE_DIR'])
m=json.loads((prior/'manifest.json').read_text())
assert m['status']=='complete' and m['stage']=='baseline' and not m['smoke']
for rel, expected in m['artifacts'].items():
    assert hashlib.sha256((prior/rel).read_bytes()).hexdigest()==expected, rel
assert hashlib.sha256((base/'data/creditcard.csv').read_bytes()).hexdigest()==m['data']['sha256']
print('Previous baseline and input verified')
PY

for attempt in 1 2 3; do
  OUT="$RESULTS_DIR/weighted_${SLURM_JOB_ID}_attempt${attempt}"
  if python -u src/weighted_oof.py --data data/creditcard.csv \
    --config configs/weighted_oof.json --output "$OUT"; then
    python - "$OUT" "$BASE" <<'PY'
import json, os, sys
from pathlib import Path
import pandas as pd
out, base=map(Path,sys.argv[1:])
m=json.loads((out/'manifest.json').read_text())
cfg=json.loads((out/'config.json').read_text())
prior=json.loads((Path(os.environ['FRAUD_BASELINE_DIR'])/'manifest.json').read_text())
assert m['status']=='complete' and m['split_sha256']==prior['split_sha256']
t=pd.read_csv(out/'metrics.csv')
assert len(t)==36 and set(t['split'])=={'train_oof'}
assert not t.duplicated(['model','seed']).any()
assert set(t.model)==set(cfg['models']) and set(t.seed)==set(cfg['model_seeds'])
assert (t[['tn','fp','fn','tp']].sum(axis=1)==181584).all()
assert t[['ap','roc_auc','precision','recall','f1']].notna().all().all()
print(t.groupby('model')[['ap','recall','precision','f1']].agg(['mean','std']).to_string())
print('Weighted OOF verified:', out)
PY
    exit 0
  fi
  echo "Weighted OOF attempt $attempt failed"
done
exit 1
