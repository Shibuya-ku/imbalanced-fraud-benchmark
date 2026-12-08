#!/bin/bash
#SBATCH --job-name=fraud-audit
#SBATCH --partition=a100x
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:20:00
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
DATA_DIR="$BASE/data"
OUT="$RESULTS_DIR/audit_${SLURM_JOB_ID}"
mkdir -p "$DATA_DIR"
test ! -e "$OUT"

echo "Job: $SLURM_JOB_ID Host: $(hostname)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo 'd9ade8e5a6c7b39cf3afef2de0fc10ecf9337c2cebdc6cc59a54b1d9dce007cc  '"$DATA_DIR/creditcard.csv.zip" | sha256sum -c -

python --version
python - "$DATA_DIR/creditcard.csv.zip" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile

archive = Path(sys.argv[1])
target = archive.parent / 'creditcard.csv'
if not target.exists():
    with ZipFile(archive) as zf:
        members = zf.namelist()
        if members != ['creditcard.csv']:
            raise RuntimeError(f'unexpected archive members: {members}')
        zf.extract('creditcard.csv', archive.parent)
print(f'extracted: {target} ({target.stat().st_size} bytes)')
PY
python - <<'PY'
import importlib.metadata
print({p: importlib.metadata.version(p) for p in
       ['numpy', 'pandas', 'scikit-learn', 'matplotlib']})
PY

python "$BASE/src/benchmark.py" \
  --data "$DATA_DIR/creditcard.csv" \
  --config "$BASE/configs/baseline.json" \
  --output "$OUT" \
  --stage audit \
  --dataset-version "not_recorded_local_archive"

cat "$OUT/audit.json"
cat "$OUT/manifest.json"
