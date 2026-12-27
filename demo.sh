#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export ML_PYTHON="${ML_PYTHON:-$PWD/.venv/bin/python}"
export AIRFLOW_HOME="${AIRFLOW_HOME:-$PWD/state/airflow}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
AF="${AF_ENV:-$PWD/.venv-af}/bin"
"$AF/airflow" db migrate
"$ML_PYTHON" pipeline.py prepare
"$AF/python" dags/retrain.py
"$ML_PYTHON" check.py before
"$ML_PYTHON" evaluate.py
"$ML_PYTHON" check.py after
