#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export ML_PYTHON="${ML_PYTHON:-$PWD/.venv/bin/python}"
export AIRFLOW_HOME="${AIRFLOW_HOME:-$PWD/state/airflow}"
AF="${AF_ENV:-$PWD/.venv-af}/bin"
export HW_STATE="$(mktemp -d)"
cp state/reference.csv "$HW_STATE/reference.csv"
cp state/reference.csv "$HW_STATE/current.csv"
"$AF/python" dags/retrain.py
test ! -f "$HW_STATE/candidate.json"
grep '"psi": 0.0' "$HW_STATE/drift.json"
