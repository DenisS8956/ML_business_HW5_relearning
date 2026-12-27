import os
from pathlib import Path
import pendulum
from airflow import DAG
from airflow.operators.bash import BashOperator

root = Path(__file__).resolve().parents[1]
with DAG("digits_retraining", start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
         schedule="@daily", catchup=False, max_active_runs=1) as dag:
    def step(action):
        return BashOperator(
            task_id=action, cwd=str(root),
            env={"ML_PYTHON": os.getenv("ML_PYTHON", str(root / ".venv/bin/python"))},
            append_env=True, skip_on_exit_code=99,
            bash_command=f'"$ML_PYTHON" pipeline.py {action}')
    step("monitor") >> step("train") >> step("stage")

if __name__ == "__main__":
    dag.test()
