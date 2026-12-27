import os
from pathlib import Path
from dotenv import load_dotenv
import mlflow

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
STATE = Path(os.getenv("HW_STATE", ROOT / "state")).resolve()
STATE.mkdir(parents=True, exist_ok=True)
NAME = "digits-parity"
SEED = 42
FEATURES = [f"x{i}" for i in range(64)]
LIMIT = float(os.getenv("PSI_THRESHOLD", "0.2"))
MIN_F1 = float(os.getenv("MIN_F1", "0.85"))
SHARE = int(os.getenv("B_PERCENT", "50"))
mlflow.set_tracking_uri(f"sqlite:///{STATE / 'tracking.db'}")


def experiment(name):
    client = mlflow.MlflowClient()
    if client.get_experiment_by_name(name) is None:
        client.create_experiment(name, artifact_location=(STATE / name).as_uri())
    mlflow.set_experiment(name)
