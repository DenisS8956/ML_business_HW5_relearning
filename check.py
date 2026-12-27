"""Integration checks before and after the replay."""
import json
import sys
import mlflow
from config import STATE, NAME
from app import create_app
from pipeline import psi
from evaluate import decision

client = mlflow.MlflowClient()
after = sys.argv[1] == "after"
stages = {str(v.version): v.current_stage for v in client.search_model_versions(f"name='{NAME}'")}
print(stages)
assert stages == ({"1": "Archived", "2": "Production"} if after else
                  {"1": "Production", "2": "Staging"})
runs = client.search_runs([client.get_experiment_by_name("automl").experiment_id])
models = {r.info.run_name: dict(params=r.data.params, metrics=r.data.metrics)
          for r in runs if "F1" in r.data.metrics}
assert len(models) == 5 and all(m["params"] for m in models.values()), list(models)
(STATE / "experiments.json").write_text(json.dumps(models, indent=2))
assert psi([1, 2, 3], [1, 2, 3]) == 0
a = dict(n=300, errors=30, accuracy=.9, recall=.9)
assert not decision(a, a)[2]
assert not decision(a, dict(n=300, errors=1, accuracy=.997, recall=.8))[2]
api = create_app().test_client()
sample = dict(user_id="probe", features=[0] * 64)
assert api.post("/predict", json={}).status_code == 400
assert api.post("/traffic", json={"b_percent": 101}).status_code == 400
if after:
    assert api.post("/traffic", json={"b_percent": 50}).status_code == 400
    assert api.post("/predict", json=sample).json["version"] == "2"
else:
    for pct in [0, 100, 30, 50]:
        assert api.post("/traffic", json={"b_percent": pct}).status_code == 200
        arms = [api.post("/predict", json=sample).json["arm"] for _ in range(2)]
        assert arms[0] == arms[1]
        if pct in (0, 100):
            assert arms[0] == ("B" if pct else "A")
print("Checks passed")
