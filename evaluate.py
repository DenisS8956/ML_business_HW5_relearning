"""One fixed-horizon offline replay. Only this process sees the labels."""
import json
import sqlite3
import mlflow
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact
from sklearn import metrics
from app import create_app
from pipeline import read
from config import STATE, NAME, FEATURES, experiment


def summarize(group):
    y, p = group.target, group.prediction
    return dict(n=len(y), errors=int((y != p).sum()),
                accuracy=metrics.accuracy_score(y, p),
                precision=metrics.precision_score(y, p, zero_division=0),
                recall=metrics.recall_score(y, p, zero_division=0),
                f1=metrics.f1_score(y, p, zero_division=0),
                auc=metrics.roc_auc_score(y, group.score),
                matrix=metrics.confusion_matrix(y, p, labels=[0, 1]).tolist())


def decision(a, b):
    cells = [[g['errors'], g['n'] - g['errors']] for g in (a, b)]
    if not sum(row[0] for row in cells) or not sum(row[1] for row in cells):
        return "constant", 1.0, False
    result = chi2_contingency(cells, correction=False)
    method, p = "Pearson chi2", result.pvalue
    if result.expected_freq.min() < 5:
        method, p = "Fisher", fisher_exact(cells).pvalue
    passed = (min(a['n'], b['n']) >= 200 and p < .05
              and b['accuracy'] > a['accuracy'] and b['recall'] >= a['recall'])
    return method, float(p), bool(passed)


def replay():
    client = create_app().test_client()
    labels = {}
    for i, row in read("replay").iterrows():
        response = client.post("/predict", json={"user_id": i, "features": row[FEATURES].tolist()})
        if response.status_code != 200:
            raise RuntimeError(response.data)
        labels[response.json["request_id"]] = int(row.target)
    with sqlite3.connect(STATE / "traffic.db") as db:
        data = pd.read_sql("SELECT * FROM requests", db).set_index("id").loc[list(labels)]
    data["target"] = pd.Series(labels)
    if set(data.arm) != {"A", "B"} or data.b_percent.nunique() != 1:
        raise ValueError("Both arms and a fixed allocation are required")
    report = json.loads((STATE / "drift.json").read_text())
    for arm, group in data.groupby("arm"):
        if group.version.nunique() != 1 or group.target.nunique() != 2:
            raise ValueError("Need one version and both classes per arm")
        report[arm] = dict(version=group.version.iloc[0], **summarize(group))
    method, p, passed = decision(report["A"], report["B"])
    report.update(test=method, p=p, promote=passed, b_percent=int(data.b_percent.iloc[0]))
    registry = mlflow.MlflowClient()
    for arm, stage in [("A", "Production"), ("B", "Staging")]:
        version = registry.get_model_version(NAME, report[arm]["version"])
        if version.current_stage != stage:
            raise RuntimeError("Registry changed during replay")
    output = STATE / "results.json"
    output.write_text(json.dumps(report, indent=2))
    data.drop(columns="features").to_csv(STATE / "predictions.csv")
    experiment("ab")
    with mlflow.start_run():
        for arm in "AB":
            mlflow.log_param(arm, report[arm]["version"])
            mlflow.log_metrics({arm + "_" + k: v for k, v in report[arm].items()
                                if k not in ("matrix", "version")})
        mlflow.log_metric("p_value", p)
        mlflow.log_artifact(str(output))
        mlflow.log_artifact(str(STATE / "predictions.csv"))
    if passed:
        registry.transition_model_version_stage(
            NAME, report["B"]["version"], "Production", archive_existing_versions=True)
    print(report)


if __name__ == "__main__":
    replay()
