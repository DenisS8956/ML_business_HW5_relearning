import json
import sys
import hashlib
import numpy as np
import pandas as pd
import mlflow
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from config import STATE, NAME, FEATURES, SEED, LIMIT, MIN_F1, experiment


def read(name):
    return pd.read_csv(STATE / f"{name}.csv")


def prepare():
    if (STATE / "reference.csv").exists():
        raise RuntimeError("Use a fresh HW_STATE for another demonstration")
    x, y = load_digits(return_X_y=True)
    data = pd.DataFrame(x, columns=FEATURES)
    data["target"] = y % 2
    # Reserve the replay before simulating a change of input distribution.
    pool, replay = train_test_split(data, test_size=600, random_state=SEED)
    ranked = pool.loc[pool[FEATURES].mean(axis=1).sort_values().index]
    ref = ranked.iloc[:300]
    for key, frame in [('reference', ref), ('current', ranked.iloc[300:]), ('replay', replay)]:
        frame.to_csv(STATE / f"{key}.csv", index=False)
    experiment("baseline")
    with mlflow.start_run() as run:
        model = LogisticRegression(max_iter=2000, random_state=SEED)
        model.fit(ref[FEATURES], ref.target)
        mlflow.log_params(model.get_params())
        mlflow.sklearn.log_model(model, "model")
        register(run.info.run_id, "Production")


def psi(ref, cur):
    edges = np.unique(np.quantile(ref, np.arange(1, 10) / 10))
    def proportions(values):
        counts = np.histogram(values, [-np.inf, *edges, np.inf])[0] + 0.5
        return counts / counts.sum()
    a, b = proportions(ref), proportions(cur)
    return float(((b - a) * np.log(b / a)).sum())


def drift():
    means = [read(k)[FEATURES].mean(axis=1) for k in ("reference", "current")]
    score = psi(*means)
    batch = hashlib.sha256((STATE / "current.csv").read_bytes()).hexdigest()
    marker = STATE / "processed"
    seen = marker.exists() and marker.read_text() == batch
    result = dict(psi=score, threshold=LIMIT, batch=batch, retrain=score > LIMIT and not seen)
    (STATE / "drift.json").write_text(json.dumps(result))
    print(result)
    return result["retrain"]


def register(run_id, stage):
    version = mlflow.register_model(f"runs:/{run_id}/model", NAME)
    mlflow.MlflowClient().transition_model_version_stage(
        NAME, version.version, stage, archive_existing_versions=True)
    print(stage, version.version)


def train():
    from pycaret.classification import ClassificationExperiment
    batch = hashlib.sha256((STATE / "current.csv").read_bytes()).hexdigest()
    check = json.loads((STATE / "drift.json").read_text())
    if not check["retrain"] or batch != check["batch"]:
        raise RuntimeError("Run monitoring on the current batch first")
    data = read("current")
    train_set, validation = train_test_split(
        data, test_size=0.2, stratify=data.target, random_state=SEED)
    experiment("automl")
    ex = ClassificationExperiment()
    ex.setup(data=train_set, test_data=validation, target="target", session_id=SEED,
             fold=5, n_jobs=1, html=False, verbose=False, log_experiment=True,
             experiment_name="automl", log_plots=False)
    best = ex.compare_models(include=["lr", "rf", "et", "knn", "dt"],
                             sort="F1", errors="raise", verbose=False)
    table = ex.pull()
    table.to_csv(STATE / "leaderboard.csv")
    pipeline, _ = ex.save_model(best, str(STATE / "best_model"), verbose=False)
    pred = pipeline.predict(validation[FEATURES])
    metrics = {m.__name__: m(validation.target, pred)
               for m in (accuracy_score, recall_score, f1_score)}
    print(table, metrics)
    with mlflow.start_run(run_name="candidate", nested=True) as run:
        mlflow.log_params(best.get_params())
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(STATE / "leaderboard.csv"))
        mlflow.sklearn.log_model(pipeline, "model")

        mlflow.set_tag("batch", batch)
        (STATE / "candidate.json").write_text(json.dumps(dict(
            run=run.info.run_id, batch=batch, **metrics)))


def stage():
    info = json.loads((STATE / "candidate.json").read_text())
    if info["f1_score"] < MIN_F1:
        print("Rejected by validation", info)
    else:
        register(info["run"], "Staging")
    (STATE / "processed").write_text(info["batch"])


if __name__ == "__main__":
    action = sys.argv[1]
    if action == "monitor":
        sys.exit(0 if drift() else 99)
    {"prepare": prepare, "train": train, "stage": stage}[action]()
