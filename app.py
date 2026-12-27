"""One local Flask worker. Restart after changing registry stages."""
import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
import pandas as pd
import mlflow
from flask import Flask, request, jsonify, abort
from config import STATE, NAME, FEATURES, SHARE


def load_pair():
    client = mlflow.MlflowClient()
    pair = {}
    for group, stage in [('A', 'Production'), ('B', 'Staging')]:
        versions = client.get_latest_versions(NAME, stages=[stage])
        if versions:
            version = str(versions[0].version)
            pair[group] = (version, mlflow.sklearn.load_model(f"models:/{NAME}/{version}"))
    if "A" not in pair:
        raise RuntimeError("Production is empty")
    return pair


def create_app():
    app = Flask(__name__)
    pair = load_pair()
    if not 0 <= SHARE <= 100:
        raise ValueError("Invalid B_PERCENT")
    app.config["B_PERCENT"] = SHARE if "B" in pair else 0
    db = STATE / "traffic.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS requests
            (id INTEGER PRIMARY KEY, created TEXT, user_id TEXT, arm TEXT,
             version TEXT, features TEXT, prediction INTEGER, score REAL, b_percent INTEGER)""")

    @app.post("/traffic")
    def traffic():
        pct = request.get_json().get("b_percent") if isinstance(request.json, dict) else None
        if type(pct) is not int or not 0 <= pct <= 100 or (pct and "B" not in pair):
            abort(400)
        app.config["B_PERCENT"] = pct
        return jsonify(b_percent=pct)

    @app.post("/predict")
    def predict():
        body = request.get_json()
        if not isinstance(body, dict):
            abort(400)
        uid, x = body.get("user_id"), body.get("features")
        if type(uid) not in (int, str) or not str(uid) or not isinstance(x, list) or len(x) != 64:
            abort(400)
        if any(type(v) not in (float, int) or not 0 <= v <= 16 for v in x):
            abort(400)
        pct = app.config["B_PERCENT"]
        bucket = int(hashlib.sha256(str(uid).encode()).hexdigest(), 16) % 100
        arm = "B" if bucket < pct else "A"
        version, model = pair[arm]
        score = float(model.predict_proba(pd.DataFrame([x], columns=FEATURES))[0, 1])
        pred = int(score > 0.5)
        with closing(sqlite3.connect(db)) as conn, conn:
            row = conn.execute("INSERT INTO requests VALUES(NULL,?,?,?,?,?,?,?,?)",
                               (datetime.now(timezone.utc).isoformat(), str(uid), arm,
                                version, json.dumps(x), pred, score, pct))
            return jsonify(request_id=row.lastrowid, arm=arm, version=version,
                           prediction=pred, score=score)
    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5050)
