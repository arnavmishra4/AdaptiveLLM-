"""python -m router_train.train --labels data/labels.json"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

sys.path.insert(0, "router_app")
from classifier import build_text, embed  # noqa: E402


def fit(texts, labels, out):
    X = embed(texts)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(X, labels)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out)
    return X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--out", default="router_app/artifacts/router.joblib")
    a = ap.parse_args()
    for p in (a.labels, a.train):
        if not Path(p).exists():
            sys.exit(f"labels file not found: {p}" if p == a.labels else f"train file not found: {p}")
    labels = json.loads(Path(a.labels).read_text())
    rows = [r for r in map(json.loads, open(a.train)) if r["id"] in labels]
    texts, y = [build_text(r["messages"]) for r in rows], [labels[r["id"]] for r in rows]
    X = fit(texts, y, a.out)
    scores = cross_val_score(LogisticRegression(max_iter=2000), X, y, cv=5)
    res = {"cv_accuracy_mean": float(np.mean(scores)), "cv_accuracy_folds": scores.tolist(), "n": len(y)}
    Path("results").mkdir(exist_ok=True)
    Path("results/router_cv.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()
