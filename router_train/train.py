"""python -m router_train.train --labels data/labels.json"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from collections import Counter

from sklearn.model_selection import StratifiedKFold, cross_val_score

sys.path.insert(0, "router_app")
from classifier import build_text, embed  # noqa: E402


def fit(texts, labels, out):
    X = embed(texts)
    clf = LogisticRegression(max_iter=2000, C=1.0).fit(X, labels)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, out)
    return X


def cv_baselines(sources, y, folds=5):
    """CV accuracy of two no-model baselines: the most common label, and the most common label per source."""
    maj = cat = 0
    for tr, te in StratifiedKFold(folds).split(sources, y):
        top = Counter(y[i] for i in tr).most_common(1)[0][0]
        by_src = {}
        for i in tr:
            by_src.setdefault(sources[i], Counter())[y[i]] += 1
        maj += sum(y[i] == top for i in te)
        cat += sum(y[i] == (by_src[sources[i]].most_common(1)[0][0] if sources[i] in by_src else top) for i in te)
    return {"majority": maj / len(y), "category_majority": cat / len(y)}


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
    res = {"cv_accuracy_mean": float(np.mean(scores)), "cv_accuracy_folds": scores.tolist(), "n": len(y),
           "baselines": cv_baselines([r["source"] for r in rows], y)}
    Path("results").mkdir(exist_ok=True)
    Path("results/router_cv.json").write_text(json.dumps(res, indent=1))
    print(res)


if __name__ == "__main__":
    main()
