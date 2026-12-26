"""Explore ranking variation and evaluate a nested selector on a simulated binary task."""

import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).parent


def dataset(seed=917, count=480):
    # Exactly one row per independent observation.
    x, y = make_classification(
        n_samples=count,
        n_features=12,
        n_informative=6,
        n_redundant=2,
        weights=[0.65, 0.35],
        class_sep=0.82,
        flip_y=0.09,
        random_state=seed,
    )
    x[np.random.default_rng(seed + 1).random(x.shape) < 0.08] = np.nan
    return x, y


def folds(y, count, seed):
    return StratifiedKFold(count, shuffle=True, random_state=seed).split(
        np.zeros(len(y)), y
    )


def candidates():
    return {
        "Logistic regression": LogisticRegression(max_iter=1000),
        "RBF SVM": SVC(C=2, probability=True, random_state=11),
        "Extra trees": ExtraTreesClassifier(
            n_estimators=60, min_samples_leaf=2, random_state=11
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=60, min_samples_leaf=2, random_state=11
        ),
    }


def fit_predict(model, x, y, train, test):
    pipe = make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), clone(model)
    )
    return pipe.fit(x[train], y[train]).predict_proba(x[test])[:, 1]


def select(x, y, seed):
    # Local indices keep the outer assessment rows inaccessible.
    splits = list(folds(y, 3, seed))
    means = {}
    for name, model in candidates().items():
        scores = [ap(y[b], fit_predict(model, x, y, a, b)) for a, b in splits]
        means[name] = float(np.mean(scores))
    return means


def nested(x, y, seed=42):
    oof = np.full(len(y), np.nan)
    choices = []
    for k, (train, test) in enumerate(folds(y, 5, seed)):
        if np.isfinite(oof[test]).any() or np.intersect1d(train, test).size:
            raise ValueError("Overlapping assessment rows")
        means = select(x[train], y[train], seed + k + 1)
        name = max(means, key=means.get)
        oof[test] = fit_predict(candidates()[name], x, y, train, test)
        choices.append(
            dict(
                fold=k + 1, model=name, size=len(test), ap=float(ap(y[test], oof[test]))
            )
        )
    if not np.isfinite(oof).all():
        raise ValueError("Missing outer predictions")
    return dict(
        n=len(y), prevalence=float(y.mean()), pooled_ap=float(ap(y, oof)), folds=choices
    )


def replay():
    x, y = dataset()
    table = {str(s): select(x, y, s) for s in range(100, 112)}
    return {"synthetic": table, "assessment": nested(x, y)}


if __name__ == "__main__":
    result = replay()
    (ROOT / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    report = result["assessment"]
    print("Synthetic pooled AP", round(report["pooled_ap"], 4))
    print(Counter(r["model"] for r in report["folds"]))
