"""Do extra folds buy average precision? A paired comparison on fresh synthetic tasks."""

import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from experiment import ap, candidates, dataset, fit_predict, select

ROOT = Path(__file__).parent
FOLDS = (100, 101, 102, 103, 104)


def pick(rankings):
    names = tuple(rankings[0])
    means = {n: float(np.mean([r[n] for r in rankings])) for n in names}
    return max(means, key=means.get)


def compare(seed):
    # One generator call per task preserves the decision surface between halves.
    x, y = dataset(seed, 960)
    rng = np.random.default_rng(200000 + seed)
    train, test = np.split(rng.permutation(len(y)), 2)
    assert not np.intersect1d(train, test).size
    ranks = [select(x[train], y[train], s) for s in FOLDS]
    winners = [pick([row]) for row in ranks]
    repeated = pick(ranks)
    # All three decisions are fixed before evaluating any held-out row.
    test_ap = {
        name: float(ap(y[test], fit_predict(model, x, y, train, test)))
        for name, model in candidates().items()
    }
    return dict(
        seed=seed,
        first=winners[0],
        repeated=repeated,
        winners=winners,
        cv=ranks,
        held_out=test_ap,
        test_positives=int(y[test].sum()),
    )


def summarize(rows):
    def score(r, field):
        return r["held_out"][r[field] if field else "RBF SVM"]

    result = dict(
        tasks=len(rows),
        switches=sum(r["first"] != r["repeated"] for r in rows),
        unstable=sum(len(set(r["winners"])) > 1 for r in rows),
    )
    for field, label in [("first", "one"), ("repeated", "five"), (None, "svm")]:
        result[label] = float(np.mean([score(r, field) for r in rows]))
    for field, label in [("first", "vs_one"), (None, "vs_svm")]:
        d = np.array([score(r, "repeated") - score(r, field) for r in rows])
        result[label] = dict(
            mean=float(d.mean()),
            se=float(d.std(ddof=1) / np.sqrt(len(d))),
            wins=int((d > 0).sum()),
            ties=int((d == 0).sum()),
            losses=int((d < 0).sum()),
        )
    return result


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(compare, range(30001, 30033)))
    summary = summarize(records)
    (ROOT / "paired.json").write_text(
        json.dumps(dict(summary=summary, tasks=records), indent=2, allow_nan=False)
        + "\n"
    )
    print(summary)
