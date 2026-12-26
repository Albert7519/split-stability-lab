import unittest, json
from unittest.mock import patch
import numpy as np
import paired as p


class Paired(unittest.TestCase):
    def test_mean_is_not_vote(self):
        rows = [dict(a=0.50, b=0.49), dict(a=0.52, b=0.51), dict(a=0.10, b=0.70)]
        self.assertEqual(p.pick(rows), "b")

    def test_selection_only_saw_training(self):
        touched = []
        x = np.arange(960).reshape(-1, 1)
        y = np.arange(960) % 2

        def ranking(x, y, seed):
            touched.append(set(x[:, 0]))
            return {"RBF SVM": 1}

        def predict(model, x, y, train, test):
            self.assertEqual(len(touched), 5)
            for subset in touched:
                self.assertEqual(subset, set(train))
                self.assertFalse(subset.intersection(set(test)))
            return np.ones(len(test))

        with (
            patch.object(p, "select", ranking),
            patch.object(p, "dataset", return_value=(x, y)),
            patch.object(p, "fit_predict", predict),
        ):
            p.compare(0)

    def test_recount(self):
        doc = json.loads((p.ROOT / "paired.json").read_text())
        self.assertEqual(len(set(row["seed"] for row in doc["tasks"])), 32)
        for r in doc["tasks"]:
            self.assertEqual(p.pick(r["cv"]), r["repeated"])
            self.assertEqual(p.pick([r["cv"][0]]), r["first"])
        self.assertAlmostEqual(
            p.summarize(doc["tasks"])["vs_one"]["mean"],
            doc["summary"]["vs_one"]["mean"],
        )
