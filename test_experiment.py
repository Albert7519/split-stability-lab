import json
import unittest
from unittest.mock import patch

import numpy as np
import experiment as e


class Protocol(unittest.TestCase):
    def test_dataset(self):
        x, y = e.dataset()
        self.assertEqual(x.shape, (480, 12))
        self.assertTrue(np.isnan(x).any())
        np.testing.assert_equal(e.dataset()[0], x)

    def test_folds(self):
        x, y = e.dataset()
        held = []
        for train, test in e.folds(y, 5, 42):
            held.extend(test)
            for a, b in e.folds(y[train], 3, 9):
                self.assertFalse(set(train[a]) & set(train[b]))
                self.assertFalse(set(test) & (set(train[a]) | set(train[b])))
        self.assertEqual(sorted(held), list(range(len(y))))

    def test_no_assessment_labels_in_selection(self):
        x, y = e.dataset(count=120)
        real = e.select
        seen = []

        def audit(x_fit, y_fit, seed):
            seen.append(len(y_fit))
            return real(x_fit, y_fit, seed)

        with patch.object(e, "select", audit):
            result = e.nested(x, y)
        self.assertEqual(seen, [96] * 5)
        self.assertEqual(sum(s["size"] for s in result["folds"]), 120)

    def test_saved_results(self):
        fresh = e.replay()
        old = json.loads((e.ROOT / "results.json").read_text())
        self.assertEqual(len(fresh["synthetic"]), 12)
        for key, row in fresh["synthetic"].items():
            for name, value in row.items():
                self.assertAlmostEqual(value, old["synthetic"][key][name], places=6)
        self.assertAlmostEqual(
            old["assessment"]["pooled_ap"], fresh["assessment"]["pooled_ap"], places=6
        )
