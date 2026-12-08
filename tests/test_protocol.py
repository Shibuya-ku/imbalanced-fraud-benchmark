"""Check the decision rule against exhaustive costs, including tied scores."""
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from benchmark import choose_threshold, metrics


class CostRuleTests(unittest.TestCase):
    def test_threshold_is_cost_minimum_with_ties(self):
        y = np.array([0, 1, 0, 1, 0, 1])
        score = np.array([0.9, 0.8, 0.8, 0.4, 0.1, 0.1])
        for ratio in [1, 5, 10]:
            cutoff = choose_threshold(y, score, 1, ratio)
            def cost(t):
                p = score >= t
                return int(np.sum(p & (y == 0)) + ratio * np.sum(~p & (y == 1)))
            self.assertEqual(cost(cutoff), min(cost(t) for t in [2, .9, .8, .4, .1]))

    def test_all_negative_predictions_have_zero_recall(self):
        result = metrics(np.array([0, 0, 1]), np.array([.1, .2, .3]), 1)
        self.assertEqual((result['fp'], result['fn'], result['recall']), (0, 1, 0))


if __name__ == '__main__':
    unittest.main()
