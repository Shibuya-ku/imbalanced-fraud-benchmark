import sys
import unittest
from io import StringIO
from pathlib import Path
import numpy as np
from sklearn.metrics import average_precision_score

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from bootstrap_final import ranked_ap, read_exact_csv


class BootstrapTests(unittest.TestCase):
    def test_adjacent_floats_keep_distinct_threshold_and_score(self):
        score=0.001663141246806982
        threshold=np.nextafter(score,np.inf)
        read=read_exact_csv(StringIO(f'score,threshold\n{score},{threshold}\n'))
        self.assertEqual(read.score.iloc[0],score)
        self.assertEqual(read.threshold.iloc[0],threshold)
        self.assertLess(read.score.iloc[0],read.threshold.iloc[0])

    def test_tied_and_zero_weight_groups_match_resampled_rows(self):
        y=np.array([0,1,0,1,0,1])
        score=np.array([.9,.8,.8,.4,.1,.1])
        counts=np.array([[1,1,1,1,1,1],[0,2,2,0,1,1],[3,0,0,1,0,2]])
        got=ranked_ap(score,y,counts)
        for actual,weights in zip(got,counts):
            indices=np.repeat(np.arange(len(y)),weights)
            self.assertAlmostEqual(actual,average_precision_score(y[indices],score[indices]),places=12)


if __name__=='__main__':
    unittest.main()
