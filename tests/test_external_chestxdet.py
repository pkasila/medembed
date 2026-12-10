"""Contracts that prevent the two errors found in the external evaluation."""
import unittest

import numpy as np

from medembed.experiments.external_chestxdet import replay_lp_head, simultaneous_intervals, verify_replay


class ExternalReplayTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(348)
        x = rng.normal(size=(100, 6))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        self.x = np.column_stack((x, np.ones(100)))
        self.y = rng.integers(0, 2, (100, 2))
        self.text = rng.normal(size=(2, 2, 6))

    def fit(self, x=None, y=None, seeds=(17, 29), regime="total_budget"):
        return replay_lp_head(self.x if x is None else x, self.y if y is None else y,
                              self.text, seeds, regime, 2)

    def test_strict_head_cannot_use_tuning_features_or_labels(self):
        original = self.fit()
        changed_x, changed_y = self.x.copy(), self.y.copy()
        changed_x[80:, :-1] *= -1
        changed_y[80:] = 1 - changed_y[80:]
        np.testing.assert_array_equal(original, self.fit(changed_x, changed_y))
        # The same observations are training data in the other regime.
        self.assertGreater(np.max(np.abs(self.fit(regime="shared_validation") -
            self.fit(changed_x, changed_y, regime="shared_validation"))), 1e-8)

    def test_lp_uses_initialization_seed_and_not_sgd_order_seed(self):
        original = self.fit()
        np.testing.assert_array_equal(original, self.fit(seeds=(18, 29)))
        self.assertGreater(np.max(np.abs(original-self.fit(seeds=(17, 30)))), 1e-8)

    def test_replay_rejects_a_different_classifier(self):
        head = self.fit()
        expected = (self.x @ head)[None]
        self.assertEqual(verify_replay(self.x, [head], expected), 0)
        changed = head.copy(); changed[0, 0] += .01
        with self.assertRaises(AssertionError):
            verify_replay(self.x, [changed], expected)

    def test_joint_band_uses_all_three_paired_contrasts(self):
        rng = np.random.default_rng(15)
        a, b = rng.normal(size=(2, 2000))
        points = np.array([.05, .02, .03])
        draws = points[:, None]+np.array([a, b, a-b])*.01
        intervals, critical = simultaneous_intervals(points, draws)
        np.testing.assert_allclose(draws[2], draws[0]-draws[1], atol=1e-16, rtol=0)
        self.assertEqual(intervals.shape, (3, 2))
        self.assertGreater(critical, 1.96)
        np.testing.assert_allclose(intervals.mean(axis=1), points, atol=1e-16)


if __name__ == "__main__":
    unittest.main()
