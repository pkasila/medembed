"""Numerical and protocol contracts; run with python -m unittest -v."""
import json
import unittest
from pathlib import Path
import numpy as np
from scipy.optimize import check_grad
from sklearn.metrics import average_precision_score
from medembed.core import objective, initialization, fit_steps, patients, sample_patients
from medembed.experiments.followup import resampled_ap
from medembed.experiments.hypotheses import bootstrap_summary


class NumericalContracts(unittest.TestCase):
    def test_gradient_and_mask(self):
        rng = np.random.default_rng(81)
        x = rng.normal(size=(19, 7)); y = rng.choice([-1, 0, 1], size=(19, 3))
        w = rng.normal(size=(7, 3))
        error = check_grad(lambda f: objective(f.reshape(w.shape), x, y, .001)[0],
                           lambda f: objective(f.reshape(w.shape), x, y, .001)[1].ravel(), w.ravel())
        self.assertLess(error, 1e-6)
        loss, grad = objective(w, x, np.full_like(y, -1), .001)
        np.testing.assert_allclose(loss, .0005 * np.square(w).sum())
        np.testing.assert_allclose(grad, .001 * w)

    def test_weighted_ap_with_ties_and_masks(self):
        rng = np.random.default_rng(84)
        y = rng.choice([-1, 0, 1], size=(50, 5))
        logits = rng.integers(-2, 3, size=y.shape)
        weights = rng.integers(0, 4, size=(20, 50))
        weights = weights[((weights @ (y == 1) > 0) & (weights @ (y == 0) > 0)).all(axis=1)]
        actual = resampled_ap(y, logits, weights)
        expected = [[average_precision_score(y[y[:, j] >= 0, j], logits[y[:, j] >= 0, j],
                     sample_weight=w[y[:, j] >= 0]) for j in range(5)] for w in weights]
        np.testing.assert_allclose(actual, expected, atol=1e-12)

    def test_cached_sensitivity_reproduces_original_grid(self):
        revised = Path('runs/strengthened/explicit_only-50.npz')
        original = Path('runs/zero-grid/predictions.npz')
        if not revised.exists() or not original.exists():
            self.skipTest('Experiment artifacts unavailable')
        with np.load(revised) as a, np.load(original) as b:
            np.testing.assert_allclose(a['logits'], b['logits'][0], atol=1e-12, rtol=0)

    def test_patient_clusters_stay_together(self):
        from medembed.experiments.followup import weights_by_patient
        y = np.array([[0], [1], [1]])
        weights = weights_by_patient(np.array([1, 1, 2]), y)
        np.testing.assert_array_equal(weights[:, 0], weights[:, 1])
        self.assertTrue(((weights @ (y == 0) > 0) & (weights @ (y == 1) > 0)).all())

    def test_label_policy_preserves_uncertainty(self):
        from medembed.experiments.strengthen import targets
        rows = [{"image": "example"}]
        raw = {"example": ["", "-1.0", "0.0", "1.0"]}
        np.testing.assert_array_equal(targets(rows, raw, False), [[-1, -1, 0, 1]])
        np.testing.assert_array_equal(targets(rows, raw, True), [[0, -1, 0, 1]])

    def test_invalid_ap_resample(self):
        y = np.array([[0], [1]])
        with self.assertRaisesRegex(ValueError, "both observed outcomes"):
            resampled_ap(y, np.zeros_like(y), np.array([[1, 0]]))

    def test_initial_norms_and_batch_replay(self):
        rng = np.random.default_rng(17); short = rng.normal(size=(5, 8))
        heads = initialization(short, 29)
        np.testing.assert_allclose(np.linalg.norm(heads['random'][:-1], axis=0),
                                   np.linalg.norm(heads['text'][:-1], axis=0))
        x = rng.normal(size=(79, 9)); y = rng.integers(0, 2, size=(79, 5))
        first = fit_steps(heads['text'], x, y, .5, .001, 64, [1, 5], 43)
        second = fit_steps(heads['text'], x, y, .5, .001, 64, [1, 5], 43)
        np.testing.assert_array_equal(first[5], second[5])

    def test_six_contrast_family(self):
        values = np.arange(10001, dtype=float)
        result = bootstrap_summary(values)
        np.testing.assert_allclose(result['interval_bonferroni_99_1667'],
                                  np.quantile(values[1:], [.05 / 12, 1 - .05 / 12]))

    def test_real_patient_splits_and_nested_budgets(self):
        path = Path('runs/full/manifest.json')
        if not path.exists(): self.skipTest('Real-data artifacts unavailable')
        manifest = json.loads(path.read_text())
        splits = [set(patients(rows)) for rows in manifest['splits'].values()]
        self.assertEqual(sum(map(len, splits)), len(set.union(*splits)))
        pool = patients(manifest['splits']['train'])
        np.testing.assert_array_equal(sample_patients(pool, 17, 50), sample_patients(pool, 17, 500)[:50])


if __name__ == '__main__': unittest.main()
