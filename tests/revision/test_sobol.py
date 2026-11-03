"""Sobol estimators against the Ishigami function's analytic indices (a = 7, b = 0.1)."""
import numpy as np
import pytest

from src.revision.sobol import analyze

S1_TRUE = (0.3139, 0.4424, 0.0)
ST_TRUE = (0.5576, 0.4424, 0.2437)


def ishigami(x):
    return (np.sin(x[:, 0]) + 7 * np.sin(x[:, 1]) ** 2 + 0.1 * x[:, 2] ** 4 * np.sin(x[:, 0]))[:, None]


def test_a_few_nonfinite_samples_are_dropped_not_propagated():
    def model(x):
        y = ishigami(x)
        y[x[:, 0] > 3.1] = np.nan  # rare invalid region
        return y
    r = analyze(model, lambda u: -np.pi + 2 * np.pi * u, 3, 2 ** 13, seed=20261102, n_boot=20)
    assert np.all(np.isfinite(r["ST"]))
    np.testing.assert_allclose(r["ST"][:, 0], ST_TRUE, atol=0.05)


def test_recovers_ishigami_indices():
    r = analyze(ishigami, lambda u: -np.pi + 2 * np.pi * u, 3, 2 ** 14, seed=20261102, n_boot=50)
    np.testing.assert_allclose(r["S1"][:, 0], S1_TRUE, atol=0.03)
    np.testing.assert_allclose(r["ST"][:, 0], ST_TRUE, atol=0.03)
    assert np.all(r["ST_ci"][0, :, 0] <= r["ST"][:, 0] + 1e-12)
