import numpy as np
import pytest

from src.revision.constants import FS_HZ
from src.revision.drive import (DEMAND_LIMITS, band_log_ratios, demand, drives,
                                sample_mapping)

SEED = 20261102


def oscillation(freq_hz, amp, n_samples, rng, n_recalls=40, n_channels=2):
    t_s = np.arange(n_samples) / FS_HZ
    phase = rng.uniform(0, 2 * np.pi, (n_recalls, 1, n_channels))
    noise = rng.standard_normal((n_recalls, n_samples, n_channels))
    return amp * np.sin(2 * np.pi * freq_hz * t_s[None, :, None] + phase) + noise


def test_alpha_desynchronization_gives_positive_drive_of_expected_size():
    rng = np.random.default_rng(SEED)
    baseline = oscillation(10.0, 4.0, 250, rng)
    imagery = oscillation(10.0, 4.0 * np.sqrt(0.6), 500, rng)  # alpha power down 40%
    r = band_log_ratios(imagery, baseline)
    assert np.median(r["alpha"]) == pytest.approx(np.log(0.6), abs=0.15)
    assert np.median(drives(r)["alpha_beta"]) > 0.1


def test_no_change_gives_zero_drive_on_average():
    rng = np.random.default_rng(SEED)
    r = band_log_ratios(oscillation(10.0, 2.0, 500, rng), oscillation(10.0, 2.0, 250, rng))
    for name, d in drives(r).items():
        assert abs(np.median(d)) < 0.1, name


def test_gamma_increase_moves_gamma_drive_and_spectral_shift():
    rng = np.random.default_rng(SEED)
    base = oscillation(40.0, 0.5, 250, rng)
    img = oscillation(40.0, 3.0, 500, rng)
    d = drives(band_log_ratios(img, base))
    assert np.median(d["gamma"]) > 0.5 and np.median(d["spectral_shift"]) > 0


def test_rare_transient_in_long_window_does_not_fake_an_effect():
    """Same signal in both windows plus an occasional spike: drive must stay ~0 (equal-length chunks)."""
    rng = np.random.default_rng(SEED)
    base = oscillation(10.0, 2.0, 250, rng, n_recalls=200)
    img = oscillation(10.0, 2.0, 500, rng, n_recalls=200)
    spiky = rng.random(200) < 0.3
    img[spiky, 300, :] += 200.0  # one large sample in the second second of 30% of recalls
    base[rng.random(200) < 0.15, 100, :] += 200.0
    r = band_log_ratios(img, base)
    assert abs(np.median(r["alpha"])) < 0.15


def test_demand_follows_hyder_split_and_is_clipped():
    assert demand(0.25, gain=0.5, f_sig=0.8) == pytest.approx(0.1)
    assert demand(10.0, gain=1.0) == DEMAND_LIMITS[1]
    assert demand(-10.0, gain=1.0) == DEMAND_LIMITS[0]


def test_mapping_draws_are_seeded_and_in_range():
    g1, f1 = sample_mapping(500, SEED)
    g2, _ = sample_mapping(500, SEED)
    np.testing.assert_array_equal(g1, g2)
    assert g1.min() >= 0.2 and g1.max() <= 0.85 and f1.min() >= 0.7 and f1.max() <= 0.9
