import numpy as np
import pytest
from scipy.signal import welch

from src.revision.constants import FS_HZ
from src.revision.preprocess import (clean, comb_harmonics_hz, estimate_comb_fundamental_hz,
                                     highpass, remove_narrowband)

SEED = 20261102
DURATION_S = 20.0
COMB_HZ = 9.78


def synthetic(seed=SEED, comb_hz=COMB_HZ, n_channels=4):
    """Pink-ish broadband noise + comb harmonics + 60 Hz + DC offset."""
    rng = np.random.default_rng(seed)
    t_s = np.arange(int(DURATION_S * FS_HZ)) / FS_HZ
    white = rng.standard_normal((len(t_s), n_channels))
    broadband = np.cumsum(white, axis=0) * 0.02 + white  # 1/f-like low end plus white floor
    comb = sum(np.sin(2 * np.pi * h * t_s)[:, None] * 3.0 for h in comb_harmonics_hz(comb_hz))
    mains = 4.0 * np.sin(2 * np.pi * 60.0 * t_s)[:, None]
    return broadband + comb + mains + 1e6, broadband


def band_power(x, lo_hz, hi_hz, mask_hz=()):
    f, p = welch(x, fs=FS_HZ, nperseg=1024, axis=0)
    keep = (f >= lo_hz) & (f < hi_hz)
    for m in mask_hz:
        keep &= np.abs(f - m) > 0.6
    return p[keep].sum()


def test_estimate_recovers_comb_fundamental():
    x, _ = synthetic()
    est = estimate_comb_fundamental_hz([highpass(x)])
    assert abs(est - COMB_HZ) < 0.01


def test_clean_removes_comb_and_mains_from_gamma():
    x, _ = synthetic()
    y = clean(x, comb_fundamental_hz=COMB_HZ)
    lines = list(comb_harmonics_hz(COMB_HZ)) + [60.0]
    on_line = lambda z: sum(band_power(z, f - 0.3, f + 0.3) for f in lines if 30 <= f <= 100)
    assert on_line(y) < 0.05 * on_line(highpass(x))


def test_clean_preserves_broadband_gamma_away_from_lines():
    x, broadband = synthetic()
    y = clean(x, comb_fundamental_hz=COMB_HZ)
    lines = list(comb_harmonics_hz(COMB_HZ)) + [60.0]
    ratio = band_power(y, 30, 100, lines) / band_power(highpass(broadband), 30, 100, lines)
    assert 0.9 < ratio < 1.1


def with_glitches(x, period_samples=25.6, width=3, amp=2e3, seed=SEED):
    """Add a WiFi-style glitch train: `width` samples every `period_samples`, all channels."""
    rng = np.random.default_rng(seed)
    y = x.copy()
    starts = np.round(np.arange(5, len(x) - width, period_samples)).astype(int)
    for s in starts:
        y[s:s + width] += amp * rng.uniform(0.5, 1.5) * rng.choice([-1, 1])
    return y, starts


def test_glitches_are_detected_and_interpolated_away():
    from src.revision.preprocess import interpolate_glitches
    _, broadband = synthetic()
    dirty, starts = with_glitches(broadband)
    y, mask = interpolate_glitches(dirty)
    assert all(mask[s] for s in starts)
    assert mask.mean() < 0.25
    hp = lambda z: band_power(highpass(z), 30, 100)
    assert hp(y) == pytest.approx(hp(broadband), rel=0.25)  # glitch power gone, gamma kept
    assert hp(dirty) > 5 * hp(broadband)


def test_clean_signal_has_almost_no_false_glitches():
    from src.revision.preprocess import glitch_mask
    _, broadband = synthetic()
    assert glitch_mask(broadband).mean() < 0.01


def test_notches_are_zero_phase():
    t_s = np.arange(int(DURATION_S * FS_HZ)) / FS_HZ
    burst = np.exp(-((t_s - 10.0) ** 2) / 0.01)[:, None]  # 0.1 s Gaussian bump at 10 s
    y = remove_narrowband(burst)
    assert abs(np.argmax(y[:, 0]) - np.argmax(burst[:, 0])) <= 1
