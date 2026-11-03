"""Cleaning for GhostTalker recordings: start-glitch crop, high-pass, comb and mains notches.

The 9.77 Hz comb (fs * 5/128, likely WiFi Shield packet timing) carries ~47% of
30-100 Hz power in the raw data; v1 turned that band directly into CMRO2.
All filters are zero-phase (filtfilt) so imagery-window timing is preserved.
"""
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, welch

from .constants import (COMB_FUNDAMENTAL_DEFAULT_HZ, COMB_SEARCH_RANGE_HZ, FS_HZ,
                        LINE_FREQ_HZ)

HIGHPASS_HZ = 0.5  # removes the large DC offsets in the raw counts
HIGHPASS_ORDER = 4
NOTCH_BANDWIDTH_HZ = 0.4  # fixed -3 dB width per notch; constant-Q notches ate ~19% of broadband gamma
COMB_ESTIMATE_NPERSEG = 4096  # 0.061 Hz resolution at 250 Hz


def comb_harmonics_hz(fundamental_hz, fs_hz=FS_HZ):
    """All comb harmonics strictly below Nyquist."""
    nyquist_hz = fs_hz / 2
    k = np.arange(1, int(nyquist_hz // fundamental_hz) + 1)
    return fundamental_hz * k[fundamental_hz * k < nyquist_hz - 0.5]


def estimate_comb_fundamental_hz(recordings, fs_hz=FS_HZ):
    """Harmonic-sum search for the comb fundamental across a subject's recordings.

    recordings: iterable of (n_samples, n_channels) arrays, already high-passed.
    Returns the fundamental in COMB_SEARCH_RANGE_HZ maximizing summed log power at its harmonics.
    """
    psds = []
    for x in recordings:
        f_hz, p = welch(x, fs=fs_hz, nperseg=min(COMB_ESTIMATE_NPERSEG, len(x)), axis=0)
        psds.append(np.median(p, axis=1))
    log_psd = np.log(np.mean(psds, axis=0))
    candidates_hz = np.arange(*COMB_SEARCH_RANGE_HZ, 0.0005)
    scores = [np.mean(np.interp(comb_harmonics_hz(c, fs_hz), f_hz, log_psd)) for c in candidates_hz]
    return float(candidates_hz[int(np.argmax(scores))])


def highpass(x, fs_hz=FS_HZ):
    b, a = butter(HIGHPASS_ORDER, HIGHPASS_HZ, btype="highpass", fs=fs_hz)
    return filtfilt(b, a, x, axis=0)


def notch_frequencies_hz(comb_fundamental_hz=COMB_FUNDAMENTAL_DEFAULT_HZ, fs_hz=FS_HZ):
    freqs = list(comb_harmonics_hz(comb_fundamental_hz, fs_hz)) + [LINE_FREQ_HZ]
    return sorted(set(np.round(freqs, 4)))


def remove_narrowband(x, comb_fundamental_hz=COMB_FUNDAMENTAL_DEFAULT_HZ, fs_hz=FS_HZ):
    """Cascade of zero-phase notches at every comb harmonic and at mains frequency."""
    y = np.asarray(x, dtype=float)
    for f0 in notch_frequencies_hz(comb_fundamental_hz, fs_hz):
        b, a = iirnotch(f0, f0 / NOTCH_BANDWIDTH_HZ, fs=fs_hz)
        y = filtfilt(b, a, y, axis=0)
    return y


GLITCH_Z = 8.0  # robust z of the sample-to-sample change that counts as a jump
GLITCH_MIN_CHANNEL_SHARE = 0.5  # a glitch moves most channels at once
GLITCH_MERGE_SAMPLES = 4  # jumps this close belong to one glitch (glitches span 3-4 samples)
GLITCH_MARGIN_SAMPLES = 1


def glitch_mask(x):
    """Boolean (n_samples,) mask of samples inside multi-channel glitches.

    The WiFi Shield recordings carry a 3-4 sample glitch every ~25.6 samples (102 ms) on most
    channels at once; its harmonic series is the 9.77 Hz comb. Detected from robust z-scores of
    first differences, on raw (unfiltered) data.
    """
    d = np.diff(x, axis=0)
    med = np.median(d, axis=0)
    mad = 1.4826 * np.median(np.abs(d - med), axis=0)
    z = np.abs(d - med) / np.where(mad > 0, mad, np.inf)
    jumps = np.flatnonzero((z > GLITCH_Z).mean(axis=1) >= GLITCH_MIN_CHANNEL_SHARE) + 1
    mask = np.zeros(len(x), dtype=bool)
    if len(jumps) == 0:
        return mask
    runs = np.split(jumps, np.flatnonzero(np.diff(jumps) > GLITCH_MERGE_SAMPLES) + 1)
    for r in runs:  # jumps at r[0] (entry) and r[-1] (exit): glitched samples are r[0] .. r[-1]-1
        mask[max(r[0] - GLITCH_MARGIN_SAMPLES, 0):min(r[-1] + GLITCH_MARGIN_SAMPLES, len(x))] = True
    return mask


def interpolate_glitches(x):
    """Linearly interpolate every channel across glitch samples. Returns (cleaned, mask)."""
    mask = glitch_mask(x)
    if not mask.any() or mask.all():
        return np.asarray(x, dtype=float), mask
    y = np.array(x, dtype=float)
    good, bad = np.flatnonzero(~mask), np.flatnonzero(mask)
    for c in range(y.shape[1]):
        y[bad, c] = np.interp(bad, good, y[good, c])
    return y, mask


def clean(x, comb_fundamental_hz=COMB_FUNDAMENTAL_DEFAULT_HZ, fs_hz=FS_HZ):
    """Interpolate glitches, high-pass, then notch residual comb and mains.

    x: (n_samples, n_channels), start glitch already cropped.
    """
    y, _ = interpolate_glitches(x)
    return remove_narrowband(highpass(y, fs_hz), comb_fundamental_hz, fs_hz)
