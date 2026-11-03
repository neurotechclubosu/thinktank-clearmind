"""EEG -> neural drive -> fractional CMRO2 demand.

Per recall and channel, band power in the 2 s imagery window is compared with the 1 s
wait baseline just before it: z_band = ln(P_imagery / P_baseline). Units cancel, so the
unverified amplitude scaling and gain do not matter.

Drives (dimensionless, positive = more activity):
  alpha_beta (primary): -(z_alpha + z_beta) / 2. Task-related alpha/beta desynchronization
      tracks BOLD increases (Scheeringa et al. 2011 Neuron 69:572, doi:10.1016/j.neuron.2010.11.044).
  gamma (sensitivity): z_gamma over 30-55 Hz; scalp gamma during speech imagery is
      muscle-prone (Muthukumaraswamy 2013).
  spectral_shift (sensitivity): ln of the power-weighted mean frequency ratio
      (Kilner et al. 2005 NeuroImage 28:280, doi:10.1016/j.neuroimage.2005.06.008).

Demand (Hyder et al. 2013 PNAS 110:3549, doi:10.1073/pnas.1214912110: ~80% of awake cortical
energy use is signalling, which scales with activity; the rest is fixed):
  dCMRO2 = f_sig * (A/A0 - 1),  A/A0 - 1 = gain * drive,  clipped to DEMAND_LIMITS.
`gain` has no measured value for scalp EEG. Its prior range is an ASSUMPTION chosen so that a
typical task alpha/beta desynchronization (power down 20-40%, drive ~0.2-0.5) maps to roughly
5-20% CMRO2, the range of task activations in PET/calibrated fMRI. It is sampled in uncertainty runs.
"""
import numpy as np
from scipy.signal import welch

from .constants import FS_HZ

WELCH_NPERSEG = 250  # 1 s windows -> 1 Hz bins for both the 2 s imagery and 1 s baseline
BANDS_HZ = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0),
            "gamma": (30.0, 55.0), "high": (65.0, 115.0)}  # "high" = muscle-sensitive proxy
SHIFT_RANGE_HZ = (1.0, 55.0)

F_SIG_RANGE = (0.7, 0.9)  # signalling share of energy use, around Hyder 2013's ~0.8
GAIN_RANGE = (0.2, 0.85)  # ASSUMPTION, see module docstring; sampled log-uniformly
DEMAND_LIMITS = (-0.3, 0.3)  # physiological range of fractional CMRO2 change


def _psd(x):
    """x: (..., n_samples, n_channels) -> f_hz, psd (..., n_freq, n_channels)."""
    return welch(x, fs=FS_HZ, nperseg=WELCH_NPERSEG, axis=-2)


def _band_stats(f_hz, p):
    out = {band: p[..., (f_hz >= lo) & (f_hz < hi), :].sum(axis=-2) for band, (lo, hi) in BANDS_HZ.items()}
    sel = (f_hz >= SHIFT_RANGE_HZ[0]) & (f_hz < SHIFT_RANGE_HZ[1])
    out["spectral_shift"] = (f_hz[sel][:, None] * p[..., sel, :]).sum(axis=-2) / p[..., sel, :].sum(axis=-2)
    return out


def band_log_ratios(imagery, baseline):
    """ln(P_imagery / P_baseline) per band, using equal-length windows.

    Inputs (n_recalls, n_samples, n_channels). The imagery window is split into consecutive
    chunks as long as the baseline and each chunk is compared with the baseline; log ratios
    are averaged over chunks. Comparing one 2 s Welch estimate with one 1 s estimate is biased:
    the longer window is more likely to contain a residual transient, which dominates averaged
    power (observed: spurious +0.2 to +1.8 ln-units before this change).

    Returns dict band -> (n_recalls, n_channels), plus 'spectral_shift'.
    """
    n = baseline.shape[-2]
    f_hz, p_base = _psd(baseline)
    base = _band_stats(f_hz, p_base)
    chunks = [imagery[..., k * n:(k + 1) * n, :] for k in range(imagery.shape[-2] // n)]
    per_chunk = [_band_stats(f_hz, _psd(c)[1]) for c in chunks]
    return {k: np.mean([np.log(pc[k] / base[k]) for pc in per_chunk], axis=0) for k in base}


def drives(ratios):
    """Drive variants from band_log_ratios output; each (n_recalls, n_channels)."""
    return {"alpha_beta": -(ratios["alpha"] + ratios["beta"]) / 2,
            "gamma": ratios["gamma"],
            "spectral_shift": ratios["spectral_shift"]}


def demand(drive, gain, f_sig=0.8):
    """Fractional CMRO2 demand from a drive (Hyder split), clipped to DEMAND_LIMITS."""
    return np.clip(f_sig * gain * np.asarray(drive, dtype=float), *DEMAND_LIMITS)


def sample_mapping(n_draws, seed):
    """Seeded draws of (gain, f_sig): gain log-uniform on GAIN_RANGE, f_sig uniform on F_SIG_RANGE."""
    rng = np.random.default_rng(seed)
    gain = np.exp(rng.uniform(np.log(GAIN_RANGE[0]), np.log(GAIN_RANGE[1]), n_draws))
    f_sig = rng.uniform(*F_SIG_RANGE, n_draws)
    return gain, f_sig
