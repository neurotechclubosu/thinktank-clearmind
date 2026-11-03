"""Session alignment by covariance re-colouring (Euclidean-alignment style).

He H, Wu D (2019) Transfer learning for brain-computer interfaces: a Euclidean space data
alignment approach. IEEE TBME 67:399. doi:10.1109/TBME.2019.2913914.

Data from a source session are whitened by that session's reference covariance and re-coloured
with the target session's: x_aligned = A x, A = C_tgt^{1/2} C_src^{-1/2}. Reference covariances
come from rest (wait) EEG only.
"""
import numpy as np

# Fraction of the mean eigenvalue added to the diagonal, for numerical stability only. Kept tiny:
# these recordings share ~90% common signal, so the mean eigenvalue is dominated by one direction
# and a 5% ridge swamped the weak differential directions (38% covariance error in tests).
SHRINKAGE = 1e-4


def window_covariances(windows):
    """(n, n_samples, n_channels) -> (n, n_channels, n_channels), each window demeaned."""
    x = windows - windows.mean(axis=1, keepdims=True)
    return np.einsum("nti,ntj->nij", x, x) / (x.shape[1] - 1)


def reference_covariance(windows):
    c = window_covariances(np.asarray(windows, dtype=float)).mean(axis=0)
    return c + SHRINKAGE * np.trace(c) / len(c) * np.eye(len(c))


def _matrix_power(c, power):
    w, v = np.linalg.eigh(c)
    return (v * np.clip(w, 1e-12, None) ** power) @ v.T


def transport(c_source, c_target):
    """A such that A C_source A^T = C_target."""
    return _matrix_power(c_target, 0.5) @ _matrix_power(c_source, -0.5)


def apply(x, a):
    """Apply A to (..., n_samples, n_channels) data."""
    return np.asarray(x, dtype=float) @ a.T
