"""Balloon-windkessel hemodynamics with a separate CMRO2 input, plus BOLD.

Flow:    ds/dt = gain * x(t) - kappa * s - gamma * (f - 1),   df/dt = s        (Friston et al. 2000)
Volume:  tau0 dv/dt = f - v**(1/alpha)                                           (Buxton et al. 1998)
Deoxy:   tau0 dq/dt = m - v**(1/alpha - 1) * q                                   (Buxton et al. 2004)
CMRO2:   tau_m dm/dt = (1 + x(t)) - m        (first-order lag; tau_m is an assumption, see below)
BOLD:    y = V0 * [k1 (1 - q) + k2 (1 - q/v) + k3 (1 - v)], k1 = 7 E0, k2 = 2, k3 = 2 E0 - 0.2  (Friston et al. 2000)

x(t) is the fractional CMRO2 demand (from EEG via the Hyder split). The flow gain is
set to gamma * n so that steady-state CBF/CBF0 - 1 = n * x, matching DiNuzzo's coupling
(dCBF' = n dCMRO2'). At steady state q/v = m/f = OEF/OEF0, i.e. DiNuzzo eq 2.

References: Friston KJ et al. 2000 NeuroImage 12:466, doi:10.1006/nimg.2000.0630;
Buxton RB, Wong EC, Frank LR 1998 Magn Reson Med 39:855, doi:10.1002/mrm.1910390602;
Buxton RB, Uludag K, Dubowitz DJ, Liu TT 2004 NeuroImage 23 S220, doi:10.1016/j.neuroimage.2004.07.013.
Deterministic fixed-step RK4 on the input sampling grid.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HemoParams:
    kappa_per_s: float = 0.65  # signal decay (Friston 2000)
    gamma_per_s: float = 0.41  # flow-dependent feedback (Friston 2000)
    tau0_s: float = 0.98  # transit time (Friston 2000)
    alpha_grubb: float = 0.32  # Grubb exponent (Friston 2000)
    e0: float = 0.34  # resting O2 extraction in the BOLD equation (Friston 2000; DiNuzzo OEF0 = 0.42)
    v0: float = 0.02  # resting venous blood volume fraction (Friston 2000)
    tau_m_s: float = 1.0  # CMRO2 lag behind demand: ASSUMPTION, sampled 0.5-2 s in uncertainty runs
    n_coupling: float = 2.28  # DiNuzzo et al. 2024 Table 1


def _rhs(state, x, p):
    s, f, v, q, m = state
    ds = p.gamma_per_s * p.n_coupling * x - p.kappa_per_s * s - p.gamma_per_s * (f - 1)
    df = s
    dv = (f - v ** (1 / p.alpha_grubb)) / p.tau0_s
    dq = (m - v ** (1 / p.alpha_grubb - 1) * q) / p.tau0_s
    dm = ((1 + x) - m) / p.tau_m_s
    return np.array([ds, df, dv, dq, dm])


def simulate_batch(demand_frac, fs_hz, p=HemoParams()):
    """Vectorized simulate() for many demand series at once: demand (n_series, n_samples).

    Returns dict of (n_series, n_samples) arrays with the same keys as simulate().
    """
    x = np.asarray(demand_frac, dtype=float)
    dt = 1.0 / fs_hz
    state = np.vstack([np.zeros(len(x)), np.ones((4, len(x)))])  # (5, n_series)
    out = np.empty((x.shape[1], 5, len(x)))
    for i in range(x.shape[1]):
        out[i] = state
        xi = x[:, i]
        x_next = x[:, i + 1] if i + 1 < x.shape[1] else xi
        x_mid = 0.5 * (xi + x_next)
        k1 = _rhs(state, xi, p)
        k2 = _rhs(state + 0.5 * dt * k1, x_mid, p)
        k3 = _rhs(state + 0.5 * dt * k2, x_mid, p)
        k4 = _rhs(state + dt * k3, x_next, p)
        state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    s, f, v, q, m = np.transpose(out, (1, 2, 0))
    bold = p.v0 * (7 * p.e0 * (1 - q) + 2 * (1 - q / v) + (2 * p.e0 - 0.2) * (1 - v))
    return {"cbf_rel": f, "cbv_rel": v, "deoxy_rel": q, "cmro2_rel": m, "oef_rel": q / v, "bold_frac": bold}


def simulate(demand_frac, fs_hz, p=HemoParams()):
    """Integrate the model for a demand time series x(t) (fractional CMRO2, 0 = rest).

    Returns dict of arrays (same length as input): cbf_rel f, cbv_rel v, deoxy_rel q,
    cmro2_rel m, oef_rel (q/v = OEF/OEF0) and bold_frac (fractional BOLD signal change).
    """
    x = np.asarray(demand_frac, dtype=float)
    dt = 1.0 / fs_hz
    state = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
    out = np.empty((len(x), 5))
    for i, xi in enumerate(x):
        out[i] = state
        x_next = x[i + 1] if i + 1 < len(x) else xi
        x_mid = 0.5 * (xi + x_next)
        k1 = _rhs(state, xi, p)
        k2 = _rhs(state + 0.5 * dt * k1, x_mid, p)
        k3 = _rhs(state + 0.5 * dt * k2, x_mid, p)
        k4 = _rhs(state + dt * k3, x_next, p)
        state = state + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    s, f, v, q, m = out.T
    bold = p.v0 * (7 * p.e0 * (1 - q) + 2 * (1 - q / v) + (2 * p.e0 - 0.2) * (1 - v))
    return {"cbf_rel": f, "cbv_rel": v, "deoxy_rel": q, "cmro2_rel": m,
            "oef_rel": q / v, "bold_frac": bold}
