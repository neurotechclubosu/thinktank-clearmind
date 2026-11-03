"""Sobol variance decomposition (Saltelli sampling).

First-order: Saltelli A et al. (2010) Comput Phys Commun 181:259, doi:10.1016/j.cpc.2009.09.018.
Total-order: Jansen MJW (1999) Comput Phys Commun 117:35, doi:10.1016/S0010-4655(98)00154-4.
Inputs are sampled on the unit hypercube; `transform` maps them to model inputs.
"""
import numpy as np


def saltelli_matrices(n_base, n_inputs, rng):
    a, b = rng.random((n_base, n_inputs)), rng.random((n_base, n_inputs))
    ab = np.stack([np.where(np.arange(n_inputs) == i, b, a) for i in range(n_inputs)])  # A with column i from B
    return a, b, ab


def valid_mask(f_a, f_b, f_ab):
    """(N, n_out): samples whose output is finite in A, B and every AB matrix."""
    return np.isfinite(f_a) & np.isfinite(f_b) & np.all(np.isfinite(f_ab), axis=0)


def indices(f_a, f_b, f_ab):
    """f_a, f_b: (N, n_out); f_ab: (D, N, n_out). Returns first-order S1 and total ST, (D, n_out).

    Samples that are non-finite in any matrix are dropped per output (e.g. non-physical model states).
    """
    ok = valid_mask(f_a, f_b, f_ab)
    fa, fb = np.where(ok, f_a, np.nan), np.where(ok, f_b, np.nan)
    fab = np.where(ok[None], f_ab, np.nan)
    var = np.nanvar(np.concatenate([fa, fb]), axis=0)
    var = np.where(var > 0, var, np.nan)
    s1 = np.nanmean(fb[None] * (fab - fa[None]), axis=1) / var
    st = 0.5 * np.nanmean((fa[None] - fab) ** 2, axis=1) / var
    return s1, st


def analyze(model, transform, n_inputs, n_base, seed, n_boot=200):
    """model(X) -> (n, n_out). Returns dict with S1, ST and bootstrap 95% intervals."""
    rng = np.random.default_rng(seed)
    a, b, ab = saltelli_matrices(n_base, n_inputs, rng)
    f_a, f_b = model(transform(a)), model(transform(b))
    f_ab = np.stack([model(transform(m)) for m in ab])
    s1, st = indices(f_a, f_b, f_ab)
    boot = [indices(f_a[i], f_b[i], f_ab[:, i]) for i in (rng.integers(0, n_base, n_base) for _ in range(n_boot))]
    s1b, stb = np.array([x[0] for x in boot]), np.array([x[1] for x in boot])
    return {"S1": s1, "ST": st, "S1_ci": np.nanpercentile(s1b, [2.5, 97.5], axis=0),
            "ST_ci": np.nanpercentile(stb, [2.5, 97.5], axis=0)}
