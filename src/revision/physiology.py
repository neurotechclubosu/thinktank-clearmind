"""Steady-state neurovascular chemistry of DiNuzzo et al. (2024).

DiNuzzo M, ..., Rothman DL. J Neurochem 168(5):632-662. doi:10.1111/jnc.15839 (PMC10628336).
Equation numbers below refer to that paper. The algebra matches v1's
src/eeg/EEG_NeurovascularVariables.py (checked 2026-11-02); this module adds
units, parameter uncertainty and tissue pO2, and takes fractional input only.

The model is steady state (fluxes settled after ~10-15 s). Feed it a slow,
hemodynamically filtered drive, not raw 2 s EEG windows.
"""
from dataclasses import dataclass, fields, replace

import numpy as np

CO2_SOLUBILITY_MM_PER_TORR = 0.0307  # eq 27


@dataclass(frozen=True)
class Params:
    """Table 1 of DiNuzzo et al. 2024 (mean values; SDs in PARAM_SD)."""
    n_coupling: float = 2.28  # dCBF' / dCMRO2' (linear fit to 89 measurements)
    oef0: float = 0.42  # baseline O2 extraction fraction (27 PET studies)
    o2_arterial_mm: float = 6.9  # arteriole whole-blood O2 concentration
    co2_arterial_plasma_mm: float = 25.6  # arteriole plasma CO2 concentration (used in eq 26)
    ph_arterial: float = 7.40
    p50_torr: float = 27.0  # Hb half-saturation pressure
    hill_h: float = 2.8
    haldane: float = 0.33  # HC
    hb_proton_cf: float = 0.14  # CF
    buffer_capacity: float = 26.0  # BC (units not specified in the source)
    pka: float = 6.10
    r_glyc: float = 3.1  # incremental nonoxidative : oxidative metabolism
    f_co2_plasma: float = 0.66
    f_v_plasma: float = 0.55
    po2_tissue0_torr: float = 27.0
    # Only the non-hemoglobin share (1 - HC) of extracted CO2 enters solution (eq 9), so it is
    # applied before converting to plasma in eq 26. The printed eq 24 and v1 omit it. Evidence
    # for including it: resting pCO2v 50.0 torr vs 49.8 implied by eq 37 (52.0 without), and a
    # closer match to the paper's own Table S8 model predictions. To confirm with D. Rothman.
    haldane_in_plasma_co2: bool = True


PARAM_SD = {  # Table 1 SDs; parameters without an SD are held fixed
    "n_coupling": 0.53, "oef0": 0.04, "o2_arterial_mm": 0.35, "co2_arterial_plasma_mm": 2.0,
    "ph_arterial": 0.02, "haldane": 0.05, "buffer_capacity": 1.1, "pka": 0.01,
    "r_glyc": 0.2, "f_v_plasma": 0.04, "po2_tissue0_torr": 3.7,
}


def sample_params(n_draws, seed, base=Params()):
    """Monte Carlo draws: independent normals with Table 1 SDs (seeded)."""
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        kw = {f.name: getattr(base, f.name) for f in fields(base)}
        for name, sd in PARAM_SD.items():
            kw[name] = rng.normal(kw[name], sd)
        draws.append(replace(base, **kw))
    return draws


def steady_state(dcmro2_frac, p=Params(), cbf_rel=None):
    """Outputs for a fractional CMRO2 change (0 = rest). Array-friendly.

    cbf_rel: CBF/CBF0. Default = steady-state coupling 1 + n*d (DiNuzzo). Pass the
    balloon-model flow instead to evaluate the chemistry quasi-statically along a
    dynamic trajectory (an approximation: the paper's model is steady state).

    Returns dict with oef, cbf_rel (CBF/CBF0), ph_venous, pco2_venous_torr,
    po2_capillary_torr, po2_tissue_torr, proton_lactate_mm, proton_solution_mm.
    """
    d = np.asarray(dcmro2_frac, dtype=float)
    cbf_rel = 1 + p.n_coupling * d if cbf_rel is None else np.asarray(cbf_rel, dtype=float)
    oef = p.oef0 * (1 + d) / cbf_rel  # eq 2 (Fick)
    o2_extracted_mm = p.o2_arterial_mm * oef
    proton_lactate_mm = (2 * p.r_glyc / 6) * (d / (1 + d)) * o2_extracted_mm  # eq 15
    proton_solution_mm = (o2_extracted_mm * (1 - p.haldane) * (1 - p.hb_proton_cf)
                          + proton_lactate_mm)  # eqs 17-18
    ph_venous = p.ph_arterial - proton_solution_mm / p.buffer_capacity  # eqs 19-20
    co2_in_solution_mm = o2_extracted_mm * ((1 - p.haldane) if p.haldane_in_plasma_co2 else 1.0)
    co2_gas_mm = ((p.co2_arterial_plasma_mm + p.f_co2_plasma / p.f_v_plasma * co2_in_solution_mm)
                  / (1 + 10 ** (ph_venous - p.pka)))  # eq 26
    pco2_venous_torr = co2_gas_mm / CO2_SOLUBILITY_MM_PER_TORR  # eq 27
    hill_term = (2 / oef - 1) ** (1 / p.hill_h)
    po2_capillary_torr = p.p50_torr * hill_term  # eq 30
    k_o2_rel = 1 / (p.p50_torr * ((2 / p.oef0 - 1) ** (1 / p.hill_h) - p.po2_tissue0_torr / p.p50_torr))  # eq 32
    po2_tissue_torr = p.p50_torr * (hill_term - (1 + d) / (k_o2_rel * p.p50_torr))  # eq 31
    return {"oef": oef, "cbf_rel": cbf_rel, "ph_venous": ph_venous,
            "pco2_venous_torr": pco2_venous_torr, "po2_capillary_torr": po2_capillary_torr,
            "po2_tissue_torr": po2_tissue_torr, "proton_lactate_mm": proton_lactate_mm,
            "proton_solution_mm": proton_solution_mm}
