"""Tests against DiNuzzo et al. 2024 (PMC10628336) reported values and v1 equivalence."""
import importlib.util
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.revision.physiology import Params, sample_params, steady_state

P = Params()
PHYSIOLOGICAL_DCMRO2 = np.linspace(0.0, 0.30, 31)  # activation range used for tolerance checks
SEED = 20261102


def load_v1():
    path = Path(__file__).resolve().parents[2] / "src" / "eeg" / "EEG_NeurovascularVariables.py"
    spec = importlib.util.spec_from_file_location("v1_nv", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.calculate_neurovascular_variables


def test_resting_values_match_paper():
    r = steady_state(0.0)
    assert r["ph_venous"] == pytest.approx(7.34, abs=0.01)  # "baseline pHv ~7.34 at OEF0 = 0.42"
    assert r["oef"] == pytest.approx(0.42)
    assert r["cbf_rel"] == pytest.approx(1.0)
    assert r["po2_tissue_torr"] == pytest.approx(27.0)  # Table 1 pO2T by construction (eq 32)


def test_higher_baseline_oef_lowers_resting_ph_as_reported():
    r = steady_state(0.0, replace(P, oef0=0.70))
    assert r["ph_venous"] == pytest.approx(7.30, abs=0.01)  # "drops to about 7.30"


def test_fick_mass_balance_holds():
    d = PHYSIOLOGICAL_DCMRO2
    r = steady_state(d)
    cmro2_rel = r["cbf_rel"] * r["oef"] / P.oef0  # CMRO2 = CBF * [O2A] * OEF, normalised
    np.testing.assert_allclose(cmro2_rel, 1 + d, rtol=1e-12)


def test_default_coupling_keeps_venous_ph_pco2_and_tissue_po2_within_paper_tolerances():
    r0, r = steady_state(0.0), steady_state(PHYSIOLOGICAL_DCMRO2)
    assert np.all(np.abs(r["ph_venous"] / r0["ph_venous"] - 1) <= 0.0025)  # +-0.25% pHv
    assert np.all(np.abs(r["pco2_venous_torr"] / r0["pco2_venous_torr"] - 1) <= 0.04)  # +-4% pCO2v
    assert np.all(np.abs(r["po2_tissue_torr"] / r0["po2_tissue_torr"] - 1) <= 0.10)  # "within ~10%"


def test_weak_coupling_breaks_homeostasis():
    """n = 1 (CBF tracks CMRO2 only) should push tissue pO2 out of the tolerated range."""
    r0, r = steady_state(0.0), steady_state(0.30, replace(P, n_coupling=1.0))
    assert abs(r["po2_tissue_torr"] / r0["po2_tissue_torr"] - 1) > 0.05


def test_without_flow_increase_tissue_o2_falls_sharply():
    """Buxton 2010: CMRO2 +20% with no CBF change -> large tissue pO2 fall (~30%)."""
    buxton = replace(P, p50_torr=26.0, oef0=0.40, po2_tissue0_torr=25.0, n_coupling=0.0)
    drop = 1 - steady_state(0.20, buxton)["po2_tissue_torr"] / 25.0
    assert 0.2 < drop < 0.5


def test_matches_v1_chemistry_given_fractional_input():
    """With v1's pCO2 form (no Haldane factor in eq 26) the two implementations agree exactly."""
    v1 = load_v1()({"x": [0.0, 0.1, 0.2, 0.3]})
    r = steady_state(np.array([0.0, 0.1, 0.2, 0.3]), replace(P, haldane_in_plasma_co2=False))
    np.testing.assert_allclose(v1["OEF"]["x"], r["oef"], rtol=1e-12)
    np.testing.assert_allclose(v1["ph_V"]["x"], r["ph_venous"], rtol=1e-12)
    np.testing.assert_allclose(v1["p_CO2_V"]["x"], r["pco2_venous_torr"], rtol=1e-12)
    np.testing.assert_allclose(v1["pO2_cap"]["x"], r["po2_capillary_torr"], rtol=1e-12)


def test_monte_carlo_draws_are_seeded_and_centred():
    a, b = sample_params(200, SEED), sample_params(200, SEED)
    assert [x.n_coupling for x in a] == [x.n_coupling for x in b]
    assert np.mean([x.n_coupling for x in a]) == pytest.approx(2.28, abs=0.1)
