"""Reproduce DiNuzzo et al. 2024 Supplementary Table 8 (16 human arteriovenous-difference studies).

Inputs per row: measured OEF, arterial pCO2 and arterial pH; resting state (no activation).
Arterial plasma CO2 follows from Henderson-Hasselbalch. Per-study arterial O2 content is not
listed, so the Table 1 value (6.9 mM) is used for all rows; hypoxia rows differ most for that reason.
"""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.revision.physiology import CO2_SOLUBILITY_MM_PER_TORR, Params, steady_state

TABLE_S8 = pd.read_csv(Path(__file__).parent / "data" / "dinuzzo2024_tableS8.csv")
P = Params()


def predict(table, base=P):
    ph, pco2 = [], []
    for _, r in table.iterrows():
        co2_plasma_mm = CO2_SOLUBILITY_MM_PER_TORR * r.pco2_arterial_torr * (1 + 10 ** (r.ph_arterial - base.pka))
        q = replace(base, oef0=r.oef, ph_arterial=r.ph_arterial, co2_arterial_plasma_mm=co2_plasma_mm)
        s = steady_state(0.0, q)
        ph.append(float(s["ph_venous"]))
        pco2.append(float(s["pco2_venous_torr"]))
    return np.array(ph), np.array(pco2)


def slope_through_origin(measured, predicted):
    return float(np.sum(measured * predicted) / np.sum(measured ** 2))


def test_close_to_papers_own_model_predictions():
    ph, pco2 = predict(TABLE_S8)
    normoxic = ~TABLE_S8["condition"].str.contains("hypox").to_numpy()
    assert np.median(np.abs(ph - TABLE_S8["ph_venous_model"])) <= 0.01
    assert abs(np.mean(pco2[normoxic] - TABLE_S8["pco2_venous_model_torr"][normoxic])) <= 1.0


def test_haldane_factor_matches_paper_better_than_v1_form():
    _, with_factor = predict(TABLE_S8)
    _, without = predict(TABLE_S8, replace(P, haldane_in_plasma_co2=False))
    target = TABLE_S8["pco2_venous_model_torr"].to_numpy()
    assert np.mean(np.abs(with_factor - target)) < np.mean(np.abs(without - target))


def test_resting_pco2_matches_equation_37():
    assert float(steady_state(0.0)["pco2_venous_torr"]) == pytest.approx(49.8, abs=0.5)


def test_reproduces_validation_against_measured_venous_blood():
    """Paper: pHv slope 1.002 (R2 0.89), pCO2v slope 1.007 (R2 0.69)."""
    ph, pco2 = predict(TABLE_S8)
    for measured, predicted, min_r2 in ((TABLE_S8["ph_venous_measured"], ph, 0.75),
                                        (TABLE_S8["pco2_venous_measured_torr"], pco2, 0.6)):
        assert slope_through_origin(measured.to_numpy(), predicted) == pytest.approx(1.0, abs=0.03)
        assert np.corrcoef(measured, predicted)[0, 1] ** 2 >= min_r2
