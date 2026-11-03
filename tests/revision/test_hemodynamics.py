import numpy as np
import pytest

from src.revision.hemodynamics import HemoParams, simulate
from src.revision.physiology import Params, steady_state

FS_HZ = 25.0  # hemodynamics are slow; 25 Hz is ample and fast to integrate
P = HemoParams()


def step(level, on_s, total_s):
    x = np.zeros(int(total_s * FS_HZ))
    x[: int(on_s * FS_HZ)] = level
    return x


def test_batch_matches_single_series():
    from src.revision.hemodynamics import simulate_batch
    xs = np.stack([step(0.1, 2.0, 15.0), step(0.25, 4.0, 15.0), np.zeros(int(15 * FS_HZ))])
    batch = simulate_batch(xs, FS_HZ)
    for i, x in enumerate(xs):
        np.testing.assert_allclose(batch["bold_frac"][i], simulate(x, FS_HZ)["bold_frac"], atol=1e-12)


def test_rest_stays_at_rest():
    r = simulate(np.zeros(500), FS_HZ)
    for k in ("cbf_rel", "cbv_rel", "deoxy_rel", "cmro2_rel"):
        np.testing.assert_allclose(r[k], 1.0, atol=1e-12)
    np.testing.assert_allclose(r["bold_frac"], 0.0, atol=1e-12)


def test_sustained_demand_reaches_dinuzzo_steady_state():
    x = np.full(int(120 * FS_HZ), 0.20)
    r = simulate(x, FS_HZ)
    assert r["cbf_rel"][-1] == pytest.approx(1 + P.n_coupling * 0.20, rel=1e-3)
    assert r["cmro2_rel"][-1] == pytest.approx(1.20, rel=1e-3)
    # q/v = OEF/OEF0 must equal DiNuzzo eq 2 at steady state
    oef_dinuzzo = steady_state(0.20, Params(n_coupling=P.n_coupling))["oef"] / Params().oef0
    assert r["oef_rel"][-1] == pytest.approx(float(oef_dinuzzo), rel=1e-3)


def test_brief_activation_gives_canonical_bold_shape():
    r = simulate(step(0.20, on_s=2.0, total_s=30.0), FS_HZ)
    bold = r["bold_frac"]
    t_peak_s = np.argmax(bold) / FS_HZ
    assert 3.0 <= t_peak_s <= 8.0  # canonical HRF peaks ~5 s
    assert bold.max() > 0  # flow-metabolism coupling n > 1 -> positive BOLD
    assert bold[int(12 * FS_HZ):].min() < 0  # post-stimulus undershoot


def test_coupling_below_one_gives_negative_bold():
    r = simulate(np.full(int(60 * FS_HZ), 0.20), FS_HZ, HemoParams(n_coupling=0.8))
    assert r["bold_frac"][-1] < 0


def test_dynamic_flow_feeds_chemistry_quasistatically():
    r = simulate(np.full(int(120 * FS_HZ), 0.20), FS_HZ)
    chem = steady_state(r["cmro2_rel"] - 1, cbf_rel=r["cbf_rel"])
    ref = steady_state(0.20)
    assert chem["ph_venous"][-1] == pytest.approx(float(ref["ph_venous"]), abs=1e-4)
    assert chem["po2_tissue_torr"][-1] == pytest.approx(float(ref["po2_tissue_torr"]), abs=1e-2)
