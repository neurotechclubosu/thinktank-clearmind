import numpy as np

from src.revision.alignment import apply, reference_covariance, transport, window_covariances

SEED = 20261102


def correlated_windows(rng, mixing, n=400):
    return rng.standard_normal((n, 250, mixing.shape[0])) @ mixing.T


def test_transport_maps_source_covariance_to_target():
    rng = np.random.default_rng(SEED)
    src = correlated_windows(rng, rng.standard_normal((6, 6)))
    tgt = correlated_windows(rng, 3 * rng.standard_normal((6, 6)))
    cs, ct = reference_covariance(src), reference_covariance(tgt)
    a = transport(cs, ct)
    np.testing.assert_allclose(a @ cs @ a.T, ct, rtol=1e-8, atol=1e-10)  # exact on the references
    moved = window_covariances(apply(src, a)).mean(axis=0)  # and close on the raw data (ill-conditioned mixing)
    target = window_covariances(tgt).mean(axis=0)
    assert np.linalg.norm(moved - target) / np.linalg.norm(target) < 0.1


def test_same_session_transport_is_near_identity():
    rng = np.random.default_rng(SEED)
    x = correlated_windows(rng, rng.standard_normal((6, 6)))
    c = reference_covariance(x)
    np.testing.assert_allclose(transport(c, c), np.eye(6), atol=1e-8)


def test_reference_covariance_is_positive_definite_with_rank_deficient_data():
    rng = np.random.default_rng(SEED)
    x = rng.standard_normal((50, 250, 3))
    x = np.concatenate([x, x[..., :1]], axis=2)  # duplicated channel -> singular raw covariance
    assert np.linalg.eigvalsh(reference_covariance(x)).min() > 0
