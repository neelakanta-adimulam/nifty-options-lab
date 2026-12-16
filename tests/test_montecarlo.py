import numpy as np
import pytest

from optionslab import bsm
from optionslab.montecarlo import mc_price, simulate_gbm

S, K, T, R, SIG, Q = 100.0, 105.0, 0.75, 0.05, 0.25, 0.02


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("anti,cv", [(False, False), (True, False), (True, True), (False, True)])
def test_mc_within_three_standard_errors(kind, anti, cv):
    res = mc_price(S, K, T, R, SIG, Q, kind, n_paths=200_000, antithetic=anti, control_variate=cv, seed=11)
    exact = bsm.price(S, K, T, R, SIG, Q, kind)
    assert abs(res.price - exact) < 3 * res.std_error
    lo, hi = res.ci95
    assert lo < res.price < hi


def test_variance_reduction_lowers_standard_error():
    plain = mc_price(S, K, T, R, SIG, Q, "call", n_paths=100_000, antithetic=False, seed=3)
    both = mc_price(S, K, T, R, SIG, Q, "call", n_paths=100_000, antithetic=True, control_variate=True, seed=3)
    assert both.std_error < 0.5 * plain.std_error


def test_seed_reproducible_and_path_shape():
    a = mc_price(S, K, T, R, SIG, seed=5, n_paths=1000)
    b = mc_price(S, K, T, R, SIG, seed=5, n_paths=1000)
    assert a.price == b.price
    paths = simulate_gbm(S, T, R, SIG, Q, n_steps=12, n_paths=2000, antithetic=True, seed=1)
    assert paths.shape == (2000, 13)
    assert np.all(paths[:, 0] == S)
    # risk-neutral drift: E[S_T] = S e^{(r-q)T}
    big = simulate_gbm(S, T, R, SIG, Q, n_steps=4, n_paths=200_000, antithetic=True, seed=2)
    assert big[:, -1].mean() == pytest.approx(S * np.exp((R - Q) * T), rel=2e-3)
