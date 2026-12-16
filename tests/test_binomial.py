import numpy as np
import pytest

from optionslab import binomial, bsm

S, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.2


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_crr_european_converges_to_bsm(kind, q):
    tree = binomial.crr_price(S, K, T, R, SIG, q, kind, american=False, steps=1000)
    assert tree == pytest.approx(bsm.price(S, K, T, R, SIG, q, kind), abs=0.01)


@pytest.mark.parametrize("strike", [80.0, 100.0, 120.0])
def test_american_put_at_least_european(strike):
    am = binomial.crr_price(S, strike, T, R, SIG, 0.0, "put", american=True, steps=500)
    eu = binomial.crr_price(S, strike, T, R, SIG, 0.0, "put", american=False, steps=500)
    assert am >= eu
    assert am >= max(strike - S, 0.0)
    if strike >= 100:
        assert am > eu + 1e-3  # early exercise premium is real for these puts


def test_american_call_equals_european_without_dividends():
    for strike in (80.0, 100.0, 120.0):
        am = binomial.crr_price(S, strike, T, R, SIG, 0.0, "call", american=True, steps=500)
        eu = binomial.crr_price(S, strike, T, R, SIG, 0.0, "call", american=False, steps=500)
        assert am == pytest.approx(eu, abs=1e-10)


def test_american_call_worth_more_with_high_dividend():
    am = binomial.crr_price(S, 80.0, T, R, SIG, 0.08, "call", american=True, steps=500)
    eu = binomial.crr_price(S, 80.0, T, R, SIG, 0.08, "call", american=False, steps=500)
    assert am > eu


def test_exercise_boundary_shape():
    tau, b = binomial.american_put_boundary(S, K, T, R, SIG, steps=800)
    assert tau[0] == pytest.approx(T) and tau[-1] == pytest.approx(0.0)
    finite = np.isfinite(b)
    assert finite.sum() > 0.8 * len(b)
    assert np.all(b[finite] <= K + 1e-9)
    # Boundary rises toward the strike as expiry approaches (allowing tree staircase noise).
    early, late = np.nanmean(b[50:150]), np.nanmean(b[-100:])
    assert late > early


def test_degenerate_cases_and_validation():
    assert binomial.crr_price(110, 100, 0.0, R, SIG, kind="call") == pytest.approx(10.0)
    assert binomial.crr_price(90, 100, 0.5, R, 0.0, kind="put", american=True) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        binomial.crr_price(S, K, T, R, SIG, steps=0)
    with pytest.raises(ValueError):
        binomial.crr_price(S, K, 1.0, 0.9, 0.01, steps=2)  # p outside (0, 1)


def test_convergence_helper():
    vals = binomial.crr_convergence(S, K, T, R, SIG, steps=[50, 500])
    target = bsm.price(S, K, T, R, SIG)
    assert abs(vals[1] - target) < abs(vals[0] - target)
