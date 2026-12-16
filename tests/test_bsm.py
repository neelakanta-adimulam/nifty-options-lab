import numpy as np
import pytest

from optionslab import bsm

# Hull-style textbook case.
S, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.2


def test_textbook_call_and_put():
    assert bsm.price(S, K, T, R, SIG, 0.0, "call") == pytest.approx(10.4506, abs=1e-4)
    assert bsm.price(S, K, T, R, SIG, 0.0, "put") == pytest.approx(5.5735, abs=1e-4)


def test_shortcuts_and_nse_labels():
    assert bsm.call_price(S, K, T, R, SIG) == pytest.approx(bsm.price(S, K, T, R, SIG, kind="CE"))
    assert bsm.put_price(S, K, T, R, SIG) == pytest.approx(bsm.price(S, K, T, R, SIG, kind="pe"))


@pytest.mark.parametrize("q", [0.0, 0.012, 0.04])
@pytest.mark.parametrize("strike", [80.0, 100.0, 125.0])
def test_put_call_parity_with_dividend_yield(q, strike):
    c = bsm.price(S, strike, 0.7, R, 0.3, q, "call")
    p = bsm.price(S, strike, 0.7, R, 0.3, q, "put")
    assert abs(bsm.parity_residual(c, p, S, strike, 0.7, R, q)) < 1e-10
    assert bsm.check_put_call_parity(c, p, S, strike, 0.7, R, q)
    assert not bsm.check_put_call_parity(c + 0.01, p, S, strike, 0.7, R, q)


def test_vectorised_matches_scalar():
    strikes = np.array([22000.0, 24000.0, 26000.0])
    kinds = np.array(["call", "put", "call"])
    vec = bsm.price(24000.0, strikes, 30 / 365, 0.065, 0.13, 0.012, kinds)
    for i in range(3):
        assert vec[i] == pytest.approx(bsm.price(24000.0, strikes[i], 30 / 365, 0.065, 0.13, 0.012, kinds[i]))
    assert isinstance(bsm.price(S, K, T, R, SIG), float)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("spot", [85.0, 100.0, 118.0])
def test_greeks_match_central_differences(kind, spot):
    q, T0, sig, r = 0.02, 0.5, 0.25, 0.05
    g = bsm.greeks(spot, K, T0, r, sig, q, kind)

    def p(s=spot, t=T0, v=sig, rr=r):
        return bsm.price(s, K, t, rr, v, q, kind)

    h = 1e-2
    assert g.delta == pytest.approx((p(s=spot + h) - p(s=spot - h)) / (2 * h), abs=1e-6)
    assert g.gamma == pytest.approx((p(s=spot + h) - 2 * p() + p(s=spot - h)) / h**2, abs=1e-5)
    hv = 1e-5
    assert g.vega == pytest.approx((p(v=sig + hv) - p(v=sig - hv)) / (2 * hv), rel=1e-6)
    ht = 1e-6
    # theta is dV/dt with calendar time moving forward = -dV/dT
    assert g.theta == pytest.approx(-(p(t=T0 + ht) - p(t=T0 - ht)) / (2 * ht), rel=1e-5)
    hr = 1e-6
    assert g.rho == pytest.approx((p(rr=r + hr) - p(rr=r - hr)) / (2 * hr), rel=1e-5)


def test_greek_units():
    args = (24000.0, 24000.0, 30 / 365, 0.065, 0.13, 0.012, "call")
    g = bsm.greeks(*args)
    assert bsm.vega(*args) == pytest.approx(g.vega / 100)
    assert bsm.vega(*args, unit="decimal") == pytest.approx(g.vega)
    assert bsm.theta(*args) == pytest.approx(g.theta / 365)
    assert bsm.theta(*args, unit="year") == pytest.approx(g.theta)
    assert bsm.rho(*args) == pytest.approx(g.rho / 100)
    assert bsm.delta(*args) == pytest.approx(g.delta)
    assert bsm.gamma(*args) == pytest.approx(g.gamma)
    with pytest.raises(ValueError):
        bsm.vega(*args, unit="bps")


def test_expiry_and_zero_vol_limits():
    assert bsm.price(110, 100, 0.0, R, SIG, kind="call") == pytest.approx(10.0)
    assert bsm.price(90, 100, 0.0, R, SIG, kind="call") == 0.0
    assert bsm.price(90, 100, 0.0, R, SIG, kind="put") == pytest.approx(10.0)
    # zero vol: discounted forward intrinsic
    assert bsm.price(100, 90, 1.0, R, 0.0, kind="call") == pytest.approx(100 - 90 * np.exp(-R))
    assert bsm.delta(110, 100, 0.0, R, SIG, kind="call") == 1.0
    assert bsm.delta(90, 100, 0.0, R, SIG, kind="put") == -1.0
    assert bsm.gamma(110, 100, 0.0, R, SIG) == 0.0


def test_price_bounds_hold_on_a_grid():
    spots = np.linspace(50, 150, 41)
    c = bsm.price(spots, K, T, R, SIG, 0.01, "call")
    p = bsm.price(spots, K, T, R, SIG, 0.01, "put")
    fwd_S, fwd_K = spots * np.exp(-0.01 * T), K * np.exp(-R * T)
    assert np.all(c >= np.maximum(fwd_S - fwd_K, 0) - 1e-12) and np.all(c <= fwd_S)
    assert np.all(p >= np.maximum(fwd_K - fwd_S, 0) - 1e-12) and np.all(p <= fwd_K)
    assert np.all(np.diff(c) > 0) and np.all(np.diff(p) < 0)


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        bsm.price(-1, K, T, R, SIG)
    with pytest.raises(ValueError):
        bsm.price(S, K, -0.1, R, SIG)
    with pytest.raises(ValueError):
        bsm.price(S, K, T, R, SIG, kind="straddle")
