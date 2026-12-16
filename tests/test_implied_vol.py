import numpy as np
import pytest

from optionslab import bsm
from optionslab.implied_vol import ImpliedVolError, implied_vol, implied_vol_chain, price_bounds

SPOT, R, Q = 24000.0, 0.065, 0.012


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("days", [3, 30, 180])
def test_round_trip_on_grid(kind, days):
    T = days / 365
    for K in np.linspace(21000, 27000, 13):
        for vol in (0.06, 0.12, 0.25, 0.6):
            p = bsm.price(SPOT, K, T, R, vol, Q, kind)
            lo, hi = price_bounds(SPOT, K, T, R, Q, kind)
            # Skip prices too close to the bounds to carry information in float64.
            if p - lo < 1e-6 * SPOT or hi - p < 1e-6 * SPOT:
                continue
            assert implied_vol(p, SPOT, K, T, R, Q, kind) == pytest.approx(vol, abs=1e-6)


def test_chain_helper_vectorised_with_nans():
    K = np.array([23000.0, 24000.0, 25000.0, 24000.0])
    kinds = np.array(["put", "call", "call", "call"])
    true = np.array([0.15, 0.13, 0.11, 0.13])
    prices = np.asarray(bsm.price(SPOT, K, 30 / 365, R, true, Q, kinds))
    prices[3] = 0.01  # cheaper than any vol in the search range allows -> NaN
    out = implied_vol_chain(prices, SPOT, K, 30 / 365, R, Q, kinds)
    assert np.allclose(out[:3], true[:3], atol=1e-6)
    assert np.isnan(out[3])


def test_below_intrinsic_raises_clear_error():
    K, T = 23000.0, 30 / 365
    lo, _ = price_bounds(SPOT, K, T, R, Q, "call")
    with pytest.raises(ImpliedVolError, match="lower bound"):
        implied_vol(lo - 5.0, SPOT, K, T, R, Q, "call")
    with pytest.raises(ImpliedVolError, match="upper bound"):
        implied_vol(SPOT, SPOT, K, T, R, Q, "call")
    with pytest.raises(ImpliedVolError):
        implied_vol(100.0, SPOT, K, 0.0, R, Q, "call")


def test_deep_otm_uses_fallback_and_still_solves():
    K, T, vol = 30000.0, 20 / 365, 0.45
    p = bsm.price(SPOT, K, T, R, vol, Q, "call")
    assert implied_vol(p, SPOT, K, T, R, Q, "call") == pytest.approx(vol, abs=1e-5)
