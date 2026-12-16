import numpy as np
import pytest

from optionslab import bsm
from optionslab.strategies import (
    DEFAULT_LOT_SIZE,
    Leg,
    Strategy,
    bull_call_spread,
    iron_condor,
    long_straddle,
    protective_put,
    short_strangle,
)

S0, R, SIG, Q = 24000.0, 0.065, 0.13, 0.012
T = 30 / 365


def priced(strat):
    return strat.with_model_premiums(S0, R, SIG, Q)


def test_long_straddle_at_strike_loses_premium():
    s = priced(long_straddle(24000, T, lot_size=1))
    c = bsm.price(S0, 24000, T, R, SIG, Q, "call")
    p = bsm.price(S0, 24000, T, R, SIG, Q, "put")
    assert s.payoff(24000) == pytest.approx(-(c + p))
    assert s.net_premium() == pytest.approx(c + p)
    prof = s.expiry_profile()
    assert prof.max_profit == np.inf
    assert prof.max_loss == pytest.approx(-(c + p))
    assert prof.breakevens == pytest.approx((24000 - (c + p), 24000 + (c + p)), abs=1e-6)


def test_lots_and_lot_size_scale_pnl():
    one = priced(long_straddle(24000, T, lots=1, lot_size=1))
    many = priced(long_straddle(24000, T, lots=3, lot_size=75))
    assert many.payoff(25000) == pytest.approx(225 * one.payoff(25000))
    assert long_straddle(24000, T).lot_size == DEFAULT_LOT_SIZE


def test_short_strangle_profile():
    s = priced(short_strangle(23500, 24500, T, lot_size=1))
    credit = -s.net_premium()
    assert credit > 0
    assert s.payoff(24000) == pytest.approx(credit)
    assert s.payoff(23000) == pytest.approx(credit - 500)
    prof = s.expiry_profile()
    assert prof.max_profit == pytest.approx(credit)
    assert prof.max_loss == -np.inf
    assert prof.breakevens == pytest.approx((23500 - credit, 24500 + credit), abs=1e-6)


def test_bull_call_spread_bounds():
    s = priced(bull_call_spread(24000, 24500, T, lot_size=1))
    debit = s.net_premium()
    prof = s.expiry_profile()
    assert prof.max_loss == pytest.approx(-debit)
    assert prof.max_profit == pytest.approx(500 - debit)
    assert prof.breakevens == pytest.approx((24000 + debit,), abs=1e-6)
    assert s.payoff(23000) == pytest.approx(-debit)
    assert s.payoff(26000) == pytest.approx(500 - debit)


def test_iron_condor_defined_risk():
    s = priced(iron_condor(23000, 23500, 24500, 25000, T, lot_size=1))
    credit = -s.net_premium()
    prof = s.expiry_profile()
    assert prof.max_profit == pytest.approx(credit)
    assert prof.max_loss == pytest.approx(credit - 500)
    assert len(prof.breakevens) == 2
    with pytest.raises(ValueError):
        iron_condor(23500, 23000, 24500, 25000, T)


def test_protective_put_floor():
    s = priced(protective_put(23500, T, lot_size=1))
    put_prem = s.legs[1].premium
    floor = (23500 - S0) - put_prem
    assert s.payoff(20000) == pytest.approx(floor)
    assert s.payoff(26000) == pytest.approx(26000 - S0 - put_prem)
    prof = s.expiry_profile()
    assert prof.max_loss == pytest.approx(floor)
    assert prof.max_profit == np.inf


def test_mark_to_model_matches_payoff_at_expiry_and_zero_at_entry():
    s = priced(iron_condor(23000, 23500, 24500, 25000, T, lot_size=1))
    spots = np.linspace(22000, 26000, 9)
    assert np.allclose(s.pnl(spots, t=T, r=R, sigma=SIG, q=Q), s.payoff(spots))
    assert s.pnl(S0, t=0.0, r=R, sigma=SIG, q=Q) == pytest.approx(0.0, abs=1e-9)


def test_position_greeks_straddle():
    s = priced(long_straddle(24000, T, lot_size=1))
    g = s.greeks(S0, 0.0, R, SIG, Q)
    single = bsm.greeks(S0, 24000, T, R, SIG, Q, "call")
    assert g["gamma"] == pytest.approx(2 * single.gamma)
    assert g["theta"] < 0 and g["vega"] > 0


def test_missing_premiums_and_bad_legs():
    with pytest.raises(ValueError):
        long_straddle(24000, T).payoff(24000)
    with pytest.raises(ValueError):
        Leg("call", "long", None, T)
    with pytest.raises(ValueError):
        Leg("future", "long", 100, T)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Strategy("mixed", (Leg.long_call(24000, T, premium=1), Leg.short_call(24000, 2 * T, premium=1))).payoff(1)
    s = long_straddle(24000, T, lot_size=1).with_premiums([400.0, 300.0])
    assert s.payoff(24000) == pytest.approx(-700.0)
