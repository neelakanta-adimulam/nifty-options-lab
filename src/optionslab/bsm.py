"""Black-Scholes-Merton prices and analytic Greeks with a continuous dividend yield.

Every function broadcasts over numpy arrays, so a whole chain or a spot grid
can be priced in one call. Inputs are:

``S``      spot price of the underlying
``K``      strike
``T``      time to expiry in years (calendar days / 365 by default)
``r``      continuously compounded risk-free rate (0.065 = 6.5%)
``sigma``  annualised volatility (0.13 = 13%)
``q``      continuous dividend yield of the index (0.012 = 1.2%)
``kind``   ``"call"`` or ``"put"`` (also ``"CE"``/``"PE"``), or an array of them

Units of the Greeks (the defaults follow how desks usually quote them):

* ``delta``  per 1 point move in spot
* ``gamma``  change in delta per 1 point move in spot
* ``vega``   per 1 volatility point (0.01) by default, or per 1.00 with ``unit="decimal"``
* ``theta``  per calendar day by default, or per year with ``unit="year"``
* ``rho``    per 1 percentage point of rate by default, or per 1.00 with ``unit="decimal"``

When ``T == 0`` or ``sigma == 0`` the option is priced at its discounted
forward intrinsic value and the Greeks take their limiting values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import ndtr

from ._common import (
    DAYS_PER_YEAR,
    FloatOrArray,
    as_float_arrays,
    check_market_inputs,
    parse_kind,
    to_output,
)

__all__ = [
    "Greeks",
    "price",
    "call_price",
    "put_price",
    "delta",
    "gamma",
    "vega",
    "theta",
    "rho",
    "greeks",
    "d1_d2",
    "parity_residual",
    "check_put_call_parity",
]

_INV_SQRT_2PI = 1.0 / np.sqrt(2.0 * np.pi)


def _pdf(x: np.ndarray) -> np.ndarray:
    return _INV_SQRT_2PI * np.exp(-0.5 * x * x)


def _cdf(x: np.ndarray) -> np.ndarray:
    return ndtr(x)


class _Setup:
    """Broadcast inputs plus the intermediate terms every formula needs."""

    __slots__ = ("S", "K", "T", "r", "q", "sigma", "is_call", "live", "sqrtT",
                 "d1", "d2", "dq", "dr", "itm_fwd")

    def __init__(self, S, K, T, r, sigma, q, kind):
        is_call = parse_kind(kind)
        S, K, T, r, sigma, q = as_float_arrays(S, K, T, r, sigma, q)
        S, K, T, r, sigma, q, is_call = np.broadcast_arrays(S, K, T, r, sigma, q, is_call)
        check_market_inputs(S, K, T, sigma)
        self.S, self.K, self.T, self.r, self.sigma, self.q = S, K, T, r, sigma, q
        self.is_call = is_call
        # "live" options have time value; the rest collapse to forward intrinsic.
        self.live = (T > 0) & (sigma > 0)
        T_safe = np.where(self.live, T, 1.0)
        sig_safe = np.where(self.live, sigma, 1.0)
        self.sqrtT = np.sqrt(T_safe)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.d1 = (np.log(S / K) + (r - q + 0.5 * sig_safe**2) * T_safe) / (sig_safe * self.sqrtT)
        self.d2 = self.d1 - sig_safe * self.sqrtT
        self.dq = np.exp(-q * T)
        self.dr = np.exp(-r * T)
        fwd_gap = S * self.dq - K * self.dr
        # +1 if the call is in the money on a discounted-forward basis, -1 for the put, 0 at the money.
        self.itm_fwd = np.sign(fwd_gap)


def d1_d2(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
          q: ArrayLike = 0.0) -> tuple[FloatOrArray, FloatOrArray]:
    """Return the ``d1`` and ``d2`` terms of the BSM formula (requires ``T > 0`` and ``sigma > 0``)."""
    s = _Setup(S, K, T, r, sigma, q, "call")
    if not np.all(s.live):
        raise ValueError("d1/d2 need T > 0 and sigma > 0")
    return to_output(s.d1), to_output(s.d2)


def price(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
          q: ArrayLike = 0.0, kind: ArrayLike = "call") -> FloatOrArray:
    """Black-Scholes-Merton price of a European call or put."""
    s = _Setup(S, K, T, r, sigma, q, kind)
    fwd_S = s.S * s.dq
    fwd_K = s.K * s.dr
    call_live = fwd_S * _cdf(s.d1) - fwd_K * _cdf(s.d2)
    put_live = fwd_K * _cdf(-s.d2) - fwd_S * _cdf(-s.d1)
    call_dead = np.maximum(fwd_S - fwd_K, 0.0)
    put_dead = np.maximum(fwd_K - fwd_S, 0.0)
    out = np.where(
        s.is_call,
        np.where(s.live, call_live, call_dead),
        np.where(s.live, put_live, put_dead),
    )
    return to_output(out)


def call_price(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
               q: ArrayLike = 0.0) -> FloatOrArray:
    """Shortcut for ``price(..., kind="call")``."""
    return price(S, K, T, r, sigma, q, "call")


def put_price(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
              q: ArrayLike = 0.0) -> FloatOrArray:
    """Shortcut for ``price(..., kind="put")``."""
    return price(S, K, T, r, sigma, q, "put")


def _delta(s: _Setup) -> np.ndarray:
    call_live = s.dq * _cdf(s.d1)
    put_live = s.dq * (_cdf(s.d1) - 1.0)
    # Limit at expiry / zero vol: a step function of moneyness (0.5 exactly at the money).
    step = 0.5 * (1.0 + s.itm_fwd)
    call_dead = s.dq * step
    put_dead = s.dq * (step - 1.0)
    return np.where(
        s.is_call,
        np.where(s.live, call_live, call_dead),
        np.where(s.live, put_live, put_dead),
    )


def _gamma(s: _Setup) -> np.ndarray:
    live = s.dq * _pdf(s.d1) / (s.S * s.sigma * s.sqrtT)
    return np.where(s.live, live, 0.0)


def _vega_decimal(s: _Setup) -> np.ndarray:
    live = s.S * s.dq * _pdf(s.d1) * s.sqrtT
    return np.where(s.live, live, 0.0)


def _theta_year(s: _Setup) -> np.ndarray:
    """dV/dt with calendar time moving forward (so usually negative for long options)."""
    decay = -s.S * s.dq * _pdf(s.d1) * s.sigma / (2.0 * s.sqrtT)
    call_live = decay - s.r * s.K * s.dr * _cdf(s.d2) + s.q * s.S * s.dq * _cdf(s.d1)
    put_live = decay + s.r * s.K * s.dr * _cdf(-s.d2) - s.q * s.S * s.dq * _cdf(-s.d1)
    # sigma == 0 with T > 0: value is max(S e^{-qT} - K e^{-rT}, 0), which still drifts in time.
    carry = s.q * s.S * s.dq - s.r * s.K * s.dr
    call_dead = np.where((s.T > 0) & (s.itm_fwd > 0), carry, 0.0)
    put_dead = np.where((s.T > 0) & (s.itm_fwd < 0), -carry, 0.0)
    return np.where(
        s.is_call,
        np.where(s.live, call_live, call_dead),
        np.where(s.live, put_live, put_dead),
    )


def _rho_decimal(s: _Setup) -> np.ndarray:
    call_live = s.K * s.T * s.dr * _cdf(s.d2)
    put_live = -s.K * s.T * s.dr * _cdf(-s.d2)
    call_dead = np.where(s.itm_fwd > 0, s.K * s.T * s.dr, 0.0)
    put_dead = np.where(s.itm_fwd < 0, -s.K * s.T * s.dr, 0.0)
    return np.where(
        s.is_call,
        np.where(s.live, call_live, call_dead),
        np.where(s.live, put_live, put_dead),
    )


def delta(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
          q: ArrayLike = 0.0, kind: ArrayLike = "call") -> FloatOrArray:
    """Delta: change in option value per 1 point move in spot."""
    return to_output(_delta(_Setup(S, K, T, r, sigma, q, kind)))


def gamma(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
          q: ArrayLike = 0.0, kind: ArrayLike = "call") -> FloatOrArray:
    """Gamma: change in delta per 1 point move in spot (same for calls and puts)."""
    return to_output(_gamma(_Setup(S, K, T, r, sigma, q, kind)))


def vega(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
         q: ArrayLike = 0.0, kind: ArrayLike = "call",
         unit: Literal["point", "decimal"] = "point") -> FloatOrArray:
    """Vega. ``unit="point"`` is per 1 vol point (0.01); ``unit="decimal"`` is per 1.00."""
    v = _vega_decimal(_Setup(S, K, T, r, sigma, q, kind))
    if unit == "point":
        v = v / 100.0
    elif unit != "decimal":
        raise ValueError("unit must be 'point' or 'decimal'")
    return to_output(v)


def theta(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
          q: ArrayLike = 0.0, kind: ArrayLike = "call",
          unit: Literal["day", "year"] = "day",
          days_per_year: float = DAYS_PER_YEAR) -> FloatOrArray:
    """Theta (time decay). ``unit="day"`` is per calendar day; ``unit="year"`` is per year."""
    t = _theta_year(_Setup(S, K, T, r, sigma, q, kind))
    if unit == "day":
        t = t / days_per_year
    elif unit != "year":
        raise ValueError("unit must be 'day' or 'year'")
    return to_output(t)


def rho(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
        q: ArrayLike = 0.0, kind: ArrayLike = "call",
        unit: Literal["point", "decimal"] = "point") -> FloatOrArray:
    """Rho. ``unit="point"`` is per 1 percentage point of rate; ``unit="decimal"`` is per 1.00."""
    v = _rho_decimal(_Setup(S, K, T, r, sigma, q, kind))
    if unit == "point":
        v = v / 100.0
    elif unit != "decimal":
        raise ValueError("unit must be 'point' or 'decimal'")
    return to_output(v)


@dataclass(frozen=True)
class Greeks:
    """All first-order Greeks (plus gamma) for one option or an array of options.

    Raw fields are in "per 1.00" / "per year" units. The ``*_point`` and
    ``theta_day`` properties give the usual desk units.
    """

    price: FloatOrArray
    delta: FloatOrArray
    gamma: FloatOrArray
    vega: FloatOrArray
    theta: FloatOrArray
    rho: FloatOrArray
    days_per_year: float = DAYS_PER_YEAR

    @property
    def vega_point(self) -> FloatOrArray:
        """Vega per 1 volatility point."""
        return self.vega / 100.0

    @property
    def theta_day(self) -> FloatOrArray:
        """Theta per calendar day."""
        return self.theta / self.days_per_year

    @property
    def rho_point(self) -> FloatOrArray:
        """Rho per 1 percentage point of rate."""
        return self.rho / 100.0

    def as_dict(self) -> dict[str, FloatOrArray]:
        """Desk-unit view, handy for printing or building a DataFrame."""
        return {
            "price": self.price,
            "delta": self.delta,
            "gamma": self.gamma,
            "vega_per_vol_pt": self.vega_point,
            "theta_per_day": self.theta_day,
            "rho_per_rate_pt": self.rho_point,
        }


def greeks(S: ArrayLike, K: ArrayLike, T: ArrayLike, r: ArrayLike, sigma: ArrayLike,
           q: ArrayLike = 0.0, kind: ArrayLike = "call",
           days_per_year: float = DAYS_PER_YEAR) -> Greeks:
    """Price and all Greeks in one pass (cheaper than calling each function)."""
    s = _Setup(S, K, T, r, sigma, q, kind)
    return Greeks(
        price=price(S, K, T, r, sigma, q, kind),
        delta=to_output(_delta(s)),
        gamma=to_output(_gamma(s)),
        vega=to_output(_vega_decimal(s)),
        theta=to_output(_theta_year(s)),
        rho=to_output(_rho_decimal(s)),
        days_per_year=days_per_year,
    )


def parity_residual(call: ArrayLike, put: ArrayLike, S: ArrayLike, K: ArrayLike, T: ArrayLike,
                    r: ArrayLike, q: ArrayLike = 0.0) -> FloatOrArray:
    """Put-call parity gap ``C - P - (S e^{-qT} - K e^{-rT})``.

    Zero for model prices. For market quotes, a gap larger than the bid/ask
    spread hints at stale quotes, a wrong rate/dividend, or early-exercise value.
    """
    call, put, S, K, T, r, q = as_float_arrays(call, put, S, K, T, r, q)
    return to_output(call - put - (S * np.exp(-q * T) - K * np.exp(-r * T)))


def check_put_call_parity(call: ArrayLike, put: ArrayLike, S: ArrayLike, K: ArrayLike,
                          T: ArrayLike, r: ArrayLike, q: ArrayLike = 0.0,
                          tol: float = 1e-8) -> bool:
    """True if every call/put pair satisfies parity within ``tol``."""
    gap = np.asarray(parity_residual(call, put, S, K, T, r, q))
    return bool(np.all(np.abs(gap) <= tol))
