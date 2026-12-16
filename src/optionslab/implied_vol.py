"""Implied volatility: invert the BSM price for sigma.

The solver runs Newton-Raphson on vega (fast, usually 3-6 iterations) and
falls back to Brent's method on a bracket when Newton misbehaves, which
happens for deep in- or out-of-the-money options where vega is tiny.

Before solving, the price is checked against the no-arbitrage bounds of a
European option with dividend yield ``q``:

* call: ``max(S e^{-qT} - K e^{-rT}, 0) < C < S e^{-qT}``
* put:  ``max(K e^{-rT} - S e^{-qT}, 0) < P < K e^{-rT}``

A price on or outside those bounds has no implied volatility.
:func:`implied_vol` raises :class:`ImpliedVolError` in that case, and
:func:`implied_vol_chain` returns ``nan`` for that row.
"""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq

from . import bsm
from ._common import as_float_arrays, parse_kind

__all__ = ["ImpliedVolError", "implied_vol", "implied_vol_chain", "price_bounds"]

#: Default search range for sigma (0.1% to 500% annualised).
SIGMA_MIN = 1e-3
SIGMA_MAX = 5.0


class ImpliedVolError(ValueError):
    """Raised when no volatility in the search range reproduces the price."""


def price_bounds(S: float, K: float, T: float, r: float, q: float = 0.0,
                 kind: str = "call") -> tuple[float, float]:
    """No-arbitrage (lower, upper) bounds for a European option price."""
    fwd_S = S * math.exp(-q * T)
    fwd_K = K * math.exp(-r * T)
    if bool(parse_kind(kind)):
        return max(fwd_S - fwd_K, 0.0), fwd_S
    return max(fwd_K - fwd_S, 0.0), fwd_K


def _initial_guess(target: float, S: float, K: float, T: float, r: float, q: float) -> float:
    """Start point: Brenner-Subrahmanyam near the money, moneyness-based further out."""
    fwd = S * math.exp((r - q) * T)
    atm_guess = math.sqrt(2.0 * math.pi / T) * target / (S * math.exp(-q * T))
    otm_guess = math.sqrt(2.0 * abs(math.log(fwd / K)) / T)
    return min(max(atm_guess, otm_guess, 0.05), 2.0)


def implied_vol(price: float, S: float, K: float, T: float, r: float, q: float = 0.0,
                kind: str = "call", tol: float = 1e-10, max_iter: int = 50,
                sigma_min: float = SIGMA_MIN, sigma_max: float = SIGMA_MAX) -> float:
    """Implied volatility of a single European option price.

    Raises :class:`ImpliedVolError` if the price breaks the no-arbitrage bounds
    (for example a quote below intrinsic value) or needs a volatility outside
    ``[sigma_min, sigma_max]``.
    """
    price, S, K, T, r, q = (float(x) for x in (price, S, K, T, r, q))
    if T <= 0:
        raise ImpliedVolError("time to expiry must be positive to imply a volatility")
    if not math.isfinite(price):
        raise ImpliedVolError("price must be finite")
    lo_b, hi_b = price_bounds(S, K, T, r, q, kind)
    if price <= lo_b:
        raise ImpliedVolError(
            f"price {price:.4f} is at or below the no-arbitrage lower bound {lo_b:.4f} "
            "(intrinsic value on a discounted-forward basis)"
        )
    if price >= hi_b:
        raise ImpliedVolError(f"price {price:.4f} is at or above the upper bound {hi_b:.4f}")

    def f(sig: float) -> float:
        return float(bsm.price(S, K, T, r, sig, q, kind)) - price

    # Newton-Raphson on vega.
    sig = _initial_guess(price, S, K, T, r, q)
    for _ in range(max_iter):
        diff = f(sig)
        if abs(diff) < tol * max(1.0, price):
            return sig
        v = float(bsm.vega(S, K, T, r, sig, q, kind, unit="decimal"))
        if v < 1e-12:
            break
        step = diff / v
        new_sig = sig - step
        if not (sigma_min < new_sig < sigma_max):
            break
        if abs(new_sig - sig) < 1e-14:
            return new_sig
        sig = new_sig

    # Brent fallback on the full bracket.
    f_lo, f_hi = f(sigma_min), f(sigma_max)
    if f_lo > 0:
        raise ImpliedVolError(f"price implies a volatility below {sigma_min:.4f}")
    if f_hi < 0:
        raise ImpliedVolError(f"price implies a volatility above {sigma_max:.2f}")
    return float(brentq(f, sigma_min, sigma_max, xtol=1e-12, rtol=1e-12, maxiter=200))


def implied_vol_chain(prices: ArrayLike, S: ArrayLike, K: ArrayLike, T: ArrayLike,
                      r: ArrayLike, q: ArrayLike = 0.0, kind: ArrayLike = "call",
                      **kwargs: float) -> np.ndarray:
    """Implied vols for many options at once; rows with no solution come back as ``nan``.

    All inputs broadcast together, so a single spot/rate can be passed with
    arrays of strikes and prices.
    """
    is_call = parse_kind(kind)
    prices, S, K, T, r, q = as_float_arrays(prices, S, K, T, r, q)
    prices, S, K, T, r, q, is_call = np.broadcast_arrays(prices, S, K, T, r, q, is_call)
    out = np.full(prices.shape, np.nan)
    for idx in np.ndindex(prices.shape):
        try:
            out[idx] = implied_vol(prices[idx], S[idx], K[idx], T[idx], r[idx], q[idx],
                                   "call" if is_call[idx] else "put", **kwargs)
        except ImpliedVolError:
            pass
    return out
