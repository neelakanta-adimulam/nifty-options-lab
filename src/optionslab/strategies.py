"""Multi-leg option strategies: payoff at expiry, mark-to-model P&L, breakevens, Greeks.

A :class:`Strategy` is a list of :class:`Leg` objects plus a lot count and a
lot size. Every P&L number is in currency (rupees for Nifty) for the whole
position: ``per-unit P&L x quantity x lots x lot_size``.

Lot size
--------
Exchange lot sizes change from time to time (NSE has revised the Nifty lot
several times). ``DEFAULT_LOT_SIZE`` is only a placeholder. Set ``lot_size``
to the current contract specification from the exchange before trusting any
rupee figure.

Modelling notes
---------------
* Option legs are valued with Black-Scholes-Merton (European exercise, which
  matches NSE index options).
* An ``underlying`` leg is a cash position: its P&L is ``S - entry``. Carry,
  dividends and futures basis are ignored.
* Max profit/loss and breakevens are found numerically on a fine spot grid,
  with slope checks at the edges to detect unlimited profit or loss.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal, Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import brentq

from . import bsm

__all__ = [
    "DEFAULT_LOT_SIZE",
    "Leg",
    "Strategy",
    "ExpiryProfile",
    "long_straddle",
    "short_strangle",
    "bull_call_spread",
    "iron_condor",
    "protective_put",
]

#: Placeholder index lot size. Check the exchange's current contract specs and pass your own.
DEFAULT_LOT_SIZE = 65

Instrument = Literal["call", "put", "underlying"]
Side = Literal["long", "short"]


@dataclass(frozen=True)
class Leg:
    """One leg of a strategy.

    ``T`` is time to expiry in years at entry (ignored for the underlying).
    ``quantity`` is units per lot, so ratio spreads use 2, 3, ...
    ``premium`` is the entry price per unit: the option premium, or the entry
    spot for an underlying leg. Leave it ``None`` and call
    :meth:`Strategy.with_model_premiums` to fill it from BSM.
    """

    instrument: Instrument
    side: Side
    strike: float | None = None
    T: float | None = None
    quantity: float = 1.0
    premium: float | None = None

    def __post_init__(self) -> None:
        if self.instrument not in ("call", "put", "underlying"):
            raise ValueError("instrument must be 'call', 'put' or 'underlying'")
        if self.side not in ("long", "short"):
            raise ValueError("side must be 'long' or 'short'")
        if self.instrument != "underlying":
            if self.strike is None or self.strike <= 0:
                raise ValueError("option legs need a positive strike")
            if self.T is None or self.T < 0:
                raise ValueError("option legs need T >= 0 (years)")
        if self.quantity <= 0:
            raise ValueError("quantity must be positive; use side='short' for short legs")

    @property
    def sign(self) -> float:
        return 1.0 if self.side == "long" else -1.0

    @property
    def is_option(self) -> bool:
        return self.instrument != "underlying"

    def value(self, S: ArrayLike, t: float = 0.0, r: float = 0.0, sigma: float = 0.2,
              q: float = 0.0) -> np.ndarray:
        """Model value per unit (unsigned) ``t`` years after entry."""
        S = np.asarray(S, dtype=float)
        if not self.is_option:
            return S.copy()
        assert self.strike is not None and self.T is not None
        tau = max(self.T - t, 0.0)
        return np.asarray(bsm.price(S, self.strike, tau, r, sigma, q, self.instrument), dtype=float)

    def intrinsic(self, S: ArrayLike) -> np.ndarray:
        """Value per unit at the leg's expiry (unsigned)."""
        S = np.asarray(S, dtype=float)
        if self.instrument == "call":
            return np.maximum(S - self.strike, 0.0)
        if self.instrument == "put":
            return np.maximum(self.strike - S, 0.0)
        return S.copy()

    # Small constructors so strategies read like a trade ticket.
    @classmethod
    def long_call(cls, K: float, T: float, quantity: float = 1.0, premium: float | None = None) -> "Leg":
        return cls("call", "long", K, T, quantity, premium)

    @classmethod
    def short_call(cls, K: float, T: float, quantity: float = 1.0, premium: float | None = None) -> "Leg":
        return cls("call", "short", K, T, quantity, premium)

    @classmethod
    def long_put(cls, K: float, T: float, quantity: float = 1.0, premium: float | None = None) -> "Leg":
        return cls("put", "long", K, T, quantity, premium)

    @classmethod
    def short_put(cls, K: float, T: float, quantity: float = 1.0, premium: float | None = None) -> "Leg":
        return cls("put", "short", K, T, quantity, premium)

    @classmethod
    def long_underlying(cls, quantity: float = 1.0, entry: float | None = None) -> "Leg":
        return cls("underlying", "long", None, None, quantity, entry)

    @classmethod
    def short_underlying(cls, quantity: float = 1.0, entry: float | None = None) -> "Leg":
        return cls("underlying", "short", None, None, quantity, entry)


@dataclass(frozen=True)
class ExpiryProfile:
    """Expiry P&L summary. ``max_loss`` is a P&L (so negative); infinities mean unlimited."""

    breakevens: tuple[float, ...]
    max_profit: float
    max_loss: float
    net_premium: float


def _per_leg(values: float | Sequence[float], n: int, name: str) -> list[float]:
    if np.ndim(values) == 0:
        return [float(values)] * n  # type: ignore[arg-type]
    vals = [float(v) for v in values]  # type: ignore[union-attr]
    if len(vals) != n:
        raise ValueError(f"{name} needs one value per leg ({n})")
    return vals


@dataclass(frozen=True)
class Strategy:
    """A named collection of legs traded ``lots`` times with ``lot_size`` units per lot."""

    name: str
    legs: tuple[Leg, ...]
    lots: float = 1
    lot_size: float = DEFAULT_LOT_SIZE

    def __post_init__(self) -> None:
        if not self.legs:
            raise ValueError("a strategy needs at least one leg")
        if self.lots <= 0 or self.lot_size <= 0:
            raise ValueError("lots and lot_size must be positive")
        object.__setattr__(self, "legs", tuple(self.legs))

    # ------------------------------------------------------------------ setup
    @property
    def multiplier(self) -> float:
        """Units per 1.0 of quantity: ``lots * lot_size``."""
        return float(self.lots * self.lot_size)

    @property
    def strikes(self) -> list[float]:
        return sorted({float(leg.strike) for leg in self.legs if leg.strike is not None})

    @property
    def expiry_T(self) -> float:
        """Common time to expiry of the option legs (years at entry)."""
        Ts = {leg.T for leg in self.legs if leg.is_option}
        if not Ts:
            return 0.0
        if len(Ts) > 1:
            raise ValueError("legs expire on different dates; use pnl(S, t=...) instead")
        return float(Ts.pop())  # type: ignore[arg-type]

    def with_model_premiums(self, S: float, r: float, sigma: float | Sequence[float],
                            q: float = 0.0) -> "Strategy":
        """Copy with missing premiums filled from BSM at spot ``S`` (entry spot for underlying legs)."""
        sigs = _per_leg(sigma, len(self.legs), "sigma")
        legs = []
        for leg, sig in zip(self.legs, sigs):
            if leg.premium is None:
                prem = float(leg.value(S, 0.0, r, sig, q))
                leg = replace(leg, premium=prem)
            legs.append(leg)
        return replace(self, legs=tuple(legs))

    def with_premiums(self, premiums: Sequence[float]) -> "Strategy":
        """Copy with explicit entry prices, one per leg (e.g. traded prices)."""
        prem = _per_leg(premiums, len(self.legs), "premiums")
        return replace(self, legs=tuple(replace(leg, premium=p) for leg, p in zip(self.legs, prem)))

    def _require_premiums(self) -> None:
        if any(leg.premium is None for leg in self.legs):
            raise ValueError("some legs have no premium; call with_model_premiums() or with_premiums()")

    # --------------------------------------------------------------- numbers
    def net_premium(self) -> float:
        """Cash paid at entry for the whole position (positive = debit, negative = credit)."""
        self._require_premiums()
        per_unit = sum(leg.sign * leg.quantity * float(leg.premium) for leg in self.legs)  # type: ignore[arg-type]
        return per_unit * self.multiplier

    def payoff(self, S_T: ArrayLike) -> np.ndarray | float:
        """P&L at expiry, premiums included, for spot ``S_T`` at expiry."""
        self._require_premiums()
        _ = self.expiry_T  # validates a common expiry
        S_T = np.asarray(S_T, dtype=float)
        total = np.zeros_like(S_T)
        for leg in self.legs:
            total = total + leg.sign * leg.quantity * (leg.intrinsic(S_T) - float(leg.premium))  # type: ignore[arg-type]
        out = total * self.multiplier
        return float(out) if out.ndim == 0 else out

    def pnl(self, S: ArrayLike, t: float = 0.0, r: float = 0.0, sigma: float | Sequence[float] = 0.2,
            q: float = 0.0) -> np.ndarray | float:
        """Mark-to-model P&L ``t`` years after entry, valuing options with BSM.

        At ``t`` equal to the expiry this matches :meth:`payoff`. ``sigma`` can
        be one number or one per leg (to reflect a smile).
        """
        self._require_premiums()
        sigs = _per_leg(sigma, len(self.legs), "sigma")
        S = np.asarray(S, dtype=float)
        total = np.zeros_like(S)
        for leg, sig in zip(self.legs, sigs):
            total = total + leg.sign * leg.quantity * (leg.value(S, t, r, sig, q) - float(leg.premium))  # type: ignore[arg-type]
        out = total * self.multiplier
        return float(out) if out.ndim == 0 else out

    def greeks(self, S: ArrayLike, t: float = 0.0, r: float = 0.0, sigma: float | Sequence[float] = 0.2,
               q: float = 0.0) -> dict[str, np.ndarray | float]:
        """Position Greeks in currency terms (desk units: vega per vol point, theta per day)."""
        sigs = _per_leg(sigma, len(self.legs), "sigma")
        S = np.asarray(S, dtype=float)
        keys = ("delta", "gamma", "vega", "theta", "rho")
        tot = {k: np.zeros_like(S) for k in keys}
        for leg, sig in zip(self.legs, sigs):
            w = leg.sign * leg.quantity * self.multiplier
            if not leg.is_option:
                tot["delta"] = tot["delta"] + w
                continue
            assert leg.strike is not None and leg.T is not None
            g = bsm.greeks(S, leg.strike, max(leg.T - t, 0.0), r, sig, q, leg.instrument)
            tot["delta"] = tot["delta"] + w * np.asarray(g.delta)
            tot["gamma"] = tot["gamma"] + w * np.asarray(g.gamma)
            tot["vega"] = tot["vega"] + w * np.asarray(g.vega_point)
            tot["theta"] = tot["theta"] + w * np.asarray(g.theta_day)
            tot["rho"] = tot["rho"] + w * np.asarray(g.rho_point)
        return {k: (float(v) if np.ndim(v) == 0 else v) for k, v in tot.items()}

    # -------------------------------------------------------- expiry profile
    def _grid(self, n: int = 20_001) -> np.ndarray:
        top = 3.0 * max(self.strikes or [max(float(leg.premium or 1.0) for leg in self.legs)])
        grid = np.linspace(0.0, top, n)
        return np.unique(np.concatenate([grid, np.asarray(self.strikes, float)]))

    def breakevens(self) -> list[float]:
        """Spots at expiry where P&L crosses zero, found by bracketing and Brent's method."""
        grid = self._grid()
        vals = np.asarray(self.payoff(grid))
        f = lambda s: float(self.payoff(s))  # noqa: E731
        found: list[float] = []
        # Strict sign changes between neighbouring grid points: refine with Brent.
        for i in np.flatnonzero(vals[:-1] * vals[1:] < 0):
            found.append(float(brentq(f, grid[i], grid[i + 1], xtol=1e-9)))
        # Grid points that land exactly on zero, where the sign changes across them.
        for i in np.flatnonzero(vals == 0.0):
            left = vals[i - 1] if i > 0 else 0.0
            right = vals[i + 1] if i + 1 < len(vals) else 0.0
            if left * right < 0:
                found.append(float(grid[i]))
        return sorted(found)

    def expiry_profile(self) -> ExpiryProfile:
        """Max profit, max loss (as a negative P&L) and breakevens at expiry."""
        grid = self._grid()
        vals = np.asarray(self.payoff(grid))
        top = grid[-1]
        slope_right = (float(self.payoff(2 * top)) - float(self.payoff(top))) / top
        tol = 1e-9 * self.multiplier
        max_profit = float(vals.max())
        max_loss = float(vals.min())
        if slope_right > tol:
            max_profit = float("inf")
        elif slope_right < -tol:
            max_loss = float("-inf")
        return ExpiryProfile(breakevens=tuple(self.breakevens()), max_profit=max_profit,
                             max_loss=max_loss, net_premium=self.net_premium())

    def describe(self) -> str:
        """Readable one-block summary of the legs and the expiry profile."""
        lines = [f"{self.name}  ({self.lots:g} lot(s) x {self.lot_size:g})"]
        for leg in self.legs:
            what = leg.instrument if leg.strike is None else f"{leg.instrument} {leg.strike:,.0f}"
            prem = "" if leg.premium is None else f" @ {leg.premium:,.2f}"
            lines.append(f"  {leg.side:<5} {leg.quantity:g} x {what}{prem}")
        if all(leg.premium is not None for leg in self.legs):
            p = self.expiry_profile()
            fmt = lambda v: "unlimited" if np.isinf(v) else f"{v:,.0f}"  # noqa: E731
            lines.append(f"  net premium : {p.net_premium:,.0f} ({'debit' if p.net_premium > 0 else 'credit'})")
            lines.append(f"  max profit  : {fmt(p.max_profit)}")
            lines.append(f"  max loss    : {fmt(p.max_loss)}")
            lines.append("  breakevens  : " + ", ".join(f"{b:,.1f}" for b in p.breakevens))
        return "\n".join(lines)


# ---------------------------------------------------------------- built-ins
def long_straddle(K: float, T: float, lots: float = 1, lot_size: float = DEFAULT_LOT_SIZE) -> Strategy:
    """Long call + long put at the same strike: long volatility, pays for big moves either way."""
    return Strategy("Long straddle", (Leg.long_call(K, T), Leg.long_put(K, T)), lots, lot_size)


def short_strangle(K_put: float, K_call: float, T: float, lots: float = 1,
                   lot_size: float = DEFAULT_LOT_SIZE) -> Strategy:
    """Short OTM put + short OTM call: collects premium, loses on big moves (unlimited on the upside)."""
    if not K_put < K_call:
        raise ValueError("short strangle needs K_put < K_call")
    return Strategy("Short strangle", (Leg.short_put(K_put, T), Leg.short_call(K_call, T)), lots, lot_size)


def bull_call_spread(K_low: float, K_high: float, T: float, lots: float = 1,
                     lot_size: float = DEFAULT_LOT_SIZE) -> Strategy:
    """Long lower-strike call, short higher-strike call: capped upside, capped cost."""
    if not K_low < K_high:
        raise ValueError("bull call spread needs K_low < K_high")
    return Strategy("Bull call spread", (Leg.long_call(K_low, T), Leg.short_call(K_high, T)), lots, lot_size)


def iron_condor(K_put_long: float, K_put_short: float, K_call_short: float, K_call_long: float,
                T: float, lots: float = 1, lot_size: float = DEFAULT_LOT_SIZE) -> Strategy:
    """Short strangle with long wings: a defined-risk bet that spot stays in a range."""
    if not K_put_long < K_put_short < K_call_short < K_call_long:
        raise ValueError("iron condor needs K_put_long < K_put_short < K_call_short < K_call_long")
    legs = (
        Leg.long_put(K_put_long, T),
        Leg.short_put(K_put_short, T),
        Leg.short_call(K_call_short, T),
        Leg.long_call(K_call_long, T),
    )
    return Strategy("Iron condor", legs, lots, lot_size)


def protective_put(K: float, T: float, lots: float = 1, lot_size: float = DEFAULT_LOT_SIZE) -> Strategy:
    """Long underlying + long put: keeps the upside, floors the loss near the strike."""
    return Strategy("Protective put", (Leg.long_underlying(), Leg.long_put(K, T)), lots, lot_size)
