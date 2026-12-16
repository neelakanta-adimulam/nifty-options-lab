"""Option chains: load a CSV, compute mids and implied vols, fit smiles, build a surface.

Expected CSV columns (one row per option)::

    strike, type, bid, ask, last, expiry, spot, r, q

``type`` is ``call``/``put`` or ``CE``/``PE``. ``expiry`` is a date. ``r`` and
``q`` are continuously compounded decimals. The valuation date comes from an
optional ``quote_date`` column or the ``valuation_date`` argument. Lines that
start with ``#`` are treated as comments.

Smiles use log-moneyness against the forward, ``k = ln(K / F)`` with
``F = S e^{(r - q) T}``, and only out-of-the-money quotes (puts below the
forward, calls above it), since those are the liquid side of a real chain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from os import PathLike
from typing import Sequence

import numpy as np
import pandas as pd

from ._common import DAYS_PER_YEAR, parse_kind
from .bsm import vega
from .implied_vol import implied_vol_chain

__all__ = [
    "REQUIRED_COLUMNS",
    "load_chain",
    "mid_price",
    "add_implied_vols",
    "smile",
    "SmileFit",
    "fit_smile",
    "VolSurface",
    "build_surface",
]

REQUIRED_COLUMNS: tuple[str, ...] = ("strike", "type", "bid", "ask", "last", "expiry", "spot", "r", "q")


def mid_price(bid: np.ndarray | pd.Series, ask: np.ndarray | pd.Series,
              last: np.ndarray | pd.Series | None = None) -> np.ndarray:
    """Mid of bid and ask; falls back to ``last`` when the quote is one-sided or crossed."""
    bid = np.asarray(bid, dtype=float)
    ask = np.asarray(ask, dtype=float)
    good = (bid > 0) & (ask > 0) & (ask >= bid)
    mid = np.where(good, 0.5 * (bid + ask), np.nan)
    if last is not None:
        last = np.asarray(last, dtype=float)
        mid = np.where(good, mid, np.where(last > 0, last, np.nan))
    return mid


def load_chain(source: str | PathLike[str] | pd.DataFrame, valuation_date: str | pd.Timestamp | None = None,
               days_per_year: float = DAYS_PER_YEAR) -> pd.DataFrame:
    """Read and tidy an option chain.

    Adds the columns ``kind`` ("call"/"put"), ``T`` (years), ``mid``,
    ``forward`` and ``k`` (log-moneyness ``ln(K/F)``).
    """
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source, comment="#")
    df.columns = [c.strip().lower() for c in df.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"option chain is missing columns: {missing}")

    df["expiry"] = pd.to_datetime(df["expiry"])
    if valuation_date is not None:
        val = pd.Series(pd.Timestamp(valuation_date), index=df.index)
    elif "quote_date" in df.columns:
        val = pd.to_datetime(df["quote_date"])
    else:
        raise ValueError("pass valuation_date or include a quote_date column")

    df["kind"] = np.where(parse_kind(df["type"].to_numpy()), "call", "put")
    df["T"] = (df["expiry"] - val).dt.days / days_per_year
    if (df["T"] <= 0).any():
        raise ValueError("every expiry must be after the valuation date")
    df["mid"] = mid_price(df["bid"], df["ask"], df["last"])
    df["forward"] = df["spot"] * np.exp((df["r"] - df["q"]) * df["T"])
    df["k"] = np.log(df["strike"] / df["forward"])
    return df.sort_values(["expiry", "strike", "kind"]).reset_index(drop=True)


def add_implied_vols(chain: pd.DataFrame, price_col: str = "mid") -> pd.DataFrame:
    """Return a copy with an ``iv`` column (``nan`` where no volatility fits the price)."""
    out = chain.copy()
    out["iv"] = implied_vol_chain(out[price_col].to_numpy(), out["spot"].to_numpy(),
                                  out["strike"].to_numpy(), out["T"].to_numpy(),
                                  out["r"].to_numpy(), out["q"].to_numpy(), out["kind"].to_numpy())
    return out


def smile(chain: pd.DataFrame, expiry: str | pd.Timestamp | None = None, otm_only: bool = True) -> pd.DataFrame:
    """Implied vols for one expiry, sorted by strike.

    With ``otm_only`` (default) puts are used below the forward and calls at
    or above it, so each strike appears once.
    """
    if "iv" not in chain.columns:
        chain = add_implied_vols(chain)
    expiries = sorted(chain["expiry"].unique())
    exp = pd.Timestamp(expiry) if expiry is not None else expiries[0]
    sub = chain[chain["expiry"] == exp]
    if sub.empty:
        raise ValueError(f"no options for expiry {exp.date()}")
    if otm_only:
        otm = np.where(sub["kind"] == "put", sub["strike"] < sub["forward"], sub["strike"] >= sub["forward"])
        sub = sub[otm]
    sub = sub.dropna(subset=["iv"])
    cols = ["expiry", "T", "strike", "kind", "spot", "r", "q", "forward", "k", "mid", "iv"]
    return sub[cols].sort_values("strike").reset_index(drop=True)


@dataclass(frozen=True)
class SmileFit:
    """Quadratic smile ``iv(k) = a + b k + c k^2`` in log-moneyness ``k = ln(K / F)``."""

    a: float
    b: float
    c: float
    rmse: float
    n: int
    T: float | None = None
    expiry: pd.Timestamp | None = None

    def __call__(self, k: np.ndarray | float) -> np.ndarray | float:
        return self.a + self.b * np.asarray(k) + self.c * np.square(k)

    @property
    def atm_vol(self) -> float:
        """Fitted volatility at the forward (k = 0)."""
        return self.a

    @property
    def skew(self) -> float:
        """Slope of the smile at the forward, d iv / d k."""
        return self.b


def fit_smile(k: Sequence[float] | np.ndarray, iv: Sequence[float] | np.ndarray,
              weights: Sequence[float] | np.ndarray | None = None,
              T: float | None = None, expiry: pd.Timestamp | None = None) -> SmileFit:
    """Least-squares quadratic fit of implied vol against log-moneyness.

    ``weights`` multiply the residuals (numpy ``polyfit`` convention), so vega
    or 1/spread are natural choices when quotes differ in quality.
    """
    k = np.asarray(k, dtype=float)
    iv = np.asarray(iv, dtype=float)
    mask = np.isfinite(k) & np.isfinite(iv)
    if mask.sum() < 3:
        raise ValueError("need at least 3 valid points to fit a quadratic smile")
    w = None if weights is None else np.asarray(weights, dtype=float)[mask]
    c, b, a = np.polyfit(k[mask], iv[mask], deg=2, w=w)
    resid = iv[mask] - (a + b * k[mask] + c * k[mask] ** 2)
    rmse = float(np.sqrt(np.mean(resid**2)))
    return SmileFit(a=float(a), b=float(b), c=float(c), rmse=rmse, n=int(mask.sum()), T=T,
                    expiry=expiry)


@dataclass
class VolSurface:
    """Smile fits for several expiries, joined by linear interpolation in total variance.

    Between two fitted expiries, total variance ``w = iv^2 T`` is interpolated
    linearly in ``T`` at fixed log-moneyness. That keeps the surface free of
    calendar arbitrage whenever the fitted total variances increase with T.
    Outside the first and last expiry the nearest smile is used (flat in vol).
    """

    fits: list[SmileFit]
    k_range: tuple[float, float]
    smiles: list[pd.DataFrame] = field(default_factory=list)

    @property
    def T(self) -> np.ndarray:
        return np.array([f.T for f in self.fits], dtype=float)

    @property
    def expiries(self) -> list[pd.Timestamp | None]:
        return [f.expiry for f in self.fits]

    def iv(self, k: np.ndarray | float, T: np.ndarray | float) -> np.ndarray:
        """Implied vol at log-moneyness ``k`` and time ``T`` (broadcasts)."""
        k, T = np.broadcast_arrays(np.asarray(k, float), np.asarray(T, float))
        Ts = self.T
        w_nodes = np.stack([f(k) ** 2 * t for f, t in zip(self.fits, Ts)])  # (n_exp, *shape)
        out = np.empty(k.shape)
        flat_T = T.ravel()
        flat_out = out.ravel()
        w_flat = w_nodes.reshape(len(Ts), -1)
        for i, t in enumerate(flat_T):
            if t <= Ts[0]:
                flat_out[i] = np.sqrt(w_flat[0, i] / Ts[0])
            elif t >= Ts[-1]:
                flat_out[i] = np.sqrt(w_flat[-1, i] / Ts[-1])
            else:
                j = int(np.searchsorted(Ts, t)) - 1
                lam = (t - Ts[j]) / (Ts[j + 1] - Ts[j])
                w = (1 - lam) * w_flat[j, i] + lam * w_flat[j + 1, i]
                flat_out[i] = np.sqrt(w / t)
        return flat_out.reshape(k.shape)

    def grid(self, n_k: int = 61, n_T: int = 60) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(k_grid, T_grid, iv_matrix)`` with rows over T and columns over k."""
        kg = np.linspace(*self.k_range, n_k)
        tg = np.linspace(self.T.min(), self.T.max(), n_T)
        K, TT = np.meshgrid(kg, tg)
        return kg, tg, self.iv(K, TT)


def build_surface(chain: pd.DataFrame, weights: str | None = None) -> VolSurface:
    """Fit a smile per expiry and wrap them in a :class:`VolSurface`.

    ``k_range`` is the log-moneyness range quoted in *every* expiry, so the
    surface never extrapolates a quadratic past the data on its grid.
    ``weights="vega"`` weights each squared residual by the quote's BSM vega,
    so near-the-money quotes (the most informative) count more.
    """
    if "iv" not in chain.columns:
        chain = add_implied_vols(chain)
    fits: list[SmileFit] = []
    smiles: list[pd.DataFrame] = []
    lo, hi = -np.inf, np.inf
    for exp in sorted(chain["expiry"].unique()):
        sm = smile(chain, exp)
        w = None
        if weights == "vega":
            w = np.sqrt(np.asarray(vega(sm["spot"], sm["strike"], sm["T"], sm["r"], sm["iv"], sm["q"])))
        elif weights is not None:
            raise ValueError("weights must be None or 'vega'")
        T = float(sm["T"].iloc[0])
        fits.append(fit_smile(sm["k"], sm["iv"], weights=w, T=T, expiry=pd.Timestamp(exp)))
        smiles.append(sm)
        lo, hi = max(lo, float(sm["k"].min())), min(hi, float(sm["k"].max()))
    if len(fits) < 1:
        raise ValueError("chain has no expiries with usable quotes")
    return VolSurface(fits=fits, k_range=(lo, hi), smiles=smiles)
