"""Generator for the ILLUSTRATIVE option chain shipped in ``data/sample/``.

Nothing here is market data. The chain is built from a known volatility
smile so tests can check that the implied-vol solver and smile fit recover
it. Prices are BSM prices on that smile, rounded to a 0.05 tick, with a
small symmetric bid/ask spread and a slightly noisy "last" price.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import bsm
from ._common import DAYS_PER_YEAR

__all__ = ["TrueSmile", "TRUE_SMILES", "SAMPLE_SPOT", "SAMPLE_RATE", "SAMPLE_DIV_YIELD",
           "SAMPLE_QUOTE_DATE", "make_illustrative_chain"]

SAMPLE_SPOT = 24_035.40
SAMPLE_RATE = 0.065
SAMPLE_DIV_YIELD = 0.012
SAMPLE_QUOTE_DATE = "2026-12-16"
TICK = 0.05


@dataclass(frozen=True)
class TrueSmile:
    """Quadratic smile ``iv(k) = atm + skew * k + curv * k^2`` with ``k = ln(K / F)``."""

    expiry: str
    atm: float
    skew: float
    curv: float
    strike_lo: float
    strike_hi: float
    strike_step: float

    def iv(self, k: np.ndarray | float) -> np.ndarray | float:
        return self.atm + self.skew * k + self.curv * np.square(k)


#: The smiles the sample chain is generated from (one per expiry).
TRUE_SMILES: tuple[TrueSmile, ...] = (
    TrueSmile("2026-12-29", atm=0.125, skew=-0.55, curv=2.8,
              strike_lo=22_800, strike_hi=25_200, strike_step=50),
    TrueSmile("2027-02-23", atm=0.135, skew=-0.35, curv=1.2,
              strike_lo=21_600, strike_hi=26_400, strike_step=100),
    TrueSmile("2027-03-30", atm=0.140, skew=-0.28, curv=0.8,
              strike_lo=21_000, strike_hi=27_000, strike_step=100),
)


def _to_tick(x: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(x) / TICK) * TICK


def make_illustrative_chain(seed: int = 7, min_price: float = 0.5) -> pd.DataFrame:
    """Build the simulated chain as a DataFrame (calls and puts, three expiries)."""
    rng = np.random.default_rng(seed)
    quote = pd.Timestamp(SAMPLE_QUOTE_DATE)
    rows: list[pd.DataFrame] = []
    for sm in TRUE_SMILES:
        T = (pd.Timestamp(sm.expiry) - quote).days / DAYS_PER_YEAR
        strikes = np.arange(sm.strike_lo, sm.strike_hi + sm.strike_step / 2, sm.strike_step)
        fwd = SAMPLE_SPOT * np.exp((SAMPLE_RATE - SAMPLE_DIV_YIELD) * T)
        k = np.log(strikes / fwd)
        vols = sm.iv(k)
        for kind in ("call", "put"):
            theo = np.asarray(bsm.price(SAMPLE_SPOT, strikes, T, SAMPLE_RATE, vols,
                                        SAMPLE_DIV_YIELD, kind))
            keep = theo >= min_price
            mid = _to_tick(theo[keep])
            half = np.maximum(TICK, _to_tick(0.003 * mid + 0.05))
            bid = np.maximum(mid - half, TICK)
            ask = mid + (mid - bid)  # keep the quote symmetric around mid
            last = np.maximum(_to_tick(mid * (1 + rng.normal(0, 0.01, mid.size))), TICK)
            rows.append(pd.DataFrame({
                "quote_date": SAMPLE_QUOTE_DATE,
                "expiry": sm.expiry,
                "strike": strikes[keep].astype(int),
                "type": "CE" if kind == "call" else "PE",
                "bid": np.round(bid, 2),
                "ask": np.round(ask, 2),
                "last": np.round(last, 2),
                "spot": SAMPLE_SPOT,
                "r": SAMPLE_RATE,
                "q": SAMPLE_DIV_YIELD,
            }))
    out = pd.concat(rows, ignore_index=True)
    return out.sort_values(["expiry", "strike", "type"]).reset_index(drop=True)
