"""optionslab: option pricing, Greeks, implied volatility and strategy payoffs.

Written from the maths up for Nifty-style European index options.

Modules
-------
bsm          Black-Scholes-Merton prices and analytic Greeks (with dividend yield)
binomial     Cox-Ross-Rubinstein trees, European and American, exercise boundary
montecarlo   GBM Monte Carlo with antithetic and control variates
implied_vol  Newton-Raphson implied vol with a Brent fallback
chain        Option-chain loading, smiles, quadratic smile fit, vol surface
strategies   Multi-leg strategies: payoff, mark-to-model P&L, breakevens, Greeks
plotting     Dark chart theme and the README charts
"""

from . import binomial, bsm, chain, implied_vol, montecarlo, strategies
from .binomial import american_put_boundary, crr_price
from .bsm import Greeks, greeks, price
from .chain import build_surface, fit_smile, load_chain
from .implied_vol import ImpliedVolError, implied_vol, implied_vol_chain
from .montecarlo import MCResult, mc_price
from .strategies import (
    DEFAULT_LOT_SIZE,
    Leg,
    Strategy,
    bull_call_spread,
    iron_condor,
    long_straddle,
    protective_put,
    short_strangle,
)

__version__ = "0.1.0"

__all__ = [
    "binomial", "bsm", "chain", "implied_vol", "montecarlo", "strategies",
    "price", "greeks", "Greeks",
    "crr_price", "american_put_boundary",
    "mc_price", "MCResult",
    "implied_vol", "implied_vol_chain", "ImpliedVolError",
    "load_chain", "fit_smile", "build_surface",
    "Leg", "Strategy", "DEFAULT_LOT_SIZE",
    "long_straddle", "short_strangle", "bull_call_spread", "iron_condor", "protective_put",
    "__version__",
]
