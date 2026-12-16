"""Command line: ``optionslab price ...`` and ``optionslab iv ...``.

Examples::

    optionslab price --spot 24000 --strike 24000 --days 30 --vol 0.13 --rate 0.065 --div 0.012
    optionslab iv --premium 352.5 --spot 24000 --strike 24000 --days 30 --rate 0.065 --type put
"""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from . import bsm
from ._common import DAYS_PER_YEAR
from .binomial import crr_price
from .implied_vol import ImpliedVolError, implied_vol
from .montecarlo import mc_price


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--spot", type=float, required=True, help="underlying price")
    p.add_argument("--strike", type=float, required=True)
    p.add_argument("--days", type=float, required=True, help="calendar days to expiry")
    p.add_argument("--rate", type=float, default=0.065, help="risk-free rate, decimal (default 0.065)")
    p.add_argument("--div", type=float, default=0.0, help="dividend yield, decimal (default 0)")
    p.add_argument("--type", default="call", choices=["call", "put"])


def _cmd_price(a: argparse.Namespace) -> int:
    T = a.days / DAYS_PER_YEAR
    g = bsm.greeks(a.spot, a.strike, T, a.rate, a.vol, a.div, a.type)
    am = crr_price(a.spot, a.strike, T, a.rate, a.vol, a.div, a.type, american=True, steps=500)
    mc = mc_price(a.spot, a.strike, T, a.rate, a.vol, a.div, a.type, n_paths=200_000,
                  control_variate=True, seed=1)
    print(f"{a.type} K={a.strike:,.2f}  S={a.spot:,.2f}  {a.days:g}d  vol={a.vol:.2%}  r={a.rate:.2%}  q={a.div:.2%}")
    print(f"  BSM price        {g.price:12.4f}")
    print(f"  delta            {g.delta:12.4f}")
    print(f"  gamma            {g.gamma:12.6f}")
    print(f"  vega / vol pt    {g.vega_point:12.4f}")
    print(f"  theta / day      {g.theta_day:12.4f}")
    print(f"  rho / rate pt    {g.rho_point:12.4f}")
    print(f"  CRR American     {am:12.4f}   (500 steps)")
    print(f"  Monte Carlo      {mc.price:12.4f}   (+/- {mc.std_error:.4f} s.e.)")
    return 0


def _cmd_iv(a: argparse.Namespace) -> int:
    T = a.days / DAYS_PER_YEAR
    try:
        vol = implied_vol(a.premium, a.spot, a.strike, T, a.rate, a.div, a.type)
    except ImpliedVolError as exc:
        print(f"no implied vol: {exc}", file=sys.stderr)
        return 1
    print(f"implied vol {vol:.4%}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="optionslab", description="Option pricing from the command line.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_price = sub.add_parser("price", help="price an option and show its Greeks")
    _common(p_price)
    p_price.add_argument("--vol", type=float, required=True, help="volatility, decimal (0.13 = 13%%)")
    p_price.set_defaults(func=_cmd_price)
    p_iv = sub.add_parser("iv", help="implied volatility from a premium")
    _common(p_iv)
    p_iv.add_argument("--premium", type=float, required=True)
    p_iv.set_defaults(func=_cmd_iv)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
