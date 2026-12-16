# nifty-options-lab

Option pricing, Greeks, implied volatility and strategy payoffs for Nifty-style index options, written from the maths up in Python.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-5a8cf2)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-F5A524)](LICENSE)
[![CI](https://github.com/neelakanta-adimulam/nifty-options-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/neelakanta-adimulam/nifty-options-lab/actions/workflows/ci.yml)
[![tests: pytest](https://img.shields.io/badge/tests-pytest-2eb961)](tests/)

![A 30-day at-the-money long straddle losing time value day by day until it becomes the expiry payoff](assets/hero.gif)

*A 30-day ATM long straddle on a 24,000 index, one lot. The curve is the BSM mark-to-model P&L; the dashed line is the payoff at expiry. Watch theta speed up in the last week. Illustrative inputs, not market data.*

## What it does

- **Black-Scholes-Merton** prices and analytic Greeks (delta, gamma, vega, theta, rho) with a continuous dividend yield, vectorised over numpy arrays, plus a put-call parity check.
- **Cox-Ross-Rubinstein trees** for European and American calls and puts, including the early-exercise boundary of an American put.
- **Monte Carlo** under GBM with antithetic variates and a control variate, returning a price and its standard error.
- **Implied volatility** by Newton-Raphson on vega with a Brent fallback, a vectorised chain helper, and a clear error (or `nan`) for prices below intrinsic.
- **Option chains**: load a CSV, take mids, imply vols per strike, fit a quadratic smile in log-moneyness and build a small surface across expiries.
- **Strategies**: legs, lots and lot size; payoff at expiry and mark-to-model P&L today; breakevens and max profit/loss found numerically. Built-ins for long straddle, short strangle, bull call spread, iron condor and protective put.
- **Charts** in one dark theme: payoff diagrams, Greeks panels, smile, IV surface, tree convergence and the exercise boundary.

## Quick start

```bash
git clone https://github.com/neelakanta-adimulam/nifty-options-lab
cd nifty-options-lab
pip install -e .
```

```python
import optionslab as ol

S, K, T, r, q, vol = 24_000, 24_000, 30 / 365, 0.065, 0.012, 0.13

g = ol.greeks(S, K, T, r, vol, q, kind="call")
print(f"call {g.price:.2f}  delta {g.delta:.3f}  vega/pt {g.vega_point:.2f}  theta/day {g.theta_day:.2f}")
print(f"implied vol back: {ol.implied_vol(g.price, S, K, T, r, q, 'call'):.4f}")

condor = ol.iron_condor(23_300, 23_600, 24_400, 24_700, T, lot_size=65).with_model_premiums(S, r, vol, q)
print(condor.describe())
```

Output:

```text
call 410.23  delta 0.553  vega/pt 27.17  theta/day -7.74
implied vol back: 0.1300
Iron condor  (1 lot(s) x 65)
  long  1 x put 23,300 @ 86.44
  short 1 x put 23,600 @ 157.08
  short 1 x call 24,400 @ 230.79
  long  1 x call 24,700 @ 139.48
  net premium : -10,526 (credit)
  max profit  : 10,526
  max loss    : -8,974
  breakevens  : 23,438.1, 24,561.9
```

There is also a small command line tool:

```text
$ optionslab price --spot 24000 --strike 24000 --days 30 --vol 0.13 --rate 0.065 --div 0.012 --type put
put K=24,000.00  S=24,000.00  30d  vol=13.00%  r=6.50%  q=1.20%
  BSM price            306.0150
  delta                 -0.4457
  gamma                0.000441
  vega / vol pt         27.1719
  theta / day           -4.2796
  rho / rate pt         -9.0427
  CRR American         314.4698   (500 steps)
  Monte Carlo          305.8350   (+/- 0.2920 s.e.)
```

More scripts live in [`examples/`](examples/): `quickstart.py`, `chain_to_surface.py`, `strategy_report.py`, and `make_readme_assets.py`, which rebuilds every image on this page.

## Output gallery

| | |
|---|---|
| ![Iron condor payoff](assets/payoff_iron_condor.png) | ![Greeks vs spot](assets/greeks.png) |
| Iron condor: P&L at 30 and 10 days left vs the expiry payoff, with breakevens. | Delta, gamma, vega and theta of a call against spot, for 60, 20 and 5 days to expiry. |
| ![Volatility smile](assets/smile.png) | ![IV surface](assets/iv_surface.png) |
| Implied vols from the simulated chain (OTM puts and calls) with the quadratic fit per expiry. | The fitted surface, joined across expiries by interpolating total variance. |

## How it works

### Black-Scholes-Merton with a dividend yield

For spot $S$, strike $K$, time $T$ in years, rate $r$, dividend yield $q$ and volatility $\sigma$:

$$d_1 = \frac{\ln(S/K) + (r - q + \tfrac{1}{2}\sigma^2)T}{\sigma\sqrt{T}}, \qquad d_2 = d_1 - \sigma\sqrt{T}$$

$$C = S e^{-qT} N(d_1) - K e^{-rT} N(d_2), \qquad P = K e^{-rT} N(-d_2) - S e^{-qT} N(-d_1)$$

The Greeks are the closed-form derivatives, for example $\Delta_C = e^{-qT}N(d_1)$, $\Gamma = \frac{e^{-qT} n(d_1)}{S\sigma\sqrt{T}}$ and $\mathcal{V} = S e^{-qT} n(d_1)\sqrt{T}$. Units follow desk habit: vega per vol point, theta per calendar day (365), rho per rate point. Raw "per 1.00" and "per year" values are on the `Greeks` object too. Put-call parity, $C - P = S e^{-qT} - K e^{-rT}$, is checked by `bsm.check_put_call_parity`.

At $T = 0$ or $\sigma = 0$ the price falls back to the discounted forward intrinsic value, so expiry-day curves do not blow up.

### Binomial tree (CRR)

$u = e^{\sigma\sqrt{\Delta t}}$, $d = 1/u$ and $p = \frac{e^{(r-q)\Delta t} - d}{u - d}$. Values roll back one slice at a time; for American options each node takes $\max(\text{hold}, \text{exercise})$. The tree oscillates around BSM as steps grow (even/odd effect) and is within 0.01 at 1,000 steps in the tests.

| | |
|---|---|
| ![Binomial convergence](assets/binomial_convergence.png) | ![American put exercise boundary](assets/exercise_boundary.png) |

The exercise boundary is read off the tree as the highest node price where exercising beats holding. Node prices sit on a grid, so the raw boundary is a staircase; the chart traces it through the even slices.

### Monte Carlo

$S_T = S\exp\big((r - q - \tfrac{1}{2}\sigma^2)T + \sigma\sqrt{T}Z\big)$ is sampled exactly, so there is no time-stepping error for European payoffs. Antithetic variates pair $Z$ with $-Z$. The control variate is $X = e^{-rT}S_T$ with known mean $S e^{-qT}$: the estimate becomes $\bar Y - \beta(\bar X - S e^{-qT})$ with $\beta = \mathrm{cov}(Y, X)/\mathrm{var}(X)$. Estimating $\beta$ from the same sample adds a tiny bias, which is fine at these path counts. The standard error is taken on the final samples, so it shows the real variance reduction.

### Implied volatility

The price is first checked against the no-arbitrage bounds, for a call $\max(S e^{-qT} - K e^{-rT}, 0) < C < S e^{-qT}$. Outside them there is no implied vol, and `implied_vol` raises `ImpliedVolError` (the chain helper returns `nan`). Inside, Newton-Raphson starts from a moneyness-aware guess and steps by $\sigma_{n+1} = \sigma_n - (BS(\sigma_n) - P)/\mathcal{V}$. If vega is tiny or a step leaves $[0.001, 5]$, Brent's method takes over on that bracket.

### Smiles and the surface

Each expiry uses OTM quotes only (puts below the forward, calls above it) and fits

$$\sigma(k) = a + b\,k + c\,k^2, \qquad k = \ln(K/F),\; F = S e^{(r-q)T}$$

by least squares (optionally weighted by vega). Across expiries, total variance $w = \sigma^2 T$ is interpolated linearly in $T$ at fixed $k$.

**Limits, honestly.** A quadratic is a simple smile model: it fits the middle of a chain well but can misbehave in the far wings and does not rule out butterfly arbitrage. Linear total-variance interpolation avoids calendar arbitrage only when the fitted variances rise with $T$. Constant $r$ and $q$ are assumed, and NSE index options are European, so BSM applies to them; the American tree is here for teaching and for stock-style options. Real chains need cleaning (stale quotes, zero bids, wide spreads) before any of this is meaningful.

### Strategies and lot size

A `Strategy` is a list of `Leg`s, each long or short a call, put or the underlying, with a quantity per lot. Rupee P&L is per-unit P&L times `quantity x lots x lot_size`. Payoff at expiry is exact; P&L before expiry is mark-to-model with BSM at a chosen vol (one per leg if you want a smile). Breakevens come from sign changes on a fine spot grid refined with Brent's method; max profit/loss come from the same grid, with a slope check at the right edge to flag unlimited outcomes.

> **Set the lot size yourself.** `DEFAULT_LOT_SIZE` (65) is only a placeholder. NSE revises index lot sizes from time to time, so pass the current contract size from the exchange as `lot_size=...` before reading any rupee figure.

## Project layout

```text
nifty-options-lab/
├── src/optionslab/
│   ├── bsm.py            # BSM prices, Greeks, parity check
│   ├── binomial.py       # CRR trees, American exercise boundary
│   ├── montecarlo.py     # GBM Monte Carlo with variance reduction
│   ├── implied_vol.py    # Newton + Brent implied vol, chain helper
│   ├── chain.py          # chain loading, smile fit, vol surface
│   ├── strategies.py     # legs, strategies, payoffs, breakevens
│   ├── plotting.py       # dark theme and README charts
│   ├── sample.py         # generator for the simulated chain
│   └── cli.py            # `optionslab price` / `optionslab iv`
├── tests/                # pytest suite
├── examples/             # runnable scripts, incl. make_readme_assets.py
├── scripts/
│   ├── make_sample_data.py
│   └── fetch_data.py
├── data/sample/          # simulated option chain (CSV)
└── assets/               # README images and hero GIF
```

## Data

The chain in [`data/sample/`](data/sample/) is **simulated**. It is built by `scripts/make_sample_data.py` (seeded) from known quadratic smiles, so the tests can check that the solver and the fit recover them. It is not market data and every chart made from it says so.

For real data, run `scripts/fetch_data.py` on your own machine:

```bash
pip install yfinance
python scripts/fetch_data.py yfinance SPY --expiries 3          # US-listed options via yfinance
python scripts/fetch_data.py nse-csv export.csv --expiry 2027-01-28 --spot 24050.5 --quote-date 2027-01-05
```

The script does not scrape NSE. For Nifty, download the option chain CSV from the NSE website yourself (one file per expiry) and let the `nse-csv` route convert it to the format above. Output goes to `data/raw/`, which is git-ignored.

## Tests

```bash
pip install -e .[dev]
pytest -q
```

72 tests check, among other things:

- BSM textbook values ($S=K=100$, $r=5\%$, $\sigma=20\%$, $T=1$: call 10.4506, put 5.5735) and put-call parity with a dividend yield;
- every analytic Greek against central finite differences;
- CRR European within 0.01 of BSM at 1,000 steps; American put at least the European put; American call equal to the European call when $q = 0$;
- Monte Carlo within 3 standard errors of BSM, with and without variance reduction;
- implied vol round trips on a grid of strikes, vols and expiries, and clear errors below intrinsic;
- strategy payoffs at known spots (a straddle at its strike loses exactly the premium, condor and spread bounds);
- smile recovery from the simulated chain within 0.2 vol points.

## Disclaimer

This is an educational project. Nothing here is investment advice or a recommendation to trade. Models simplify reality, and option trading can lose more than the premium paid on short positions.

---

Built by Neelakanta Adimulam · [neelakanta.in](https://neelakanta.in) · [LinkedIn](https://www.linkedin.com/in/neelakanta-adimulam)
