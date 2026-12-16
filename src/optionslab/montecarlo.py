"""Monte Carlo pricing under geometric Brownian motion.

Under the risk-neutral measure with dividend yield ``q``::

    S_T = S * exp((r - q - sigma^2 / 2) T + sigma sqrt(T) Z),  Z ~ N(0, 1)

European payoffs only need ``S_T``, so :func:`mc_price` samples it exactly
(no time-stepping error). Two variance-reduction tricks are available:

* **Antithetic variates**: each draw ``Z`` is paired with ``-Z`` and the two
  payoffs are averaged into one sample.
* **Control variate**: the discounted terminal price ``e^{-rT} S_T`` has a known
  mean ``S e^{-qT}``. Its sample error is used to correct the option estimate,
  with the usual regression coefficient ``beta = cov(Y, X) / var(X)``.

The standard error is computed on the final (paired and/or corrected) samples,
so it reflects the variance reduction honestly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ._common import check_market_inputs, parse_kind

__all__ = ["MCResult", "mc_price", "simulate_gbm"]


@dataclass(frozen=True)
class MCResult:
    """Monte Carlo estimate with its standard error."""

    price: float
    std_error: float
    n_paths: int
    antithetic: bool
    control_variate: bool

    @property
    def ci95(self) -> tuple[float, float]:
        """Approximate 95% confidence interval (normal approximation)."""
        half = 1.96 * self.std_error
        return (self.price - half, self.price + half)


def simulate_gbm(S: float, T: float, r: float, sigma: float, q: float = 0.0,
                 n_steps: int = 252, n_paths: int = 10_000, antithetic: bool = False,
                 seed: int | None = None) -> np.ndarray:
    """Simulate GBM paths on an even time grid.

    Returns an array of shape ``(n_paths, n_steps + 1)`` whose first column is
    ``S``. With ``antithetic=True`` the second half of the paths mirrors the
    first half (``n_paths`` is rounded up to an even number).
    """
    if n_steps < 1 or n_paths < 1:
        raise ValueError("n_steps and n_paths must be >= 1")
    check_market_inputs(np.asarray(S, float), np.asarray(S, float), np.asarray(T, float),
                        np.asarray(sigma, float))
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    half = (n_paths + 1) // 2 if antithetic else n_paths
    z = rng.standard_normal((half, n_steps))
    if antithetic:
        z = np.vstack([z, -z])
    increments = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_paths = np.concatenate([np.zeros((z.shape[0], 1)), np.cumsum(increments, axis=1)], axis=1)
    return S * np.exp(log_paths)


def mc_price(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0,
             kind: str = "call", n_paths: int = 100_000, antithetic: bool = True,
             control_variate: bool = False, seed: int | None = None) -> MCResult:
    """Monte Carlo price of a European call or put, with its standard error.

    ``n_paths`` counts terminal prices simulated; with antithetic variates that
    is ``n_paths / 2`` independent pairs.
    """
    check_market_inputs(np.asarray(S, float), np.asarray(K, float), np.asarray(T, float),
                        np.asarray(sigma, float))
    if n_paths < 2:
        raise ValueError("n_paths must be >= 2")
    is_call = bool(parse_kind(kind))
    sign = 1.0 if is_call else -1.0
    rng = np.random.default_rng(seed)

    n_draws = (n_paths + 1) // 2 if antithetic else n_paths
    z = rng.standard_normal(n_draws)
    drift = (r - q - 0.5 * sigma**2) * T
    vol = sigma * np.sqrt(T)
    disc = np.exp(-r * T)

    def discounted(zs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s_t = S * np.exp(drift + vol * zs)
        return disc * np.maximum(sign * (s_t - K), 0.0), disc * s_t

    y, x = discounted(z)
    if antithetic:
        y2, x2 = discounted(-z)
        y, x = 0.5 * (y + y2), 0.5 * (x + x2)

    if control_variate:
        x_mean_true = S * np.exp(-q * T)
        x_c = x - x.mean()
        var_x = float(np.dot(x_c, x_c))
        if var_x > 0:
            beta = float(np.dot(y - y.mean(), x_c)) / var_x
            y = y - beta * (x - x_mean_true)

    est = float(y.mean())
    se = float(y.std(ddof=1) / np.sqrt(y.size))
    total_paths = 2 * n_draws if antithetic else n_draws
    return MCResult(price=est, std_error=se, n_paths=total_paths,
                    antithetic=antithetic, control_variate=control_variate)
