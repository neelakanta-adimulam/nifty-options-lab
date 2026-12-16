"""Cox-Ross-Rubinstein binomial trees for European and American options.

The tree uses ``u = exp(sigma * sqrt(dt))``, ``d = 1/u`` and the risk-neutral
up probability ``p = (exp((r - q) dt) - d) / (u - d)``. Backward induction is
vectorised one time slice at a time, so 1,000 steps run in a few milliseconds.

For American options the value at each node is
``max(continuation, exercise)``. The early-exercise boundary of an American
put is read off the tree as the highest node price at which exercising beats
holding, one value per time step.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike

from ._common import check_market_inputs, parse_kind

__all__ = ["TreeResult", "crr_price", "crr_tree", "american_put_boundary", "crr_convergence"]


@dataclass(frozen=True)
class TreeResult:
    """Output of :func:`crr_tree`.

    ``boundary_t`` holds the time (years from today) of each tree slice and
    ``boundary_S`` the critical spot at that time: for a put, exercising is
    optimal at or below it. Slices with no exercise region hold ``nan``.
    Both are ``None`` for European options.
    """

    price: float
    steps: int
    american: bool
    is_call: bool
    boundary_t: np.ndarray | None = None
    boundary_S: np.ndarray | None = None


def _validate_scalar(S: float, K: float, T: float, sigma: float, steps: int) -> None:
    check_market_inputs(np.asarray(S, float), np.asarray(K, float),
                        np.asarray(T, float), np.asarray(sigma, float))
    if int(steps) < 1:
        raise ValueError("steps must be >= 1")


def crr_tree(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0,
             kind: str = "call", american: bool = False, steps: int = 500) -> TreeResult:
    """Price one option on a CRR tree and (for American options) track the exercise boundary."""
    _validate_scalar(S, K, T, sigma, steps)
    is_call = bool(parse_kind(kind))
    sign = 1.0 if is_call else -1.0

    if T == 0 or sigma == 0:
        # Degenerate tree: fall back to discounted forward intrinsic (European)
        # or immediate intrinsic (American, which can always exercise now).
        fwd = sign * (S * np.exp(-q * T) - K * np.exp(-r * T))
        value = max(fwd, 0.0)
        if american:
            value = max(value, sign * (S - K), 0.0)
        return TreeResult(price=float(value), steps=int(steps), american=american, is_call=is_call)

    n = int(steps)
    dt = T / n
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    growth = np.exp((r - q) * dt)
    p = (growth - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(
            f"risk-neutral probability p={p:.4f} is outside (0, 1); use more steps "
            "or check that rates and volatility are sensible"
        )
    disc = np.exp(-r * dt)
    pu, pd = disc * p, disc * (1.0 - p)

    # Node prices at slice i are S * u^(2j - i) for j = 0..i (j = number of up moves).
    j = np.arange(n + 1)
    S_T = S * u ** (2 * j - n)
    values = np.maximum(sign * (S_T - K), 0.0)

    track = american and not is_call
    bnd_S = np.full(n + 1, np.nan) if track else None
    if track:
        ex_mask = values > 0
        bnd_S[n] = S_T[ex_mask].max() if ex_mask.any() else np.nan

    for i in range(n - 1, -1, -1):
        values = pu * values[1:] + pd * values[:-1]
        if american:
            S_i = S * u ** (2 * np.arange(i + 1) - i)
            exercise = np.maximum(sign * (S_i - K), 0.0)
            better = (exercise > values) & (exercise > 0)
            if track:
                bnd_S[i] = S_i[better].max() if better.any() else np.nan
            values = np.where(better, exercise, values)

    result_t = np.arange(n + 1) * dt if track else None
    return TreeResult(price=float(values[0]), steps=n, american=american, is_call=is_call,
                      boundary_t=result_t, boundary_S=bnd_S)


def crr_price(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0,
              kind: str = "call", american: bool = False, steps: int = 500) -> float:
    """CRR price of a European or American call/put."""
    return crr_tree(S, K, T, r, sigma, q, kind, american, steps).price


def american_put_boundary(S: float, K: float, T: float, r: float, sigma: float,
                          q: float = 0.0, steps: int = 1000) -> tuple[np.ndarray, np.ndarray]:
    """Early-exercise boundary of an American put.

    Returns ``(time_to_expiry, critical_spot)`` with time to expiry falling
    from ``T`` to 0. The tree boundary is a staircase because node prices sit
    on a discrete grid; more steps make the steps finer.
    """
    res = crr_tree(S, K, T, r, sigma, q, "put", american=True, steps=steps)
    assert res.boundary_t is not None and res.boundary_S is not None
    return T - res.boundary_t, res.boundary_S


def crr_convergence(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0,
                    kind: str = "call", american: bool = False,
                    steps: Sequence[int] | ArrayLike = (10, 25, 50, 100, 250, 500, 1000)
                    ) -> np.ndarray:
    """CRR prices for a list of step counts, useful to watch the tree converge."""
    return np.array([crr_price(S, K, T, r, sigma, q, kind, american, int(n)) for n in np.ravel(steps)])
