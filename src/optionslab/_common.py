"""Small shared helpers: option-type parsing, input validation, output shaping."""

from __future__ import annotations

from typing import Union

import numpy as np
from numpy.typing import ArrayLike

#: A scalar or anything numpy can turn into an array of floats.
FloatOrArray = Union[float, np.ndarray]

_CALL_NAMES = {"call", "c", "ce"}
_PUT_NAMES = {"put", "p", "pe"}

DAYS_PER_YEAR = 365.0


def parse_kind(kind: ArrayLike) -> np.ndarray:
    """Turn option-type labels into a boolean array (True for calls).

    Accepts ``"call"``/``"put"``, ``"c"``/``"p"`` and the NSE style
    ``"CE"``/``"PE"``, in any case, either as one string or an array of them.
    """
    arr = np.asarray(kind)
    if arr.dtype == bool:
        return arr
    flat = [str(x).strip().lower() for x in arr.ravel()]
    out = np.empty(len(flat), dtype=bool)
    for i, name in enumerate(flat):
        if name in _CALL_NAMES:
            out[i] = True
        elif name in _PUT_NAMES:
            out[i] = False
        else:
            raise ValueError(f"unknown option type {name!r}; use 'call' or 'put'")
    return out.reshape(arr.shape)


def as_float_arrays(*values: ArrayLike) -> list[np.ndarray]:
    """Convert inputs to float arrays and broadcast them to one shape."""
    arrays = [np.asarray(v, dtype=float) for v in values]
    return list(np.broadcast_arrays(*arrays))


def to_output(x: np.ndarray) -> FloatOrArray:
    """Return a plain ``float`` for 0-d results and an array otherwise."""
    x = np.asarray(x)
    if x.ndim == 0:
        return float(x)
    return x


def check_market_inputs(S: np.ndarray, K: np.ndarray, T: np.ndarray, sigma: np.ndarray) -> None:
    """Raise ``ValueError`` for inputs that make no sense for a vanilla option."""
    if np.any(~np.isfinite(S)) or np.any(S <= 0):
        raise ValueError("spot S must be positive and finite")
    if np.any(~np.isfinite(K)) or np.any(K <= 0):
        raise ValueError("strike K must be positive and finite")
    if np.any(T < 0):
        raise ValueError("time to expiry T must be >= 0 (in years)")
    if np.any(sigma < 0):
        raise ValueError("volatility sigma must be >= 0")
