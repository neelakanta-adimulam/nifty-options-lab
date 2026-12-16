"""Chart theme and the standard charts used in the README.

All charts share one dark theme that matches neelakanta.in. Every function
returns a matplotlib ``Figure`` so callers can tweak or save it. Charts built
from the simulated sample chain carry a small "Simulated data" footnote.
"""

from __future__ import annotations

import io
from typing import Sequence

import matplotlib

matplotlib.use("Agg")  # headless by default; harmless if a backend is already active

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from . import bsm  # noqa: E402
from ._common import DAYS_PER_YEAR  # noqa: E402
from .binomial import american_put_boundary, crr_convergence, crr_price  # noqa: E402
from .chain import VolSurface  # noqa: E402
from .strategies import Strategy  # noqa: E402

__all__ = [
    "COLORS",
    "SERIES",
    "SIM_NOTE",
    "apply_theme",
    "add_footnote",
    "save",
    "payoff_chart",
    "greeks_panels",
    "smile_chart",
    "surface_heatmap",
    "convergence_chart",
    "exercise_boundary_chart",
    "time_decay_frames",
    "save_gif",
]

COLORS = {
    "bg": "#0b0f14",
    "panel": "#121821",
    "grid": "#1f2a37",
    "text": "#f3efe4",
    "muted": "#8b95a5",
    "accent": "#F5A524",
    "up": "#2eb961",
    "down": "#e25151",
    "blue": "#5a8cf2",
    "purple": "#9068ea",
}

#: Fixed order for categorical series (blue, saffron, purple). Checked for colour-blind separation.
SERIES = (COLORS["blue"], COLORS["accent"], COLORS["purple"])

SIM_NOTE = "Simulated data · for illustration"
FONT = "DejaVu Sans Mono"

#: Sequential map for vol heatmaps: dark panel -> blue -> saffron -> cream.
VOL_CMAP = LinearSegmentedColormap.from_list(
    "optionslab_vol", ["#16233a", COLORS["blue"], COLORS["accent"], COLORS["text"]]
)


def apply_theme() -> None:
    """Set matplotlib rcParams for the dark site theme."""
    plt.rcParams.update({
        "figure.facecolor": COLORS["bg"],
        "axes.facecolor": COLORS["panel"],
        "savefig.facecolor": COLORS["bg"],
        "axes.edgecolor": COLORS["grid"],
        "axes.labelcolor": COLORS["text"],
        "axes.titlecolor": COLORS["text"],
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.titlelocation": "left",
        "axes.labelsize": 10,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": COLORS["grid"],
        "grid.linewidth": 0.6,
        "grid.alpha": 0.9,
        "xtick.color": COLORS["muted"],
        "ytick.color": COLORS["muted"],
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "text.color": COLORS["text"],
        "font.family": FONT,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": COLORS["text"],
        "lines.linewidth": 2.0,
        "lines.solid_capstyle": "round",
    })


def add_footnote(fig: Figure, text: str = SIM_NOTE) -> None:
    """Small muted note in the bottom-right corner of the figure."""
    fig.text(0.99, 0.012, text, ha="right", va="bottom", fontsize=8, color=COLORS["muted"],
             family=FONT)


def save(fig: Figure, path: str, dpi: int = 110) -> None:
    """Save and close a figure."""
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def _rupees(x: float, _pos: int | None = None) -> str:
    sign = "-" if x < 0 else ""
    x = abs(x)
    if x >= 1e5:
        return f"{sign}₹{x / 1e5:.2g}L"
    if x >= 1e3:
        return f"{sign}₹{x / 1e3:.3g}k"
    return f"{sign}₹{x:.0f}"


def _label_end(ax, x: np.ndarray, y: np.ndarray, text: str, color: str, dy: float = 0.0) -> None:
    ax.annotate(text, (x[-1], y[-1]), xytext=(4, dy), textcoords="offset points",
                color=COLORS["text"], fontsize=8, va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc=COLORS["bg"], ec=color, lw=0.8))


# --------------------------------------------------------------------- payoff
def payoff_chart(strategy: Strategy, S0: float, r: float, sigma: float, q: float = 0.0,
                 days_left: Sequence[float] | None = None, width: float = 0.12,
                 footnote: str | None = SIM_NOTE, ax=None) -> Figure:
    """Expiry payoff (filled green/red) with mark-to-model P&L curves at earlier dates."""
    apply_theme()
    if ax is None:
        fig, ax = plt.subplots(figsize=(8.4, 4.6))
    else:
        fig = ax.figure
    T = strategy.expiry_T
    total_days = T * DAYS_PER_YEAR
    if days_left is None:
        days_left = [round(total_days), round(total_days / 2)]
    S = np.linspace(S0 * (1 - width), S0 * (1 + width), 600)
    expiry = np.asarray(strategy.payoff(S))
    ax.fill_between(S, expiry, 0, where=expiry >= 0, color=COLORS["up"], alpha=0.16, lw=0)
    ax.fill_between(S, expiry, 0, where=expiry < 0, color=COLORS["down"], alpha=0.16, lw=0)
    ax.plot(S, expiry, color=COLORS["text"], lw=1.6, label="at expiry")
    styles = ["-", "--", ":"]
    for i, d in enumerate(days_left):
        t = T - d / DAYS_PER_YEAR
        y = np.asarray(strategy.pnl(S, t, r, sigma, q))
        ax.plot(S, y, color=SERIES[i % len(SERIES)], ls=styles[i % len(styles)], lw=2,
                label=f"{d:g} days left")
    ax.axhline(0, color=COLORS["muted"], lw=0.8)
    ax.axvline(S0, color=COLORS["muted"], lw=0.8, ls=":")
    ax.text(S0, ax.get_ylim()[0], " spot", color=COLORS["muted"], fontsize=8, va="bottom")
    for be in strategy.breakevens():
        if S[0] <= be <= S[-1]:
            ax.plot([be], [0], "o", ms=7, color=COLORS["accent"], mec=COLORS["bg"], mew=2, zorder=5)
            left = be < S0
            ax.annotate(f"{be:,.0f}", (be, 0), xytext=(-8 if left else 8, 8), textcoords="offset points",
                        ha="right" if left else "left", color=COLORS["text"], fontsize=8,
                        bbox=dict(boxstyle="round,pad=0.2", fc=COLORS["bg"], ec="none", alpha=0.8))
    ax.yaxis.set_major_formatter(_rupees)
    ax.xaxis.set_major_formatter(lambda x, _p: f"{x:,.0f}")
    ax.set_xlabel("spot at valuation date")
    ax.set_ylabel(f"P&L ({strategy.lots:g} lot × {strategy.lot_size:g})")
    ax.set_title(f"{strategy.name}: P&L today vs at expiry")
    ax.legend(loc="upper left")
    if footnote:
        add_footnote(fig, footnote)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


# --------------------------------------------------------------------- greeks
def greeks_panels(K: float, r: float, sigma: float, q: float = 0.0, kind: str = "call",
                  days: Sequence[float] = (60, 20, 5), width: float = 0.1,
                  footnote: str | None = "Model output · illustrative inputs") -> Figure:
    """Delta, gamma, vega and theta against spot for a few times to expiry."""
    apply_theme()
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.0), sharex=True)
    S = np.linspace(K * (1 - width), K * (1 + width), 500)
    panels = [
        ("delta", "Delta", lambda g: g.delta),
        ("gamma", "Gamma (per point)", lambda g: g.gamma),
        ("vega", "Vega (per vol point)", lambda g: g.vega_point),
        ("theta", "Theta (per day)", lambda g: g.theta_day),
    ]
    styles = ["-", "--", ":"]
    for ax, (_key, title, getter) in zip(axes.ravel(), panels):
        for i, d in enumerate(days):
            g = bsm.greeks(S, K, d / DAYS_PER_YEAR, r, sigma, q, kind)
            ax.plot(S, getter(g), color=SERIES[i % 3], ls=styles[i % 3], label=f"{d:g}d")
        ax.axvline(K, color=COLORS["muted"], lw=0.8, ls=":")
        ax.set_title(title, fontsize=11)
        ax.xaxis.set_major_formatter(lambda x, _p: f"{x:,.0f}")
    axes[0, 0].legend(title="days to expiry", title_fontsize=8, loc="upper left")
    for ax in axes[1]:
        ax.set_xlabel("spot")
    fig.suptitle(f"BSM Greeks, {kind} K={K:,.0f}, vol {sigma:.0%}", x=0.01, ha="left",
                 fontweight="bold", color=COLORS["text"])
    if footnote:
        add_footnote(fig, footnote)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    return fig


# ---------------------------------------------------------------------- smile
def smile_chart(surface: VolSurface, footnote: str | None = SIM_NOTE) -> Figure:
    """Market implied vols (dots) and fitted quadratic smiles (lines), one colour per expiry."""
    apply_theme()
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    for i, (fit, sm) in enumerate(zip(surface.fits, surface.smiles)):
        color = SERIES[i % 3]
        days = round(fit.T * DAYS_PER_YEAR) if fit.T else 0
        label = f"{fit.expiry:%d %b %Y} ({days}d)" if fit.expiry is not None else f"{days}d"
        puts = sm[sm["kind"] == "put"]
        calls = sm[sm["kind"] == "call"]
        ax.scatter(puts["strike"], puts["iv"] * 100, s=22, marker="v", color=color,
                   edgecolor=COLORS["panel"], linewidth=0.8, zorder=3)
        ax.scatter(calls["strike"], calls["iv"] * 100, s=22, marker="^", color=color,
                   edgecolor=COLORS["panel"], linewidth=0.8, zorder=3)
        kk = np.linspace(sm["k"].min(), sm["k"].max(), 200)
        fwd = float(sm["forward"].iloc[0])
        ax.plot(fwd * np.exp(kk), np.asarray(fit(kk)) * 100, color=color, lw=1.8, label=label)
    ax.set_xlabel("strike")
    ax.set_ylabel("implied vol (%)")
    ax.xaxis.set_major_formatter(lambda x, _p: f"{x:,.0f}")
    ax.set_title("Volatility smile: OTM quotes and quadratic fit in log-moneyness")
    leg = ax.legend(loc="upper right", title="expiry   ▼ put  ▲ call", title_fontsize=8)
    leg.get_title().set_color(COLORS["muted"])
    if footnote:
        add_footnote(fig, footnote)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def surface_heatmap(surface: VolSurface, footnote: str | None = SIM_NOTE) -> Figure:
    """Heatmap of the fitted surface over moneyness (K/F) and days to expiry."""
    apply_theme()
    kg, tg, iv = surface.grid(n_k=121, n_T=90)
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    x = np.exp(kg) * 100
    y = tg * DAYS_PER_YEAR
    mesh = ax.pcolormesh(x, y, iv * 100, cmap=VOL_CMAP, shading="gouraud")
    cs = ax.contour(x, y, iv * 100, levels=8, colors=COLORS["bg"], linewidths=0.6, alpha=0.7)
    ax.clabel(cs, fmt="%.1f", fontsize=7, colors=COLORS["bg"])
    for t in surface.T:
        ax.axhline(t * DAYS_PER_YEAR, color=COLORS["text"], lw=0.7, ls=(0, (2, 3)), alpha=0.8)
        ax.text(x[-1], t * DAYS_PER_YEAR, f" {t * DAYS_PER_YEAR:.0f}d fit", va="center", ha="left",
                fontsize=8, color=COLORS["muted"], clip_on=False)
    cb = fig.colorbar(mesh, ax=ax, pad=0.09)
    cb.set_label("implied vol (%)", color=COLORS["text"])
    cb.outline.set_edgecolor(COLORS["grid"])
    cb.ax.yaxis.set_tick_params(color=COLORS["muted"])
    ax.grid(False)
    ax.set_xlabel("moneyness K / F (%)")
    ax.set_ylabel("days to expiry")
    ax.set_title("Implied vol surface (total-variance interpolation)")
    if footnote:
        add_footnote(fig, footnote)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


# ------------------------------------------------------------------- binomial
def convergence_chart(S: float, K: float, T: float, r: float, sigma: float, q: float = 0.0,
                      kind: str = "call", max_steps: int = 400,
                      footnote: str | None = "Model output · illustrative inputs") -> Figure:
    """CRR price against the number of steps, with the BSM price as the target."""
    apply_theme()
    steps = np.arange(5, max_steps + 1)
    prices = crr_convergence(S, K, T, r, sigma, q, kind, False, steps)
    target = float(bsm.price(S, K, T, r, sigma, q, kind))
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    ax.plot(steps, prices, color=COLORS["blue"], lw=1.2, label="CRR tree (European)")
    ax.axhline(target, color=COLORS["accent"], lw=1.8, ls="--", label=f"BSM {target:,.2f}")
    err = np.abs(prices - target)
    ax.set_xlabel("tree steps")
    ax.set_ylabel("option price")
    ax.set_title(f"Binomial convergence to Black-Scholes ({kind}, K={K:,.0f})")
    ax.legend(loc="upper right")
    ax.text(0.98, 0.06, f"|error| at {steps[-1]} steps: {err[-1]:.3f}", transform=ax.transAxes,
            ha="right", color=COLORS["muted"], fontsize=9)
    lo, hi = target - 4 * err[20:].max(), target + 4 * err[20:].max()
    ax.set_ylim(min(lo, prices[20:].min()), max(hi, prices[20:].max()))
    if footnote:
        add_footnote(fig, footnote)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def exercise_boundary_chart(K: float, T: float, r: float, sigmas: Sequence[float] = (0.15, 0.25, 0.35),
                            q: float = 0.0, steps: int = 1500,
                            footnote: str | None = "Model output · illustrative inputs") -> Figure:
    """Early-exercise boundary of an American put for a few volatilities."""
    apply_theme()
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    for i, sig in enumerate(sigmas):
        tau, b = american_put_boundary(K, K, T, r, sig, q, steps)
        ok = np.isfinite(b)
        # CRR node prices alternate between two grids on odd and even slices, and
        # the boundary sits on those grids, so the raw series is a jagged staircase.
        # Use even slices only and keep the first point of each plateau.
        even = np.zeros_like(ok)
        even[(len(b) - 1) % 2::2] = True
        sel = ok & even
        tau, b = tau[sel], b[sel]
        keep = np.r_[True, np.diff(b) != 0]
        keep[-1] = True
        ax.plot(tau[keep] * DAYS_PER_YEAR, b[keep], color=SERIES[i % 3], lw=2, label=f"vol {sig:.0%}")
    ax.axhline(K, color=COLORS["muted"], lw=0.8, ls=":")
    ax.text(0.35, K, "strike", transform=ax.get_yaxis_transform(), ha="center", va="bottom",
            color=COLORS["muted"], fontsize=8)
    ax.invert_xaxis()
    ax.set_xlabel("days to expiry")
    ax.set_ylabel("critical spot S*")
    ax.yaxis.set_major_formatter(lambda x, _p: f"{x:,.0f}")
    ax.set_title(f"American put: exercise early when spot is below S* (r={r:.1%})")
    ax.legend(loc="lower right")
    am = crr_price(K, K, T, r, sigmas[0], q, "put", american=True, steps=steps)
    eu = float(bsm.price(K, K, T, r, sigmas[0], q, "put"))
    ax.text(0.02, 0.88, f"ATM, vol {sigmas[0]:.0%}: American {am:,.1f} vs European {eu:,.1f}",
            transform=ax.transAxes, color=COLORS["muted"], fontsize=9)
    if footnote:
        add_footnote(fig, footnote)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


# ------------------------------------------------------------------- hero gif
def time_decay_frames(strategy: Strategy, S0: float, r: float, sigma: float, q: float = 0.0,
                      n_frames: int = 56, hold: int = 8, width: float = 0.07,
                      size: tuple[float, float] = (8.6, 4.6), dpi: int = 100) -> list:
    """Render frames of a strategy's P&L curve as time runs out (PIL images).

    Days left fall faster early and slower near expiry, so the last days,
    where theta is largest, get more frames.
    """
    from PIL import Image

    apply_theme()
    T_days = strategy.expiry_T * DAYS_PER_YEAR
    u = np.linspace(0.0, 1.0, n_frames)
    days_left = T_days * (1 - u) ** 1.6
    S = np.linspace(S0 * (1 - width), S0 * (1 + width), 500)
    expiry = np.asarray(strategy.payoff(S))
    start = np.asarray(strategy.pnl(S, 0.0, r, sigma, q))
    ymin = min(expiry.min(), start.min())
    ymax = max(expiry.max(), start.max())
    pad = 0.12 * (ymax - ymin)

    frames = []
    for d in days_left:
        t = strategy.expiry_T - d / DAYS_PER_YEAR
        y = np.asarray(strategy.pnl(S, t, r, sigma, q))
        g = strategy.greeks(S0, t, r, sigma, q)
        value_now = float(strategy.pnl(S0, t, r, sigma, q))

        fig, ax = plt.subplots(figsize=size, dpi=dpi)
        ax.plot(S, expiry, color=COLORS["muted"], lw=1.2, ls=(0, (4, 3)), label="payoff at expiry")
        ax.fill_between(S, y, 0, where=y >= 0, color=COLORS["up"], alpha=0.18, lw=0)
        ax.fill_between(S, y, 0, where=y < 0, color=COLORS["down"], alpha=0.18, lw=0)
        ax.plot(S, y, color=COLORS["accent"], lw=2.4, label="P&L today (BSM)")
        ax.plot([S0], [value_now], "o", ms=8, color=COLORS["accent"], mec=COLORS["panel"], mew=2, zorder=5)
        ax.axhline(0, color=COLORS["muted"], lw=0.8)
        ax.axvline(S0, color=COLORS["grid"], lw=1.0)
        ax.set_ylim(ymin - pad, ymax + pad)
        ax.set_xlim(S[0], S[-1])
        ax.yaxis.set_major_formatter(_rupees)
        ax.xaxis.set_major_formatter(lambda x, _p: f"{x:,.0f}")
        ax.set_xlabel("Nifty-style index level")
        ax.set_ylabel("P&L per lot")
        ax.set_title(f"{strategy.name} at {strategy.strikes[0]:,.0f}: time decay into the payoff")
        ax.legend(loc="upper left")

        box = (f"days left  {d:5.1f}\n"
               f"theta/day  {_rupees(g['theta'])}\n"
               f"P&L @ spot {_rupees(value_now)}")
        ax.text(0.985, 0.95, box, transform=ax.transAxes, ha="right", va="top", fontsize=10,
                color=COLORS["text"], family=FONT,
                bbox=dict(boxstyle="round,pad=0.5", fc=COLORS["bg"], ec=COLORS["accent"], lw=1))
        add_footnote(fig, "Model output · illustrative inputs · not market data")
        fig.tight_layout(rect=(0, 0.03, 1, 1))

        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=dpi)
        plt.close(fig)
        buf.seek(0)
        frames.append(Image.open(buf).convert("RGB"))
    frames.extend([frames[-1]] * hold)
    return frames


def save_gif(frames: list, path: str, frame_ms: int = 90, last_ms: int = 1400) -> None:
    """Write frames as a looping GIF with a shared adaptive palette (keeps the file small)."""
    from PIL import Image

    base = frames[len(frames) // 2].quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    pal_frames = [f.quantize(palette=base, dither=Image.Dither.NONE) for f in frames]
    durations = [frame_ms] * len(pal_frames)
    durations[-1] = last_ms
    pal_frames[0].save(path, save_all=True, append_images=pal_frames[1:], duration=durations,
                       loop=0, optimize=True, disposal=1)
