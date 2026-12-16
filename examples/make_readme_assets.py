"""Regenerate every image and the hero GIF used in README.md.

    python examples/make_readme_assets.py

Inputs are illustrative (spot 24,000, vol 13%, r 6.5%, q 1.2%) and the smile
charts use the SIMULATED sample chain in data/sample/.
"""

from __future__ import annotations

from pathlib import Path

from optionslab import iron_condor, long_straddle
from optionslab.chain import add_implied_vols, build_surface, load_chain
from optionslab.plotting import (
    convergence_chart,
    exercise_boundary_chart,
    greeks_panels,
    payoff_chart,
    save,
    save_gif,
    smile_chart,
    surface_heatmap,
    time_decay_frames,
)

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
SAMPLE = ROOT / "data" / "sample" / "nifty_style_chain_simulated.csv"

SPOT, R, Q, VOL = 24_000.0, 0.065, 0.012, 0.13


def main() -> None:
    ASSETS.mkdir(exist_ok=True)

    # Hero: a 30-day ATM long straddle decaying into its payoff.
    straddle = long_straddle(24_000, 30 / 365).with_model_premiums(SPOT, R, VOL, Q)
    frames = time_decay_frames(straddle, SPOT, R, VOL, Q, n_frames=56, hold=6)
    save_gif(frames, str(ASSETS / "hero.gif"))

    condor = iron_condor(23_300, 23_600, 24_400, 24_700, 30 / 365).with_model_premiums(SPOT, R, VOL, Q)
    save(payoff_chart(condor, SPOT, R, VOL, Q, days_left=[30, 10],
                      footnote="Model output · illustrative inputs"), str(ASSETS / "payoff_iron_condor.png"))

    save(greeks_panels(24_000, R, VOL, Q, "call", days=(60, 20, 5), width=0.07), str(ASSETS / "greeks.png"))

    chain = add_implied_vols(load_chain(SAMPLE))
    surface = build_surface(chain)
    save(smile_chart(surface), str(ASSETS / "smile.png"))
    save(surface_heatmap(surface), str(ASSETS / "iv_surface.png"))

    save(convergence_chart(100, 100, 1.0, 0.05, 0.2, 0.0, "call", max_steps=300),
         str(ASSETS / "binomial_convergence.png"))
    save(exercise_boundary_chart(100, 1.0, 0.08, sigmas=(0.15, 0.25, 0.35), steps=1500),
         str(ASSETS / "exercise_boundary.png"))

    for p in sorted(ASSETS.iterdir()):
        print(f"{p.name:28s} {p.stat().st_size / 1024:8.1f} KB")


if __name__ == "__main__":
    main()
