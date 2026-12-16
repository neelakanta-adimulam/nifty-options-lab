"""Load the SIMULATED sample chain, imply vols, fit smiles and print the surface summary."""

from pathlib import Path

from optionslab.chain import add_implied_vols, build_surface, load_chain

path = Path(__file__).resolve().parents[1] / "data" / "sample" / "nifty_style_chain_simulated.csv"
chain = add_implied_vols(load_chain(path))
print(chain[["expiry", "strike", "kind", "mid", "iv"]].head(6).to_string(index=False))

surface = build_surface(chain)
print("\nfitted smiles  iv(k) = a + b k + c k^2,  k = ln(K/F)")
for fit in surface.fits:
    print(f"  {fit.expiry:%Y-%m-%d}  a={fit.a:.4f}  b={fit.b:+.4f}  c={fit.c:+.4f}  rmse={fit.rmse:.1e}  n={fit.n}")
