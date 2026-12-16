"""Price one Nifty-style option four ways and invert its price back to a vol."""

from optionslab import bsm, crr_price, greeks, implied_vol, mc_price

S, K, T, r, q, vol = 24_000, 24_000, 30 / 365, 0.065, 0.012, 0.13

g = greeks(S, K, T, r, vol, q, "call")
print(f"BSM call      {g.price:9.2f}")
print(f"delta {g.delta:.3f} | gamma {g.gamma:.6f} | vega/pt {g.vega_point:.2f} | theta/day {g.theta_day:.2f}")
print(f"CRR (1000)    {crr_price(S, K, T, r, vol, q, 'call', steps=1000):9.2f}")
mc = mc_price(S, K, T, r, vol, q, "call", n_paths=200_000, control_variate=True, seed=42)
print(f"Monte Carlo   {mc.price:9.2f} +/- {mc.std_error:.2f}")
print(f"implied vol   {implied_vol(g.price, S, K, T, r, q, 'call'):.4f}")
print(f"put (BSM)     {bsm.price(S, K, T, r, vol, q, 'put'):9.2f}")
