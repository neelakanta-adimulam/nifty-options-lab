"""Print expiry profiles for the built-in strategies (illustrative inputs)."""

from optionslab import bull_call_spread, iron_condor, long_straddle, protective_put, short_strangle

S, r, q, vol, T = 24_000, 0.065, 0.012, 0.13, 30 / 365
LOT = 65  # set this to the exchange's current lot size

books = [
    long_straddle(24_000, T, lot_size=LOT),
    short_strangle(23_400, 24_600, T, lot_size=LOT),
    bull_call_spread(24_000, 24_400, T, lot_size=LOT),
    iron_condor(23_300, 23_600, 24_400, 24_700, T, lot_size=LOT),
    protective_put(23_600, T, lot_size=LOT),
]
for strat in books:
    print(strat.with_model_premiums(S, r, vol, q).describe(), end="\n\n")
