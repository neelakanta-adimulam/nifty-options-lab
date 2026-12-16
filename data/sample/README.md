# Sample data (simulated)

`nifty_style_chain_simulated.csv` is a **simulated** option chain for an index-like
underlying. It is not market data and does not describe any real trading day.

- Spot 24,035.40, rate 6.5%, dividend yield 1.2% (all illustrative).
- Three expiries, calls and puts, strikes every 50 (near expiry) or 100 points.
- Prices are Black-Scholes-Merton prices on a known quadratic smile in log-moneyness
  (`optionslab.sample.TRUE_SMILES`), rounded to a 0.05 tick, with a small symmetric
  bid/ask spread. `last` is the mid plus about 1% noise.
- Options worth less than 0.50 are dropped.

Regenerate it with:

```bash
python scripts/make_sample_data.py
```

To work with a real chain, see `scripts/fetch_data.py` (yfinance for US tickers,
manual CSV export for NSE). Real files go to `data/raw/`, which git ignores.
