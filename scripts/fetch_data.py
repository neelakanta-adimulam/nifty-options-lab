"""Get a REAL option chain into the CSV format optionslab reads. Run this on your own machine.

Two routes:

1. US-listed tickers via yfinance (``pip install yfinance``)::

       python scripts/fetch_data.py yfinance SPY --expiries 3

   This calls ``yfinance.Ticker(...).option_chain(expiry)`` for the next few
   expiries and writes ``data/raw/<TICKER>_chain.csv``. Rate and dividend yield
   are not in that feed: pass ``--rate`` and ``--div`` yourself.

2. NSE (Nifty, Bank Nifty) by manual export. This script does NOT scrape NSE.
   NSE's site terms restrict automated access, so download the chain yourself:

   * Open the option chain page on nseindia.com, pick the symbol and expiry,
     and use the page's download (CSV) link. Repeat for each expiry you want.
   * Then convert each file::

         python scripts/fetch_data.py nse-csv path/to/export.csv \
             --expiry 2027-01-28 --spot 24050.5 --quote-date 2027-01-05 --rate 0.065 --div 0.012

   NSE's export layout has changed over the years (calls on the left, puts on
   the right, strike in the middle, with repeated column names). The converter
   finds the STRIKE column, then the nearest BID / ASK / LTP columns on each
   side of it (also accepts "BID PRICE" / "ASK PRICE"). Check the result
   before using it.

Output columns: quote_date, expiry, strike, type, bid, ask, last, spot, r, q.
"""

from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
COLUMNS = ["quote_date", "expiry", "strike", "type", "bid", "ask", "last", "spot", "r", "q"]


def from_yfinance(ticker: str, n_expiries: int, rate: float, div: float) -> pd.DataFrame:
    import yfinance as yf  # imported here so the package does not depend on it

    tk = yf.Ticker(ticker)
    hist = tk.history(period="5d")
    if hist.empty:
        raise SystemExit(f"no price history for {ticker}")
    spot = float(hist["Close"].iloc[-1])
    today = dt.date.today().isoformat()
    frames = []
    for expiry in tk.options[:n_expiries]:
        oc = tk.option_chain(expiry)
        for side, df in (("call", oc.calls), ("put", oc.puts)):
            frames.append(pd.DataFrame({
                "quote_date": today,
                "expiry": expiry,
                "strike": df["strike"],
                "type": side,
                "bid": df["bid"],
                "ask": df["ask"],
                "last": df["lastPrice"],
                "spot": spot,
                "r": rate,
                "q": div,
            }))
    return pd.concat(frames, ignore_index=True)[COLUMNS]


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.strip().replace({"-": None, "": None}),
                         errors="coerce")


def from_nse_csv(path: str, expiry: str, spot: float, quote_date: str, rate: float, div: float) -> pd.DataFrame:
    """Convert an NSE option-chain CSV export (one expiry) into optionslab's format."""
    raw = pd.read_csv(path, header=None, dtype=str)
    # Find the header row that contains "STRIKE".
    header_row = next(i for i in range(min(5, len(raw)))
                      if raw.iloc[i].fillna("").astype(str).str.upper().str.contains("STRIKE").any())
    header = raw.iloc[header_row].fillna("").astype(str).str.upper().str.strip().tolist()
    body = raw.iloc[header_row + 1:].reset_index(drop=True)
    k_col = next(i for i, h in enumerate(header) if "STRIKE" in h)

    def nearest(names: tuple[str, ...], side: str) -> int:
        idx = [i for i, h in enumerate(header) if h in names]
        idx = [i for i in idx if (i < k_col if side == "call" else i > k_col)]
        if not idx:
            raise SystemExit(f"could not find {names[0]} for {side}s in {path}; check the export layout")
        return min(idx, key=lambda i: abs(i - k_col))

    strikes = _num(body[k_col])
    frames = []
    for side in ("call", "put"):
        bid = _num(body[nearest(("BID PRICE", "BID"), side)])
        ask = _num(body[nearest(("ASK PRICE", "ASK"), side)])
        ltp = _num(body[nearest(("LTP", "LAST PRICE"), side)])
        frames.append(pd.DataFrame({
            "quote_date": quote_date, "expiry": expiry, "strike": strikes, "type": side,
            "bid": bid, "ask": ask, "last": ltp, "spot": spot, "r": rate, "q": div,
        }))
    out = pd.concat(frames, ignore_index=True).dropna(subset=["strike"])
    return out[(out["bid"].fillna(0) > 0) | (out["last"].fillna(0) > 0)][COLUMNS]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    y = sub.add_parser("yfinance", help="US-listed ticker via yfinance")
    y.add_argument("ticker")
    y.add_argument("--expiries", type=int, default=3)
    y.add_argument("--rate", type=float, default=0.04)
    y.add_argument("--div", type=float, default=0.013)
    n = sub.add_parser("nse-csv", help="convert a manually downloaded NSE option-chain CSV")
    n.add_argument("path")
    n.add_argument("--expiry", required=True)
    n.add_argument("--spot", type=float, required=True)
    n.add_argument("--quote-date", default=dt.date.today().isoformat())
    n.add_argument("--rate", type=float, default=0.065)
    n.add_argument("--div", type=float, default=0.012)
    a = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    if a.cmd == "yfinance":
        df = from_yfinance(a.ticker, a.expiries, a.rate, a.div)
        out = RAW / f"{a.ticker.upper()}_chain.csv"
    else:
        df = from_nse_csv(a.path, a.expiry, a.spot, a.quote_date, a.rate, a.div)
        out = RAW / f"nse_chain_{a.expiry}.csv"
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows -> {out}")
    print("load it with: optionslab.load_chain(path)")


if __name__ == "__main__":
    main()
