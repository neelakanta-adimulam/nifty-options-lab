import numpy as np
import pandas as pd
import pytest

from optionslab.chain import add_implied_vols, build_surface, fit_smile, load_chain, mid_price, smile
from optionslab.sample import TRUE_SMILES, make_illustrative_chain


def test_mid_price_fallbacks():
    mid = mid_price([10, 0, 12], [12, 5, 11], [11.5, 4.0, 11.2])
    assert mid.tolist() == [11.0, 4.0, 11.2]


def test_load_chain_columns(sample_csv):
    ch = load_chain(sample_csv)
    for col in ("kind", "T", "mid", "forward", "k"):
        assert col in ch.columns
    assert set(ch["kind"]) == {"call", "put"}
    assert ch["expiry"].nunique() == 3
    assert (ch["T"] > 0).all()


def test_load_chain_needs_valuation_date(sample_csv):
    raw = pd.read_csv(sample_csv, comment="#").drop(columns=["quote_date"])
    with pytest.raises(ValueError):
        load_chain(raw)
    ch = load_chain(raw, valuation_date="2026-12-16")
    assert len(ch) == len(raw)
    with pytest.raises(ValueError):
        load_chain(raw.drop(columns=["bid"]), valuation_date="2026-12-16")


def test_smile_recovery_from_sample_chain(sample_csv):
    ch = add_implied_vols(load_chain(sample_csv))
    assert ch["iv"].notna().all()
    surf = build_surface(ch)
    assert len(surf.fits) == 3
    for fit, truth in zip(surf.fits, TRUE_SMILES):
        assert fit.atm_vol == pytest.approx(truth.atm, abs=2e-3)
        assert fit.skew == pytest.approx(truth.skew, abs=0.02)
        assert fit.c == pytest.approx(truth.curv, abs=0.1)
        k = np.linspace(*surf.k_range, 11)
        assert np.max(np.abs(fit(k) - truth.iv(k))) < 2e-3
        assert fit.rmse < 2e-3


def test_otm_smile_has_one_quote_per_strike(sample_csv):
    sm = smile(load_chain(sample_csv))
    assert sm["strike"].is_unique
    assert (sm.loc[sm["kind"] == "put", "k"] < 0).all()


def test_surface_interpolation_hits_fits_and_is_positive(sample_csv):
    surf = build_surface(load_chain(sample_csv), weights="vega")
    for fit in surf.fits:
        assert surf.iv(0.0, fit.T) == pytest.approx(fit(0.0), abs=1e-12)
    kg, tg, iv = surf.grid(21, 15)
    assert iv.shape == (15, 21) and np.all(iv > 0)
    # Total variance at the money should rise with maturity.
    w = surf.iv(0.0, tg) ** 2 * tg
    assert np.all(np.diff(w) > 0)


def test_fit_smile_needs_three_points():
    with pytest.raises(ValueError):
        fit_smile([0.0, 0.1], [0.2, 0.2])


def test_generator_is_seeded():
    a, b = make_illustrative_chain(seed=3), make_illustrative_chain(seed=3)
    pd.testing.assert_frame_equal(a, b)
