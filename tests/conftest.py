from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def sample_csv() -> Path:
    return ROOT / "data" / "sample" / "nifty_style_chain_simulated.csv"
