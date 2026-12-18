import pandas as pd
import pytest

from defect_risk.config import DATA_PATH, RAW_FEATURES


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    return pd.read_csv(DATA_PATH)


@pytest.fixture
def batch(raw_df) -> dict:
    return raw_df[RAW_FEATURES].iloc[0].to_dict()
