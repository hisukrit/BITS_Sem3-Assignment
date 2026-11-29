"""Unit tests for preprocessing helpers."""
import pandas as pd

from src.data.preprocessing import preprocess


def test_preprocess_imputes_and_normalizes():
    df = pd.DataFrame(
        {
            "ID": [1, 2, 3],
            "LIMIT_BAL": [1000.0, None, 3000.0],
            "default": [0, 1, 0],
        }
    )
    out, report = preprocess(df)
    assert out["LIMIT_BAL"].isna().sum() == 0
    assert report["missing_total"] >= 1
    assert out["LIMIT_BAL"].max() <= 1.0
    assert out["LIMIT_BAL"].min() >= 0.0