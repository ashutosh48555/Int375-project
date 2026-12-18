import pytest

from defect_risk.data import SchemaError, load_dataset, validate


def test_dataset_loads_and_matches_schema():
    df = load_dataset()
    assert len(df) == 3240
    assert set(df["DefectStatus"].unique()) == {0, 1}


def test_missing_column_rejected(raw_df):
    with pytest.raises(SchemaError, match="Missing columns"):
        validate(raw_df.drop(columns="DefectRate"))


def test_out_of_range_rejected(raw_df):
    bad = raw_df.copy()
    bad.loc[0, "QualityScore"] = 150
    with pytest.raises(SchemaError, match="QualityScore"):
        validate(bad)


def test_non_numeric_rejected(raw_df):
    bad = raw_df.copy().astype({"ProductionVolume": object})
    bad.loc[0, "ProductionVolume"] = "lots"
    with pytest.raises(SchemaError, match="Null or non-numeric"):
        validate(bad)
