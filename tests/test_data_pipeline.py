import numpy as np
import pandas as pd
import pytest

from data_pipeline import (
    build_full_dataset,
    build_return_rate,
    build_rfm,
    clean_data,
    get_purchases_only,
    load_data,
)


def sample_data():
    """Create a small dataset for pipeline tests."""
    return pd.DataFrame({
        "Invoice": [
            "500001", "500001", "500002",
            "C500003", "500004", "500005",
        ],
        "Customer ID": [
            1001, 1001, 1002, 1001, np.nan, 1002,
        ],
        "InvoiceDate": pd.to_datetime([
            "2010-12-01",
            "2010-12-01",
            "2010-12-02",
            "2010-12-03",
            "2010-12-04",
            "2010-12-05",
        ]),
        "Quantity": [10, 5, 20, -3, 10, 0],
        "Price": [2, 4, 3, 2, 5, 10],
    })


# --------------------------------------------------
# load_data tests
# --------------------------------------------------

def test_load_data_reads_and_combines_excel_sheets(
    tmp_path, monkeypatch
):
    file_path = tmp_path / "retail.xlsx"
    file_path.touch()

    sheet1 = sample_data().iloc[:3].copy()
    sheet2 = sample_data().iloc[3:].copy()

    monkeypatch.setattr(
        pd,
        "read_excel",
        lambda *args, **kwargs: {
            "Year 1": sheet1,
            "Year 2": sheet2,
        },
    )

    result = load_data(str(file_path))

    assert len(result) == 6
    assert set(result.columns) == set(sample_data().columns)


def test_load_data_raises_when_file_does_not_exist(tmp_path):
    missing_path = tmp_path / "missing.xlsx"

    with pytest.raises(FileNotFoundError):
        load_data(str(missing_path))


def test_load_data_rejects_missing_required_columns(
    tmp_path, monkeypatch
):
    file_path = tmp_path / "invalid.xlsx"
    file_path.touch()

    invalid_data = pd.DataFrame({
        "Invoice": ["500001"],
        "Customer ID": [1001],
    })

    monkeypatch.setattr(
        pd,
        "read_excel",
        lambda *args, **kwargs: {"Sheet1": invalid_data},
    )

    with pytest.raises(ValueError, match="missing required"):
        load_data(str(file_path))


# --------------------------------------------------
# clean_data tests
# --------------------------------------------------

def test_clean_data_removes_missing_customer_ids():
    df = sample_data()

    result = clean_data(df)

    assert result["Customer ID"].notna().all()
    assert len(result) == 5
    assert pd.api.types.is_integer_dtype(
        result["Customer ID"]
    )


def test_clean_data_does_not_modify_original_dataframe():
    df = sample_data()
    original = df.copy(deep=True)

    clean_data(df)

    pd.testing.assert_frame_equal(df, original)


# --------------------------------------------------
# get_purchases_only tests
# --------------------------------------------------

def test_get_purchases_only_keeps_valid_purchases():
    df = clean_data(sample_data())

    result = get_purchases_only(df)

    assert (result["Quantity"] > 0).all()
    assert (result["Price"] > 0).all()
    assert "TotalPrice" in result.columns


def test_get_purchases_only_calculates_total_price():
    df = pd.DataFrame({
        "Customer ID": [1001, 1002],
        "Quantity": [10, 5],
        "Price": [2.5, 4.0],
    })

    result = get_purchases_only(df)

    assert result["TotalPrice"].tolist() == [25.0, 20.0]


def test_get_purchases_only_excludes_zero_and_negative_values():
    df = pd.DataFrame({
        "Customer ID": [1001, 1002, 1003, 1004],
        "Quantity": [10, 0, -5, 10],
        "Price": [2, 5, 2, 0],
    })

    result = get_purchases_only(df)

    assert len(result) == 1
    assert result.iloc[0]["Customer ID"] == 1001


# --------------------------------------------------
# build_rfm tests
# --------------------------------------------------

def test_build_rfm_calculates_customer_metrics():
    purchases = pd.DataFrame({
        "Customer ID": [1001, 1001, 1002],
        "Invoice": ["500001", "500002", "500003"],
        "InvoiceDate": pd.to_datetime([
            "2010-12-01",
            "2010-12-03",
            "2010-12-02",
        ]),
        "TotalPrice": [20.0, 30.0, 60.0],
    })

    result = build_rfm(purchases)

    customer = result.loc[
        result["Customer ID"] == 1001
    ].iloc[0]

    assert customer["Recency"] == 1
    assert customer["Frequency"] == 2
    assert customer["Monetary"] == pytest.approx(50.0)


def test_build_rfm_returns_one_row_per_customer():
    purchases = pd.DataFrame({
        "Customer ID": [1001, 1001, 1002],
        "Invoice": ["500001", "500002", "500003"],
        "InvoiceDate": pd.to_datetime([
            "2010-12-01",
            "2010-12-03",
            "2010-12-02",
        ]),
        "TotalPrice": [20.0, 30.0, 60.0],
    })

    result = build_rfm(purchases)

    assert len(result) == 2
    assert result["Customer ID"].nunique() == 2


def test_build_rfm_rejects_empty_dataframe():
    empty = pd.DataFrame(
        columns=[
            "Customer ID",
            "Invoice",
            "InvoiceDate",
            "TotalPrice",
        ]
    )

    with pytest.raises(ValueError, match="No purchase rows"):
        build_rfm(empty)


# --------------------------------------------------
# build_return_rate tests
# --------------------------------------------------

def test_return_rate_with_purchases_and_returns():
    df = pd.DataFrame({
        "Customer ID": [1001, 1001],
        "Invoice": ["500001", "C500002"],
        "Quantity": [100, -20],
        "Price": [10, 10],
    })

    result = build_return_rate(df)

    rate = result.loc[
        result["Customer ID"] == 1001, "Return_Rate"
    ].iloc[0]

    assert rate == pytest.approx(0.20)


def test_return_rate_without_returns():
    df = pd.DataFrame({
        "Customer ID": [1002],
        "Invoice": ["500003"],
        "Quantity": [50],
        "Price": [10],
    })

    result = build_return_rate(df)

    rate = result.loc[
        result["Customer ID"] == 1002, "Return_Rate"
    ].iloc[0]

    assert rate == 0


def test_return_rate_is_capped_at_100_percent():
    # Returning more than was bought in the window means the items were
    # bought before the data starts; cap so a few customers cannot dominate
    # the clustering.
    df = pd.DataFrame({
        "Customer ID": [1003, 1003],
        "Invoice": ["500004", "C500005"],
        "Quantity": [10, -15],
        "Price": [10, 10],
    })

    result = build_return_rate(df)

    rate = result.loc[
        result["Customer ID"] == 1003, "Return_Rate"
    ].iloc[0]

    assert rate == pytest.approx(1.0)


def test_customer_with_returns_but_no_valid_purchases():
    df = pd.DataFrame({
        "Customer ID": [1004],
        "Invoice": ["C500006"],
        "Quantity": [-10],
        "Price": [10],
    })

    result = build_return_rate(df)

    rate = result.loc[
        result["Customer ID"] == 1004, "Return_Rate"
    ].iloc[0]

    assert rate == 0


def test_non_credit_negative_transactions_are_excluded():
    df = pd.DataFrame({
        "Customer ID": [1005, 1005],
        "Invoice": ["500007", "500008"],
        "Quantity": [100, -50],
        "Price": [10, 0],
    })

    result = build_return_rate(df)

    rate = result.loc[
        result["Customer ID"] == 1005, "Return_Rate"
    ].iloc[0]

    assert rate == 0


# --------------------------------------------------
# build_full_dataset integration test
# --------------------------------------------------

def test_build_full_dataset_end_to_end(tmp_path, monkeypatch):
    file_path = tmp_path / "retail.xlsx"
    file_path.touch()

    df = pd.DataFrame({
        "Invoice": [
            "500001",
            "500002",
            "C500003",
            "500004",
        ],
        "Customer ID": [1001, 1001, 1001, np.nan],
        "InvoiceDate": pd.to_datetime([
            "2010-12-01",
            "2010-12-03",
            "2010-12-04",
            "2010-12-05",
        ]),
        "Quantity": [10, 20, -5, 10],
        "Price": [2, 3, 2, 5],
    })

    monkeypatch.setattr(
        pd,
        "read_excel",
        lambda *args, **kwargs: {"Sheet1": df},
    )

    result = build_full_dataset(str(file_path))

    assert len(result) == 1
    assert result.iloc[0]["Customer ID"] == 1001
    assert result.iloc[0]["Recency"] == 1
    assert result.iloc[0]["Frequency"] == 2
    assert result.iloc[0]["Monetary"] == pytest.approx(80.0)
    assert result.iloc[0]["Return_Rate"] == pytest.approx(5 / 30)
    assert result.notna().all().all()
