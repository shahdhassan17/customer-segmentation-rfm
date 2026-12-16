"""
data_pipeline.py

Handles everything from raw Excel data to a clean RFM (+ Return Rate)
table. This is a refactor of the original notebook cells that load,
clean, and aggregate the Online Retail II dataset into small, testable,
independently-reusable functions.

Each function does exactly one step, so:
- you can unit-test cleaning logic without touching Excel I/O,
- you can swap the data source (e.g. a database instead of Excel) by
  only changing load_data(), and
- errors point you to the exact stage that failed, instead of a stack
  trace buried inside one giant function.
"""

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = {
    "Invoice",
    "Customer ID",
    "InvoiceDate",
    "Quantity",
    "Price",
}


def load_data(path: str) -> pd.DataFrame:
    """
    Read every sheet from the Excel file and combine them into one
    DataFrame.

    Raises:
        FileNotFoundError: if `path` doesn't exist, with a message that
            tells you exactly what to fix (this is the #1 setup error
            people hit when they clone the repo without the dataset).
        ValueError: if the file is missing columns the rest of the
            pipeline depends on.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Could not find the data file at '{path}'. "
            "Download 'Online Retail II' from the UCI ML Repository, "
            "place it in the project root, or point DATA_PATH (in your "
            ".env file) at wherever you saved it."
        )

    logger.info("Loading data from %s", path)
    sheets = pd.read_excel(file_path, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"The data file is missing required column(s): {sorted(missing)}. "
            f"Expected at least: {sorted(REQUIRED_COLUMNS)}."
        )

    logger.info("Loaded %d raw rows across %d sheet(s)", len(df), len(sheets))
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows without a Customer ID — they can't be attributed to a customer."""
    before = len(df)
    df_clean = df.dropna(subset=["Customer ID"]).copy()
    df_clean["Customer ID"] = df_clean["Customer ID"].astype(int)
    logger.info(
        "Dropped %d row(s) without a Customer ID (%d remaining)",
        before - len(df_clean),
        len(df_clean),
    )
    return df_clean


def get_purchases_only(df_clean: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only genuine purchase transactions:
    - Quantity > 0 (excludes cancellations / returns)
    - Price > 0 (excludes invalid or free entries)
    """
    purchases = df_clean[(df_clean["Quantity"] > 0) & (df_clean["Price"] > 0)].copy()
    purchases["TotalPrice"] = purchases["Quantity"] * purchases["Price"]
    logger.info("%d purchase-only rows after filtering", len(purchases))
    return purchases


def build_rfm(purchases: pd.DataFrame) -> pd.DataFrame:
    """Aggregate purchase data at the customer level into Recency/Frequency/Monetary."""
    if purchases.empty:
        raise ValueError("No purchase rows left to build RFM from — check the source data.")

    reference_date = purchases["InvoiceDate"].max() + pd.Timedelta(days=1)

    rfm = (
        purchases.groupby("Customer ID")
        .agg(
            Recency=("InvoiceDate", lambda x: (reference_date - x.max()).days),
            Frequency=("Invoice", "nunique"),
            Monetary=("TotalPrice", "sum"),
        )
        .reset_index()
    )
    return rfm



def build_return_rate(df_clean: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate customer-level return rate based on quantities.

    Return Rate = Returned Quantity / Purchased Quantity, capped at 1.0

    Purchases:
        Positive quantities with positive prices.

    Returns:
        Negative quantities from credit note invoices (Invoice starts with C).
    """

    df = df_clean.copy()

    df["Invoice"] = df["Invoice"].astype(str)
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    
    purchases = df[
        (df["Quantity"] > 0) &
        (df["Price"] > 0) &
        (df["Customer ID"].notna())
    ]

    purchased_quantity = (
        purchases.groupby("Customer ID")["Quantity"]
        .sum()
        .rename("Purchased_Quantity")
   )

    returns = df[
        (df["Invoice"].str.startswith("C")) &
        (df["Quantity"] < 0) &
        (df["Customer ID"].notna())
    ].copy()

    returns["Returned_Quantity"] = returns["Quantity"].abs()

    returned_quantity = (
        returns.groupby("Customer ID")["Returned_Quantity"]
        .sum()
        .rename("Returned_Quantity")
    )

    
    return_data = pd.concat(
        [purchased_quantity, returned_quantity],
        axis=1
    ).fillna(0)

    return_data["Return_Rate"] = (
        return_data["Returned_Quantity"] /
        return_data["Purchased_Quantity"].replace(0, float("nan"))
    ).fillna(0).clip(upper=1)  # returns of items bought before the data window can exceed 100%

    return return_data.reset_index()[["Customer ID", "Return_Rate"]]



def build_full_dataset(path: str) -> pd.DataFrame:
    """
    Run the full pipeline end to end: load -> clean -> RFM -> merge
    Return_Rate. This is the single entry point the API (or any other
    caller) needs.
    """
    df = load_data(path)
    df_clean = clean_data(df)

    purchases = get_purchases_only(df_clean)
    rfm = build_rfm(purchases)
    return_behavior = build_return_rate(df_clean)

    rfm_behavior = rfm.merge(return_behavior, on="Customer ID", how="left")
    rfm_behavior["Return_Rate"] = rfm_behavior["Return_Rate"].fillna(0)

    logger.info("Built RFM + Return_Rate table for %d customers", len(rfm_behavior))
    return rfm_behavior


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    data = build_full_dataset("online_retail_II.xlsx")
    print(data.shape)
    print(data.head())
