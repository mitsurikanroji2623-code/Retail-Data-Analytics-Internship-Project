from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Union

import numpy as np
import pandas as pd

FileSource = Union[str, Path, BinaryIO]

REQUIRED_COLUMNS = {
    "Transaction_ID",
    "Sale_Date",
    "Store_ID",
    "Region",
    "Product_Category",
    "Units_Sold",
    "Unit_Price",
    "Discount_Pct",
    "Sales_Amount",
    "Promotion_Type",
    "Payment_Method",
    "Sales_Channel",
    "Holiday_Flag",
    "Store_Footfall",
    "Online_Orders",
    "Inventory_Level",
    "Internal_Audit_Remark",
}

NUMERIC_COLUMNS = [
    "Units_Sold",
    "Unit_Price",
    "Discount_Pct",
    "Sales_Amount",
    "Store_Footfall",
    "Online_Orders",
    "Inventory_Level",
]


@dataclass(frozen=True)
class DataQualityReport:
    source_rows: int
    source_columns: int
    duplicate_rows: int
    missing_cells: int
    invalid_dates: int
    invalid_sales_values: int
    rows_after_cleaning: int

    @property
    def removed_rows(self) -> int:
        return self.source_rows - self.rows_after_cleaning

    @property
    def quality_score(self) -> float:
        if self.source_rows == 0 or self.source_columns == 0:
            return 0.0
        total_cells = self.source_rows * self.source_columns
        issue_rate = (
            self.missing_cells
            + self.duplicate_rows * self.source_columns
            + self.invalid_dates
            + self.invalid_sales_values
        ) / total_cells
        return max(0.0, min(100.0, 100.0 * (1.0 - issue_rate)))


def _currency_to_number(series: pd.Series) -> pd.Series:
    cleaned = (
        series.astype(str)
        .str.replace("₹", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def validate_schema(data: pd.DataFrame) -> None:
    missing = sorted(REQUIRED_COLUMNS.difference(data.columns))
    if missing:
        raise ValueError(
            "The CSV is missing required columns: " + ", ".join(missing)
        )


def load_and_prepare_data(file_source: FileSource) -> tuple[pd.DataFrame, DataQualityReport]:
    """Load, validate, clean and enrich the retail transaction dataset."""
    raw = pd.read_csv(file_source, encoding="utf-8-sig")
    raw.columns = raw.columns.astype(str).str.strip()
    validate_schema(raw)

    source_rows, source_columns = raw.shape
    duplicate_rows = int(raw.duplicated().sum())
    missing_cells = int(raw.isna().sum().sum())

    data = raw.copy()
    data["Sale_Date"] = pd.to_datetime(data["Sale_Date"], errors="coerce")
    data["Unit_Price"] = _currency_to_number(data["Unit_Price"])

    for column in [c for c in NUMERIC_COLUMNS if c != "Unit_Price"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    invalid_dates = int(data["Sale_Date"].isna().sum())
    invalid_sales_values = int(data["Sales_Amount"].isna().sum())

    data = data.drop_duplicates().copy()
    data = data.dropna(
        subset=["Transaction_ID", "Sale_Date", "Sales_Amount", "Units_Sold"]
    ).copy()

    string_columns = sorted(REQUIRED_COLUMNS.difference(NUMERIC_COLUMNS).difference({"Sale_Date"}))
    for column in string_columns:
        data[column] = data[column].astype(str).str.strip()

    # Business-friendly derived fields. Sales_Amount is treated as recognised revenue.
    data["Gross_Sales_Estimate"] = data["Units_Sold"] * data["Unit_Price"]
    data["Estimated_Discount_Value"] = (
        data["Gross_Sales_Estimate"] - data["Sales_Amount"]
    ).clip(lower=0)
    data["Month_Start"] = data["Sale_Date"].dt.to_period("M").dt.to_timestamp()
    data["Year_Month"] = data["Sale_Date"].dt.to_period("M").astype(str)
    data["Quarter"] = data["Sale_Date"].dt.to_period("Q").astype(str)
    data["Day_Name"] = data["Sale_Date"].dt.day_name()
    data["Is_Holiday"] = data["Holiday_Flag"].str.lower().eq("yes")
    data["Has_Promotion"] = ~data["Promotion_Type"].str.lower().eq("no promo")
    data["Audit_Attention"] = ~data["Internal_Audit_Remark"].str.lower().eq("no issues")
    data["Revenue_Per_Unit"] = np.where(
        data["Units_Sold"] > 0,
        data["Sales_Amount"] / data["Units_Sold"],
        np.nan,
    )
    data["Inventory_To_Units"] = np.where(
        data["Units_Sold"] > 0,
        data["Inventory_Level"] / data["Units_Sold"],
        np.nan,
    )

    report = DataQualityReport(
        source_rows=source_rows,
        source_columns=source_columns,
        duplicate_rows=duplicate_rows,
        missing_cells=missing_cells,
        invalid_dates=invalid_dates,
        invalid_sales_values=invalid_sales_values,
        rows_after_cleaning=len(data),
    )
    return data.sort_values("Sale_Date").reset_index(drop=True), report


def apply_dimension_filters(
    data: pd.DataFrame,
    regions: list[str],
    categories: list[str],
    channels: list[str],
    stores: list[str],
    promotions: list[str],
) -> pd.DataFrame:
    mask = (
        data["Region"].isin(regions)
        & data["Product_Category"].isin(categories)
        & data["Sales_Channel"].isin(channels)
        & data["Store_ID"].isin(stores)
        & data["Promotion_Type"].isin(promotions)
    )
    return data.loc[mask].copy()


def apply_date_filter(
    data: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp
) -> pd.DataFrame:
    start = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    return data.loc[data["Sale_Date"].between(start, end)].copy()
