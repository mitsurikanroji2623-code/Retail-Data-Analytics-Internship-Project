from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class KPISet:
    revenue: float
    transactions: int
    units: int
    average_order_value: float
    average_discount: float


def calculate_kpis(data: pd.DataFrame) -> KPISet:
    if data.empty:
        return KPISet(0.0, 0, 0, 0.0, 0.0)
    transactions = int(data["Transaction_ID"].nunique())
    revenue = float(data["Sales_Amount"].sum())
    return KPISet(
        revenue=revenue,
        transactions=transactions,
        units=int(data["Units_Sold"].sum()),
        average_order_value=revenue / transactions if transactions else 0.0,
        average_discount=float(data["Discount_Pct"].mean()),
    )


def percentage_delta(current: float, previous: float) -> float | None:
    if previous == 0 or np.isnan(previous):
        return None
    return ((current - previous) / abs(previous)) * 100.0


def percentage_point_delta(current: float, previous: float) -> float | None:
    if np.isnan(previous):
        return None
    return current - previous


def choose_time_grain(start_date: pd.Timestamp, end_date: pd.Timestamp) -> str:
    days = max(1, (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days + 1)
    if days <= 45:
        return "D"
    if days <= 180:
        return "W-MON"
    return "MS"


def revenue_trend(
    data: pd.DataFrame, start_date: pd.Timestamp, end_date: pd.Timestamp
) -> pd.DataFrame:
    grain = choose_time_grain(start_date, end_date)
    trend = (
        data.set_index("Sale_Date")
        .resample(grain)
        .agg(Revenue=("Sales_Amount", "sum"), Transactions=("Transaction_ID", "nunique"))
        .reset_index()
    )
    trend["Average_Order_Value"] = np.where(
        trend["Transactions"] > 0,
        trend["Revenue"] / trend["Transactions"],
        0,
    )
    return trend


def category_summary(data: pd.DataFrame) -> pd.DataFrame:
    summary = (
        data.groupby("Product_Category", as_index=False)
        .agg(
            Revenue=("Sales_Amount", "sum"),
            Units=("Units_Sold", "sum"),
            Transactions=("Transaction_ID", "nunique"),
            Average_Discount=("Discount_Pct", "mean"),
            Average_Inventory=("Inventory_Level", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )
    total = summary["Revenue"].sum()
    summary["Revenue_Share_Pct"] = np.where(total > 0, summary["Revenue"] / total * 100, 0)
    summary["Average_Order_Value"] = np.where(
        summary["Transactions"] > 0,
        summary["Revenue"] / summary["Transactions"],
        0,
    )
    return summary


def store_scorecard(data: pd.DataFrame) -> pd.DataFrame:
    scorecard = (
        data.groupby(["Store_ID", "Region"], as_index=False)
        .agg(
            Revenue=("Sales_Amount", "sum"),
            Units=("Units_Sold", "sum"),
            Transactions=("Transaction_ID", "nunique"),
            Average_Inventory=("Inventory_Level", "mean"),
            Total_Footfall=("Store_Footfall", "sum"),
            Audit_Attention_Rate=("Audit_Attention", "mean"),
        )
    )
    scorecard["Revenue_Per_Footfall"] = np.where(
        scorecard["Total_Footfall"] > 0,
        scorecard["Revenue"] / scorecard["Total_Footfall"],
        0,
    )
    scorecard["Average_Order_Value"] = np.where(
        scorecard["Transactions"] > 0,
        scorecard["Revenue"] / scorecard["Transactions"],
        0,
    )
    scorecard["Audit_Attention_Rate"] *= 100
    return scorecard.sort_values("Revenue", ascending=False)


def promotion_summary(data: pd.DataFrame) -> pd.DataFrame:
    summary = (
        data.groupby("Promotion_Type", as_index=False)
        .agg(
            Revenue=("Sales_Amount", "sum"),
            Average_Transaction=("Sales_Amount", "mean"),
            Transactions=("Transaction_ID", "nunique"),
            Units=("Units_Sold", "sum"),
            Average_Discount=("Discount_Pct", "mean"),
        )
        .sort_values("Revenue", ascending=False)
    )
    no_promo = summary.loc[
        summary["Promotion_Type"].str.lower().eq("no promo"), "Average_Transaction"
    ]
    baseline = float(no_promo.iloc[0]) if not no_promo.empty else np.nan
    summary["Observed_AOV_Uplift_Pct"] = np.where(
        baseline > 0,
        (summary["Average_Transaction"] - baseline) / baseline * 100,
        np.nan,
    )
    return summary


def operational_signals(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return data.copy()
    high_units = data["Units_Sold"].quantile(0.75)
    low_units = data["Units_Sold"].quantile(0.25)
    high_inventory = data["Inventory_Level"].quantile(0.75)
    low_inventory = data["Inventory_Level"].quantile(0.25)

    signals = data.copy()
    conditions = [
        (signals["Units_Sold"] >= high_units) & (signals["Inventory_Level"] <= low_inventory),
        (signals["Units_Sold"] <= low_units) & (signals["Inventory_Level"] >= high_inventory),
        signals["Audit_Attention"],
    ]
    labels = [
        "High demand / low inventory",
        "Low demand / high inventory",
        "Audit follow-up required",
    ]
    signals["Signal"] = np.select(conditions, labels, default="Normal")
    return signals.loc[signals["Signal"] != "Normal", [
        "Sale_Date",
        "Transaction_ID",
        "Store_ID",
        "Region",
        "Product_Category",
        "Units_Sold",
        "Inventory_Level",
        "Sales_Amount",
        "Internal_Audit_Remark",
        "Signal",
    ]].sort_values(["Signal", "Sales_Amount"], ascending=[True, False])


def executive_insights(data: pd.DataFrame) -> list[str]:
    if data.empty:
        return []

    category = data.groupby("Product_Category")["Sales_Amount"].sum().sort_values(ascending=False)
    region = data.groupby("Region")["Sales_Amount"].sum().sort_values(ascending=False)
    store = data.groupby("Store_ID")["Sales_Amount"].sum().sort_values(ascending=False)
    channel = data.groupby("Sales_Channel")["Sales_Amount"].sum().sort_values(ascending=False)
    promo = data.groupby("Promotion_Type")["Sales_Amount"].mean().sort_values(ascending=False)

    online_share = (
        data.loc[data["Sales_Channel"].str.lower().eq("online"), "Sales_Amount"].sum()
        / data["Sales_Amount"].sum()
        * 100
    )
    holiday_aov = data.groupby("Holiday_Flag")["Sales_Amount"].mean()
    holiday_text = "Holiday comparison unavailable."
    if {"Yes", "No"}.issubset(set(holiday_aov.index)) and holiday_aov.loc["No"] != 0:
        uplift = (holiday_aov.loc["Yes"] - holiday_aov.loc["No"]) / holiday_aov.loc["No"] * 100
        holiday_text = f"Holiday transactions show an observed AOV difference of {uplift:+.1f}% versus non-holidays."

    return [
        f"{category.index[0]} is the leading category with ₹{category.iloc[0]:,.0f} in revenue.",
        f"{region.index[0]} is the strongest region, while {store.index[0]} is the top store by revenue.",
        f"{channel.index[0]} is the leading channel; online revenue represents {online_share:.1f}% of selected revenue.",
        f"{promo.index[0]} has the highest observed average transaction value among promotion types.",
        holiday_text,
    ]
