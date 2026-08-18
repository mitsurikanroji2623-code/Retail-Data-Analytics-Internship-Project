from __future__ import annotations

import os
from pathlib import Path
from textwrap import dedent

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.analytics import (
    calculate_kpis,
    category_summary,
    executive_insights,
    operational_signals,
    percentage_delta,
    percentage_point_delta,
    promotion_summary,
    revenue_trend,
    store_scorecard,
)
from src.data_processing import (
    apply_date_filter,
    apply_dimension_filters,
    load_and_prepare_data,
)
from src.auth import log_in, sign_up


st.set_page_config(
    page_title="Retail Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

DEFAULT_DATA_FILE = Path(__file__).parent / "Retail_Dataset_Rupees_4000_Clean.csv"


def render_auth_screen() -> None:
    """Render a futuristic centred login / sign-up screen and stop the script
    from proceeding further until the user is authenticated.

    This screen intentionally uses a fixed dark "glass" theme (instead of
    following Streamlit's light/dark toggle) so its contrast is guaranteed
    and never depends on which app theme the viewer has selected.
    """
    st.markdown(
        dedent("""\
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');

        /* Full-bleed dark, animated backdrop behind the login card */
        [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at 15% 15%, #10243F 0%, #050B14 45%, #030509 100%);
            background-attachment: fixed;
        }
        [data-testid="stHeader"] {background: transparent;}
        [data-testid="stSidebar"] {display: none;}
        [data-testid="stAppViewContainer"] * {
            font-family: 'Inter', sans-serif;
        }

        .auth-glow-wrap {
            position: relative;
            max-width: 430px;
            margin: 4vh auto 0 auto;
        }
        .auth-glow-wrap::before {
            content: "";
            position: absolute;
            inset: -2px;
            background: linear-gradient(135deg, #38BDF8, #818CF8, #38BDF8);
            background-size: 200% 200%;
            border-radius: 20px;
            filter: blur(14px);
            opacity: 0.55;
            animation: authGlow 6s ease-in-out infinite;
            z-index: 0;
        }
        @keyframes authGlow {
            0%, 100% {background-position: 0% 50%; opacity: 0.45;}
            50% {background-position: 100% 50%; opacity: 0.75;}
        }

        .auth-header {
            position: relative;
            z-index: 1;
            text-align: center;
            padding: 30px 26px 18px 26px;
        }
        .auth-header .auth-icon {
            font-size: 2.1rem;
            filter: drop-shadow(0 0 10px rgba(56, 189, 248, 0.7));
        }
        .auth-header h1 {
            margin: 10px 0 0 0;
            font-family: 'Space Grotesk', sans-serif;
            font-weight: 700;
            font-size: 1.55rem;
            background: linear-gradient(90deg, #7DD3FC, #A5B4FC 55%, #F0ABFC);
            -webkit-background-clip: text;
            background-clip: text;
            -webkit-text-fill-color: transparent;
            letter-spacing: 0.3px;
        }
        .auth-header p {
            margin: 8px 0 0 0;
            color: #94A3B8;
            font-size: 0.9rem;
        }

        div[data-testid="stForm"] {
            position: relative;
            z-index: 1;
            max-width: 430px;
            margin: 0 auto 4vh auto;
            background: rgba(15, 23, 42, 0.72);
            backdrop-filter: blur(18px);
            -webkit-backdrop-filter: blur(18px);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 18px;
            padding: 26px 26px 10px 26px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
        }

        div[data-testid="stTabs"] {max-width: 430px; margin: 0 auto; position: relative; z-index: 1;}
        div[data-testid="stTabs"] button[role="tab"] {
            color: #94A3B8;
            font-weight: 500;
        }
        div[data-testid="stTabs"] button[aria-selected="true"] {
            color: #E0F2FE !important;
        }
        div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
            background-color: #38BDF8;
            box-shadow: 0 0 8px rgba(56, 189, 248, 0.8);
        }
        div[data-testid="stTabs"] [data-baseweb="tab-border"] {
            background-color: rgba(148, 163, 184, 0.15);
        }

        /* Text inputs: dark glass field with light, always-legible text */
        div[data-testid="stForm"] label p {
            color: #CBD5E1 !important;
            font-size: 0.86rem;
            font-weight: 500;
        }
        div[data-testid="stForm"] input {
            background-color: rgba(2, 6, 23, 0.55) !important;
            color: #F1F5F9 !important;
            border: 1px solid rgba(148, 163, 184, 0.25) !important;
            border-radius: 9px !important;
        }
        div[data-testid="stForm"] input::placeholder {color: #64748B !important;}
        div[data-testid="stForm"] input:focus {
            border: 1px solid #38BDF8 !important;
            box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.22) !important;
        }
        div[data-testid="stForm"] [data-testid="stTextInput"] > div {
            background-color: transparent !important;
        }

        div[data-testid="stFormSubmitButton"] button {
            background: linear-gradient(100deg, #0EA5E9, #6366F1) !important;
            color: white !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            padding: 10px 0 !important;
            box-shadow: 0 4px 18px rgba(56, 189, 248, 0.35);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        div[data-testid="stFormSubmitButton"] button:hover {
            transform: translateY(-1px);
            box-shadow: 0 6px 22px rgba(99, 102, 241, 0.5);
        }
        div[data-testid="stFormSubmitButton"] button p {color: white !important;}

        div[data-testid="stForm"] [data-testid="stAlert"] {
            border-radius: 10px;
        }
        </style>
        <div class="auth-glow-wrap">
          <div class="auth-header">
            <span class="auth-icon">📊</span>
            <h1>Retail Intelligence Dashboard</h1>
            <p>Sign in to access the analytics dashboard</p>
          </div>
        </div>
        """),
        unsafe_allow_html=True,
    )

    login_tab, signup_tab = st.tabs(["Log In", "Sign Up"])

    with login_tab:
        with st.form("login_form"):
            username = st.text_input("Username")
            password = st.text_input("Password", type="password")
            submitted = st.form_submit_button("Log In", use_container_width=True)

        if submitted:
            success, result = log_in(username, password)
            if success:
                st.session_state.authenticated = True
                st.session_state.username = result
                st.rerun()
            else:
                st.error(result)

    with signup_tab:
        with st.form("signup_form"):
            new_username = st.text_input("Choose a username")
            new_password = st.text_input("Choose a password", type="password")
            confirm_password = st.text_input("Confirm password", type="password")
            signup_submitted = st.form_submit_button("Create Account", use_container_width=True)

        if signup_submitted:
            success, message = sign_up(new_username, new_password, confirm_password)
            if success:
                st.success(message + " Switch to the Log In tab to continue.")
            else:
                st.error(message)


if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    render_auth_screen()
    st.stop()


@st.cache_data(show_spinner=False)
def load_data(file_source):
    return load_and_prepare_data(file_source)


def inr(value: float, decimals: int = 0) -> str:
    return f"₹{value:,.{decimals}f}"


def pct(value: float, decimals: int = 1) -> str:
    return f"{value:,.{decimals}f}%"


def metric_delta(value: float | None, suffix: str = "%") -> str | None:
    if value is None or not np.isfinite(value):
        return None
    return f"{value:+.1f}{suffix}"


def style_figure(figure, height: int = 390):
    figure.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=55, b=20),
        legend_title_text="",
        hoverlabel=dict(namelength=-1),
    )
    return figure


def dataframe_for_display(data: pd.DataFrame) -> pd.DataFrame:
    display = data.copy()
    for column in display.columns:
        if pd.api.types.is_datetime64_any_dtype(display[column]):
            display[column] = display[column].dt.strftime("%d-%b-%Y")
    return display


def build_management_summary(data: pd.DataFrame, start_date, end_date) -> str:
    kpis = calculate_kpis(data)
    insights = executive_insights(data)
    lines = [
        "RETAIL SALES MANAGEMENT SUMMARY",
        "=" * 36,
        f"Reporting period: {pd.Timestamp(start_date):%d %b %Y} to {pd.Timestamp(end_date):%d %b %Y}",
        f"Revenue: {inr(kpis.revenue, 2)}",
        f"Transactions: {kpis.transactions:,}",
        f"Units sold: {kpis.units:,}",
        f"Average order value: {inr(kpis.average_order_value, 2)}",
        f"Average discount: {pct(kpis.average_discount, 2)}",
        "",
        "KEY OBSERVATIONS",
    ]
    lines.extend(f"- {item}" for item in insights)
    lines.extend(
        [
            "",
            "MANAGEMENT NOTE",
            "The findings are descriptive and indicate observed associations, not causal impact.",
        ]
    )
    return "\n".join(lines)


st.markdown(
    dedent("""\
    <style>
    .block-container {padding-top: 1.3rem; padding-bottom: 2rem;}

    /* Metric cards: pinned white "surface" cards. Text color is pinned to
       dark explicitly (not left to the theme default) so it stays readable
       whether the app is in light or dark mode. */
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E5E7EB;
        padding: 14px 16px;
        border-radius: 12px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 16px rgba(31, 78, 120, 0.14);
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"] {color: #0F2A44 !important;}
    [data-testid="stMetric"] [data-testid="stMetricLabel"] {color: #4B5A6B !important;}
    [data-testid="stMetric"] [data-testid="stMetricDelta"] {color: inherit;}

    .dashboard-header {
        background: linear-gradient(110deg, #153A5B, #286A9E 60%, #1F6FA6);
        color: white;
        padding: 22px 26px;
        border-radius: 14px;
        margin-bottom: 18px;
        box-shadow: 0 6px 22px rgba(21, 58, 91, 0.35);
    }
    .dashboard-header h1 {margin: 0; font-size: 2rem; letter-spacing: 0.2px;}
    .dashboard-header p {margin: 7px 0 0 0; opacity: 0.9;}

    /* Insight cards: pinned white surface + pinned dark text, same reasoning
       as the metric cards above. */
    .insight-card {
        background: #FFFFFF;
        color: #1F2937;
        border-left: 4px solid #1F4E78;
        border-radius: 8px;
        padding: 12px 15px;
        margin: 8px 0;
        border-top: 1px solid #E5E7EB;
        border-right: 1px solid #E5E7EB;
        border-bottom: 1px solid #E5E7EB;
    }

    /* Recommendation / management-insight boxes use light pastel
       backgrounds by design, so their text is pinned dark too. */
    .rec-card, .mgmt-insight-card {color: #1F2937;}
    .rec-card h4, .mgmt-insight-card h4 {color: #14202E; margin-top: 0;}

    /* This note sits directly on the app background, so it should adapt
       with the theme rather than being pinned. */
    .section-note {color: var(--text-color); opacity: 0.62; font-size: 0.92rem;}
    </style>
    """),
    unsafe_allow_html=True,
)

st.markdown(
    dedent("""\
    <div class="dashboard-header">
      <h1>Retail Intelligence Dashboard</h1>
      <p>Executive sales, product, store, promotion and inventory analytics</p>
    </div>
    """),
    unsafe_allow_html=True,
)

st.sidebar.markdown(f"**Logged in as:** {st.session_state.get('username', '')}")
if st.sidebar.button("Log out", use_container_width=True):
    st.session_state.authenticated = False
    st.session_state.pop("username", None)
    st.rerun()
st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader(
    "Upload retail CSV",
    type=["csv"],
    help="The uploaded file must follow the project data schema.",
)

try:
    data_source = uploaded_file if uploaded_file is not None else DEFAULT_DATA_FILE
    df, quality_report = load_data(data_source)
except Exception as error:
    st.error(f"The dataset could not be loaded. {error}")
    st.stop()

st.sidebar.markdown("### Dashboard filters")
minimum_date = df["Sale_Date"].min().date()
maximum_date = df["Sale_Date"].max().date()
default_start_date = max(
    minimum_date,
    (pd.Timestamp(maximum_date) - pd.Timedelta(days=89)).date(),
)
selected_dates = st.sidebar.date_input(
    "Reporting period",
    value=(default_start_date, maximum_date),
    min_value=minimum_date,
    max_value=maximum_date,
)

regions = sorted(df["Region"].dropna().unique().tolist())
categories = sorted(df["Product_Category"].dropna().unique().tolist())
channels = sorted(df["Sales_Channel"].dropna().unique().tolist())
stores = sorted(df["Store_ID"].dropna().unique().tolist())
promotions = sorted(df["Promotion_Type"].dropna().unique().tolist())

selected_regions = st.sidebar.multiselect("Region", regions, default=regions)
selected_categories = st.sidebar.multiselect("Product category", categories, default=categories)
selected_channels = st.sidebar.multiselect("Sales channel", channels, default=channels)
selected_stores = st.sidebar.multiselect("Store", stores, default=stores)
selected_promotions = st.sidebar.multiselect("Promotion", promotions, default=promotions)
compare_previous = st.sidebar.toggle("Compare with previous period", value=True)


if not all(
    [
        selected_regions,
        selected_categories,
        selected_channels,
        selected_stores,
        selected_promotions,
    ]
):
    st.warning("Select at least one value in every sidebar filter.")
    st.stop()

if not isinstance(selected_dates, (tuple, list)) or len(selected_dates) != 2:
    st.info("Select both a start date and an end date.")
    st.stop()

start_date, end_date = map(pd.Timestamp, selected_dates)
if start_date > end_date:
    st.error("The start date must be before the end date.")
    st.stop()

dimension_df = apply_dimension_filters(
    df,
    selected_regions,
    selected_categories,
    selected_channels,
    selected_stores,
    selected_promotions,
)
  
filtered_df = apply_date_filter(dimension_df, start_date, end_date)

period_days = (end_date - start_date).days + 1
previous_end = start_date - pd.Timedelta(days=1)
previous_start = previous_end - pd.Timedelta(days=period_days - 1)
previous_df = apply_date_filter(dimension_df, previous_start, previous_end)

if filtered_df.empty:
    st.warning("No records match the selected filters.")
    st.stop()

current_kpis = calculate_kpis(filtered_df)
previous_kpis = calculate_kpis(previous_df)

revenue_delta = percentage_delta(current_kpis.revenue, previous_kpis.revenue) if compare_previous else None
transaction_delta = percentage_delta(current_kpis.transactions, previous_kpis.transactions) if compare_previous else None
units_delta = percentage_delta(current_kpis.units, previous_kpis.units) if compare_previous else None
aov_delta = percentage_delta(current_kpis.average_order_value, previous_kpis.average_order_value) if compare_previous else None
discount_delta = percentage_point_delta(current_kpis.average_discount, previous_kpis.average_discount) if compare_previous and not previous_df.empty else None

caption = (
    f"Showing {len(filtered_df):,} records from {start_date:%d %b %Y} to {end_date:%d %b %Y}."
)
if compare_previous:
    if previous_df.empty:
        caption += " Previous-period data is unavailable for the selected filters."
    else:
        caption += f" KPI deltas compare against {previous_start:%d %b %Y} to {previous_end:%d %b %Y}."
st.caption(caption)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Revenue", inr(current_kpis.revenue), metric_delta(revenue_delta))
k2.metric("Transactions", f"{current_kpis.transactions:,}", metric_delta(transaction_delta))
k3.metric("Units sold", f"{current_kpis.units:,}", metric_delta(units_delta))
k4.metric("Average order value", inr(current_kpis.average_order_value, 2), metric_delta(aov_delta))
k5.metric(
    "Average discount",
    pct(current_kpis.average_discount, 2),
    metric_delta(discount_delta, " pp"),
    delta_color="inverse",
)

(
    overview_tab,
    product_tab,
    operations_tab,
    channel_tab,
    quality_tab,
    forecast_tab,
    reviews_tab,
) = st.tabs(
    [
        "Executive Overview",
        "Product & Region",
        "Stores & Inventory",
        "Promotions & Channels",
        "Data Quality & Export",
        "Forecast & Risk",
        "Customer Reviews",
    ]
)

with overview_tab:
    trend = revenue_trend(filtered_df, start_date, end_date)
    left, right = st.columns([1.65, 1])

    with left:
        trend_fig = px.line(
            trend,
            x="Sale_Date",
            y="Revenue",
            markers=True,
            title="Revenue Trend",
            labels={"Sale_Date": "Period", "Revenue": "Revenue (INR)"},
        )
        trend_fig.update_yaxes(tickprefix="₹", separatethousands=True)
        st.plotly_chart(style_figure(trend_fig, 410), use_container_width=True)

    with right:
        category_data = category_summary(filtered_df)
        category_fig = px.treemap(
            category_data,
            path=["Product_Category"],
            values="Revenue",
            title="Revenue Mix by Category",
            hover_data={"Revenue": ":,.2f", "Revenue_Share_Pct": ":.1f"},
        )
        st.plotly_chart(style_figure(category_fig, 410), use_container_width=True)

    st.subheader("Executive Insights")
    insights = executive_insights(filtered_df)
    insight_columns = st.columns(2)
    for index, insight in enumerate(insights):
        with insight_columns[index % 2]:
            st.markdown(f'<div class="insight-card">{insight}</div>', unsafe_allow_html=True)

    total_revenue = filtered_df["Sales_Amount"].sum()
    online_revenue = filtered_df.loc[
        filtered_df["Sales_Channel"].str.lower().eq("online"), "Sales_Amount"
    ].sum()
    promoted_revenue = filtered_df.loc[filtered_df["Has_Promotion"], "Sales_Amount"].sum()
    audit_attention_rate = filtered_df["Audit_Attention"].mean() * 100
    median_inventory_ratio = filtered_df["Inventory_To_Units"].replace([np.inf, -np.inf], np.nan).median()

    st.subheader("Business Health Indicators")
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Online revenue share", pct(online_revenue / total_revenue * 100 if total_revenue else 0))
    h2.metric("Promotion revenue share", pct(promoted_revenue / total_revenue * 100 if total_revenue else 0))
    h3.metric("Audit attention rate", pct(audit_attention_rate))
    h4.metric("Median inventory-to-units", f"{median_inventory_ratio:.2f}x")
    st.markdown(
        dedent("""\
        <p class="section-note">Inventory-to-units is an operational proxy based on transaction-level inventory records; it is not a formal inventory turnover ratio.</p>
        """),
        unsafe_allow_html=True,
    )

    st.markdown("---")
    st.subheader("💡 Business Recommendations")

    st.markdown(
        dedent("""\
        <div class="rec-card" style="
        background-color:#f8f9fa;
        padding:15px;
        border-left:8px solid #28a745;
        border-radius:10px;
        margin-bottom:15px;
        ">
        <h4>📈 Recommendation 1</h4>
        Increase inventory for the Electronics category because it generates the highest revenue.
        </div>
        """),
        unsafe_allow_html=True,
    )

    st.markdown(
        dedent("""\
        <div class="rec-card" style="
        background-color:#f8f9fa;
        padding:15px;
        border-left:8px solid #007bff;
        border-radius:10px;
        margin-bottom:15px;
        ">
        <h4>🌍 Recommendation 2</h4>
        Increase marketing campaigns in the North region to improve sales.
        </div>
        """),
        unsafe_allow_html=True,
    )

    st.markdown(
        dedent("""\
        <div class="rec-card" style="
        background-color:#f8f9fa;
        padding:15px;
        border-left:8px solid #ffc107;
        border-radius:10px;
        margin-bottom:15px;
        ">
        <h4>💰 Recommendation 3</h4>
        Reduce discounts above 20% to improve profitability.
        </div>
        """),
        unsafe_allow_html=True,
    )

with product_tab:
    summary = category_summary(filtered_df)
    left, right = st.columns(2)

    with left:
        category_bar = px.bar(
            summary,
            x="Revenue",
            y="Product_Category",
            orientation="h",
            title="Category Revenue Ranking",
            text_auto=".2s",
            labels={"Revenue": "Revenue (INR)", "Product_Category": "Category"},
        )
        category_bar.update_layout(yaxis={"categoryorder": "total ascending"})
        category_bar.update_xaxes(tickprefix="₹", separatethousands=True)
        st.plotly_chart(style_figure(category_bar), use_container_width=True)

    with right:
        bubble = px.scatter(
            summary,
            x="Average_Discount",
            y="Average_Order_Value",
            size="Revenue",
            hover_name="Product_Category",
            title="Category Positioning: Discount, AOV and Revenue",
            labels={
                "Average_Discount": "Average Discount (%)",
                "Average_Order_Value": "Average Order Value (INR)",
            },
        )
        bubble.update_yaxes(tickprefix="₹", separatethousands=True)
        st.plotly_chart(style_figure(bubble), use_container_width=True)

    region_category = (
        filtered_df.groupby(["Region", "Product_Category"], as_index=False)["Sales_Amount"]
        .sum()
        .rename(columns={"Sales_Amount": "Revenue"})
    )
    stacked = px.bar(
        region_category,
        x="Region",
        y="Revenue",
        color="Product_Category",
        title="Regional Revenue Composition",
        labels={"Revenue": "Revenue (INR)"},
    )
    stacked.update_yaxes(tickprefix="₹", separatethousands=True)
    st.plotly_chart(style_figure(stacked, 430), use_container_width=True)


    st.markdown("---")

    st.subheader("🔥 Regional Sales Heatmap")

    st.markdown(
        dedent("""\
        <p class="section-note">
        Identify which product categories perform strongest across different regions.
        Darker cells represent higher sales performance.
        </p>
        """),
        unsafe_allow_html=True,
    )

    heatmap_metric = st.radio(
        "Select performance metric:",
        ["Revenue", "Units Sold"],
        horizontal=True,
        key="heatmap_metric"
    )

    if heatmap_metric == "Revenue":
        heatmap_data = filtered_df.pivot_table(
            index="Region",
            columns="Product_Category",
            values="Sales_Amount",
            aggfunc="sum",
            fill_value=0
        )
        colorbar_title = "Revenue (₹)"
    else:
        heatmap_data = filtered_df.pivot_table(
            index="Region",
            columns="Product_Category",
            values="Units_Sold",
            aggfunc="sum",
            fill_value=0
        )
        colorbar_title = "Units Sold"
    
    heatmap_fig = px.imshow(
        heatmap_data,
        text_auto=".2s",
        aspect="auto",
        title="Regional Sales Performance",
        labels={
            "x": "Product Category",
            "y": "Region",
            "color": heatmap_metric
        }
    )
    heatmap_fig.update_traces(
        hovertemplate=(
            "<b>Region:</b> %{y}<br>"
            "<b>Product Category:</b> %{x}<br>"
            f"<b>{heatmap_metric}:</b> %{{z:,.0f}}"
            "<extra></extra>"
        )
    )
        
    heatmap_fig.update_layout(
        height=470,
        margin=dict(l=20, r=20, t=30, b=30),
        paper_bgcolor="white",
        plot_bgcolor="white",
        xaxis=dict(
            title="Product Category",
            side="bottom"
        ),
        yaxis=dict(
            title="Region"
        ),
        coloraxis_colorbar=dict(
            title=colorbar_title
        )
    )
            
    heatmap_fig.update_traces(
        textfont=dict(size=14),
        hovertemplate=(
            "<b>Region:</b> %{y}<br>"
            "<b>Category:</b> %{x}<br>"
            f"<b>{colorbar_title}:</b> %{{z:,.0f}}"
            "<extra></extra>"
        )
    )
                
    st.plotly_chart(
        heatmap_fig,
        use_container_width=True
    )
    if not heatmap_data.empty:

        max_position = heatmap_data.stack().idxmax()
        max_value = heatmap_data.stack().max()

        best_region = max_position[0]
        best_category = max_position[1]

        min_position = heatmap_data.stack().idxmin()
        min_value = heatmap_data.stack().min()

        weak_region = min_position[0]
        weak_category = min_position[1]

        if heatmap_metric == "Revenue":
            best_value_text = inr(max_value)
            weak_value_text = inr(min_value)
        else:
            best_value_text = f"{max_value:,.0f} units"
            weak_value_text = f"{min_value:,.0f} units"

        st.markdown(
            dedent(f"""\
            <div class="mgmt-insight-card" style="
                background: linear-gradient(135deg, #F8FAFC, #EEF5FB);
                border: 1px solid #D9E2EC;
                border-left: 5px solid #286A9E;
                border-radius: 12px;
                padding: 18px 20px;
                margin-top: 12px;
            ">
                <h4 style="margin-top:0;">
                    💡 Management Insight
                </h4>
                <p>
                    <b>🏆 Strongest combination:</b>
                    {best_region} × {best_category}
                    ({best_value_text})
                </p>
                <p style="margin-bottom:0;">
                    <b>⚠️ Needs attention:</b>
                    {weak_region} × {weak_category}
                    ({weak_value_text})
                </p>
            </div>
            """),
            unsafe_allow_html=True,
        )

    display_summary = summary.rename(
        columns={
            "Product_Category": "Product Category",
            "Average_Discount": "Average Discount (%)",
            "Average_Inventory": "Average Inventory",
            "Revenue_Share_Pct": "Revenue Share (%)",
            "Average_Order_Value": "Average Order Value",
        }
    ).round(2)
    st.subheader("Category Performance Table")
    st.dataframe(display_summary, use_container_width=True, hide_index=True)

with operations_tab:
    scorecard = store_scorecard(filtered_df)
    left, right = st.columns(2)

    with left:
        store_chart = px.bar(
            scorecard,
            x="Store_ID",
            y="Revenue",
            color="Region",
            title="Store Revenue Ranking",
            text_auto=".2s",
            labels={"Store_ID": "Store", "Revenue": "Revenue (INR)"},
        )
        store_chart.update_yaxes(tickprefix="₹", separatethousands=True)
        st.plotly_chart(style_figure(store_chart), use_container_width=True)

    with right:
        inventory_scatter = px.scatter(
            filtered_df,
            x="Inventory_Level",
            y="Units_Sold",
            size="Sales_Amount",
            color="Store_ID",
            hover_data=["Transaction_ID", "Product_Category", "Region"],
            title="Inventory and Demand Signals",
            labels={"Inventory_Level": "Inventory Level", "Units_Sold": "Units Sold"},
        )
        st.plotly_chart(style_figure(inventory_scatter), use_container_width=True)

    display_scorecard = scorecard.rename(
        columns={
            "Store_ID": "Store",
            "Average_Inventory": "Average Inventory",
            "Total_Footfall": "Total Footfall",
            "Audit_Attention_Rate": "Audit Attention Rate (%)",
            "Revenue_Per_Footfall": "Revenue per Footfall",
            "Average_Order_Value": "Average Order Value",
        }
    ).round(2)
    st.subheader("Store Scorecard")
    st.dataframe(display_scorecard, use_container_width=True, hide_index=True)

    signals = operational_signals(filtered_df)
    st.subheader("Operational Exception Signals")
    st.caption(
        "Signals are generated using quartile-based rules within the current filter selection. They are screening indicators, not final management decisions."
    )
    if signals.empty:
        st.success("No exception signals were identified for the selected period.")
    else:
        signal_counts = signals["Signal"].value_counts().rename_axis("Signal").reset_index(name="Records")
        signal_fig = px.bar(signal_counts, x="Signal", y="Records", title="Exception Signal Count")
        st.plotly_chart(style_figure(signal_fig, 320), use_container_width=True)
        st.dataframe(dataframe_for_display(signals.head(100)), use_container_width=True, hide_index=True)

    audit_counts = (
        filtered_df["Internal_Audit_Remark"].value_counts().rename_axis("Audit Remark").reset_index(name="Records")
    )
    audit_fig = px.bar(
        audit_counts,
        x="Records",
        y="Audit Remark",
        orientation="h",
        title="Internal Audit Remark Distribution",
    )
    audit_fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(style_figure(audit_fig, 340), use_container_width=True)

with channel_tab:
    promo_summary = promotion_summary(filtered_df)
    left, right = st.columns(2)

    with left:
        promo_fig = px.bar(
            promo_summary,
            x="Promotion_Type",
            y="Average_Transaction",
            title="Observed Average Transaction by Promotion",
            text_auto=".2s",
            labels={"Promotion_Type": "Promotion", "Average_Transaction": "Average Transaction (INR)"},
        )
        promo_fig.update_yaxes(tickprefix="₹", separatethousands=True)
        st.plotly_chart(style_figure(promo_fig), use_container_width=True)

    with right:
        channel_summary = (
            filtered_df.groupby("Sales_Channel", as_index=False)["Sales_Amount"]
            .sum()
            .rename(columns={"Sales_Amount": "Revenue"})
        )
        channel_fig = px.pie(
            channel_summary,
            names="Sales_Channel",
            values="Revenue",
            hole=0.55,
            title="Revenue Contribution by Channel",
        )
        st.plotly_chart(style_figure(channel_fig), use_container_width=True)

    left, right = st.columns(2)
    with left:
        payment_summary = (
            filtered_df.groupby("Payment_Method", as_index=False)
            .agg(Transactions=("Transaction_ID", "nunique"), Revenue=("Sales_Amount", "sum"))
        )
        payment_fig = px.bar(
            payment_summary,
            x="Payment_Method",
            y="Transactions",
            title="Payment Method Usage",
            text_auto=True,
            labels={"Payment_Method": "Payment Method"},
        )
        st.plotly_chart(style_figure(payment_fig), use_container_width=True)

    with right:
        discount_data = filtered_df.copy()
        discount_data["Discount_Band"] = pd.cut(
            discount_data["Discount_Pct"],
            bins=[-0.01, 0, 10, 20, 100],
            labels=["No discount", "1–10%", "11–20%", "Above 20%"],
        )
        discount_summary = (
            discount_data.groupby("Discount_Band", observed=False, as_index=False)
            .agg(Revenue=("Sales_Amount", "sum"), Average_Transaction=("Sales_Amount", "mean"))
        )
        discount_fig = px.bar(
            discount_summary,
            x="Discount_Band",
            y="Revenue",
            title="Revenue by Discount Band",
            text_auto=".2s",
            labels={"Discount_Band": "Discount Band", "Revenue": "Revenue (INR)"},
        )
        discount_fig.update_yaxes(tickprefix="₹", separatethousands=True)
        st.plotly_chart(style_figure(discount_fig), use_container_width=True)

    holiday_summary = (
        filtered_df.groupby("Holiday_Flag", as_index=False)
        .agg(
            Revenue=("Sales_Amount", "sum"),
            Average_Transaction=("Sales_Amount", "mean"),
            Transactions=("Transaction_ID", "nunique"),
        )
    )
    holiday_fig = go.Figure()
    holiday_fig.add_bar(
        x=holiday_summary["Holiday_Flag"],
        y=holiday_summary["Revenue"],
        name="Revenue",
    )
    holiday_fig.add_scatter(
        x=holiday_summary["Holiday_Flag"],
        y=holiday_summary["Average_Transaction"],
        name="Average Transaction",
        mode="lines+markers",
        yaxis="y2",
    )
    holiday_fig.update_layout(
        title="Holiday vs Non-Holiday Performance",
        yaxis=dict(title="Revenue (INR)", tickprefix="₹"),
        yaxis2=dict(title="Average Transaction (INR)", overlaying="y", side="right", tickprefix="₹"),
    )
    st.plotly_chart(style_figure(holiday_fig, 400), use_container_width=True)

    display_promo = promo_summary.rename(
        columns={
            "Promotion_Type": "Promotion",
            "Average_Transaction": "Average Transaction",
            "Average_Discount": "Average Discount (%)",
            "Observed_AOV_Uplift_Pct": "Observed AOV Uplift vs No Promo (%)",
        }
    ).round(2)
    st.subheader("Promotion Performance Table")
    st.dataframe(display_promo, use_container_width=True, hide_index=True)
    st.caption("Observed promotion uplift is descriptive and does not prove that the promotion caused the difference.")

with quality_tab:
    st.subheader("Source Data Health")
    q1, q2, q3, q4, q5 = st.columns(5)
    q1.metric("Quality score", pct(quality_report.quality_score))
    q2.metric("Source rows", f"{quality_report.source_rows:,}")
    q3.metric("Duplicate rows", f"{quality_report.duplicate_rows:,}")
    q4.metric("Missing cells", f"{quality_report.missing_cells:,}")
    q5.metric("Rows removed", f"{quality_report.removed_rows:,}")

    data_quality = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": [str(df[column].dtype) for column in df.columns],
            "Missing Values": [int(df[column].isna().sum()) for column in df.columns],
            "Unique Values": [int(df[column].nunique(dropna=True)) for column in df.columns],
        }
    )
    st.dataframe(data_quality, use_container_width=True, hide_index=True)

    st.subheader("Filtered Data Preview")
    st.dataframe(
        dataframe_for_display(filtered_df.head(500)),
        use_container_width=True,
        hide_index=True,
        height=420,
    )
    if len(filtered_df) > 500:
        st.caption("The preview shows the first 500 filtered rows. The download contains all filtered rows.")

    csv_data = filtered_df.to_csv(index=False).encode("utf-8-sig")
    management_summary = build_management_summary(filtered_df, start_date, end_date)
    download1, download2 = st.columns(2)
    with download1:
        st.download_button(
            "Download filtered data",
            data=csv_data,
            file_name="filtered_retail_sales.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with download2:
        st.download_button(
            "Download management summary",
            data=management_summary.encode("utf-8"),
            file_name="retail_management_summary.txt",
            mime="text/plain",
            use_container_width=True,
        )

with forecast_tab:
    st.subheader("Revenue Forecast")
    st.caption(
        "The forecast projects a simple linear trend fitted to daily revenue in the current filter "
        "selection. It is an indicative planning aid, not a statistically validated forecasting model, "
        "and does not account for seasonality, promotions or external events."
    )

    daily_revenue = (
        filtered_df.groupby("Sale_Date", as_index=False)["Sales_Amount"]
        .sum()
        .sort_values("Sale_Date")
        .reset_index(drop=True)
    )

    if len(daily_revenue) < 5:
        st.info("At least 5 days of data are needed in the current filter selection to generate a forecast.")
    else:
        max_horizon = min(180, max(len(daily_revenue) * 3, 30))
        horizon = st.slider(
            "Forecast horizon (days)",
            min_value=1,
            max_value=max_horizon,
            value=min(14, max_horizon),
            step=1,
            help="Drag to extend the forecast further out or reduce it to a shorter, more reliable window.",
        )
        st.caption(f"Projecting {horizon} day{'s' if horizon != 1 else ''} beyond {daily_revenue['Sale_Date'].max():%d %b %Y}. Longer horizons carry more uncertainty.")

        x = np.arange(len(daily_revenue))
        y = daily_revenue["Sales_Amount"].to_numpy()
        slope, intercept = np.polyfit(x, y, 1)
        fitted = slope * x + intercept
        residual_std = float(np.std(y - fitted)) if len(y) > 2 else 0.0

        future_x = np.arange(len(daily_revenue), len(daily_revenue) + horizon)
        future_dates = pd.date_range(
            daily_revenue["Sale_Date"].max() + pd.Timedelta(days=1), periods=horizon
        )
        forecast_y = np.clip(slope * future_x + intercept, 0, None)
        band = 1.28 * residual_std
        forecast_upper = forecast_y + band
        forecast_lower = np.clip(forecast_y - band, 0, None)

        forecast_fig = go.Figure()
        forecast_fig.add_scatter(
            x=daily_revenue["Sale_Date"],
            y=daily_revenue["Sales_Amount"],
            mode="lines+markers",
            name="Actual revenue",
            line=dict(color="#1F4E78"),
        )
        forecast_fig.add_scatter(
            x=daily_revenue["Sale_Date"],
            y=fitted,
            mode="lines",
            name="Trend (fitted)",
            line=dict(color="#286A9E", dash="dot"),
        )
        forecast_fig.add_scatter(
            x=future_dates,
            y=forecast_lower,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
        forecast_fig.add_scatter(
            x=future_dates,
            y=forecast_upper,
            mode="lines",
            name="Indicative range",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(192,57,43,0.12)",
            hoverinfo="skip",
        )
        forecast_fig.add_scatter(
            x=future_dates,
            y=forecast_y,
            mode="lines+markers",
            name="Forecast",
            line=dict(color="#C0392B", dash="dash"),
        )
        forecast_fig.update_layout(title="Revenue Trend and Forecast")
        forecast_fig.update_yaxes(tickprefix="₹", separatethousands=True)
        st.plotly_chart(style_figure(forecast_fig, 420), use_container_width=True)

        weekly_change = slope * 7
        f1, f2, f3 = st.columns(3)
        f1.metric(f"Forecast revenue (next {horizon} days)", inr(forecast_y.sum()))
        f2.metric("Average forecast per day", inr(forecast_y.mean()))
        f3.metric(
            "Trend direction",
            "▲ Rising" if weekly_change >= 0 else "▼ Falling",
        )
        st.caption(
            f"The fitted trend implies a change of roughly {inr(abs(weekly_change), 0)} per week. "
            "The shaded band is an indicative range based on recent daily variability, not a formal confidence interval."
        )

    st.markdown("---")
    st.subheader("Risk Indicators")
    st.caption(
        "Risk indicators use simple rule-based thresholds within the current filter selection. "
        "They are screening signals for management review, not statistical risk models."
    )

    total_revenue_f = filtered_df["Sales_Amount"].sum()

    revenue_cv = (
        daily_revenue["Sales_Amount"].std() / daily_revenue["Sales_Amount"].mean() * 100
        if not daily_revenue.empty and daily_revenue["Sales_Amount"].mean()
        else 0.0
    )

    category_revenue = filtered_df.groupby("Product_Category")["Sales_Amount"].sum()
    top_category_share = (category_revenue.max() / total_revenue_f * 100) if total_revenue_f else 0.0
    top_category_name = category_revenue.idxmax() if not category_revenue.empty else "—"

    store_revenue = filtered_df.groupby("Store_ID")["Sales_Amount"].sum()
    top_store_share = (store_revenue.max() / total_revenue_f * 100) if total_revenue_f else 0.0
    top_store_name = store_revenue.idxmax() if not store_revenue.empty else "—"

    high_discount_revenue = filtered_df.loc[filtered_df["Discount_Pct"] > 20, "Sales_Amount"].sum()
    high_discount_share = (high_discount_revenue / total_revenue_f * 100) if total_revenue_f else 0.0

    audit_rate = filtered_df["Audit_Attention"].mean() * 100

    inv_ratio = filtered_df["Inventory_To_Units"].replace([np.inf, -np.inf], np.nan).dropna()
    if not inv_ratio.empty:
        low_q, high_q = inv_ratio.quantile([0.25, 0.75])
        stockout_share = (filtered_df["Inventory_To_Units"] < low_q).mean() * 100
        overstock_share = (filtered_df["Inventory_To_Units"] > high_q).mean() * 100
    else:
        stockout_share = overstock_share = 0.0

    def risk_level(value: float, medium_at: float, high_at: float) -> str:
        if value >= high_at:
            return "High"
        if value >= medium_at:
            return "Medium"
        return "Low"

    risk_rows = [
        {
            "Risk Indicator": "Revenue volatility (daily CV)",
            "Value": pct(revenue_cv),
            "Risk Level": risk_level(revenue_cv, 30, 60),
            "What it means": "How much daily revenue swings around its average.",
        },
        {
            "Risk Indicator": "Category concentration",
            "Value": f"{pct(top_category_share)} ({top_category_name})",
            "Risk Level": risk_level(top_category_share, 30, 45),
            "What it means": "Revenue share relying on the single largest category.",
        },
        {
            "Risk Indicator": "Store concentration",
            "Value": f"{pct(top_store_share)} ({top_store_name})",
            "Risk Level": risk_level(top_store_share, 15, 25),
            "What it means": "Revenue share relying on the single largest store.",
        },
        {
            "Risk Indicator": "Deep-discount exposure",
            "Value": pct(high_discount_share),
            "Risk Level": risk_level(high_discount_share, 20, 35),
            "What it means": "Revenue share sold at discounts above 20%.",
        },
        {
            "Risk Indicator": "Audit attention rate",
            "Value": pct(audit_rate),
            "Risk Level": risk_level(audit_rate, 15, 30),
            "What it means": "Transaction share flagged for audit follow-up.",
        },
        {
            "Risk Indicator": "Potential stockout exposure",
            "Value": pct(stockout_share),
            "Risk Level": risk_level(stockout_share, 20, 30),
            "What it means": "Transaction share in the lowest inventory-to-units band.",
        },
        {
            "Risk Indicator": "Potential overstock exposure",
            "Value": pct(overstock_share),
            "Risk Level": risk_level(overstock_share, 20, 30),
            "What it means": "Transaction share in the highest inventory-to-units band.",
        },
    ]
    risk_df = pd.DataFrame(risk_rows)

    def highlight_risk(row):
        color = {"High": "#FDECEA", "Medium": "#FEF6E7", "Low": "#EAF7EE"}.get(row["Risk Level"], "")
        style = f"background-color: {color}; color: #1F2937;" if color else "color: #1F2937;"
        return [style] * len(row)

    st.dataframe(
        risk_df.style.apply(highlight_risk, axis=1),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("---")
    st.subheader("Highest-Risk Region \u00d7 Category Combinations")

    combo = filtered_df.groupby(["Region", "Product_Category"], as_index=False).agg(
        Revenue=("Sales_Amount", "sum"),
        Audit_Attention_Rate=("Audit_Attention", "mean"),
        Avg_Inventory_To_Units=(
            "Inventory_To_Units",
            lambda s: s.replace([np.inf, -np.inf], np.nan).mean(),
        ),
    )
    combo["Audit_Attention_Rate"] = combo["Audit_Attention_Rate"] * 100

    if combo.empty:
        st.info("No data available for the selected filters.")
    else:
        audit_high = combo["Audit_Attention_Rate"].quantile(0.75)
        inv_valid = combo["Avg_Inventory_To_Units"].dropna()
        inv_low = inv_valid.quantile(0.25) if not inv_valid.empty else np.nan
        inv_high = inv_valid.quantile(0.75) if not inv_valid.empty else np.nan

        def flag_row(row):
            flags = []
            if row["Audit_Attention_Rate"] >= audit_high:
                flags.append("High audit attention")
            if pd.notna(inv_low) and row["Avg_Inventory_To_Units"] <= inv_low:
                flags.append("Possible stockout risk")
            if pd.notna(inv_high) and row["Avg_Inventory_To_Units"] >= inv_high:
                flags.append("Possible overstock")
            return ", ".join(flags)

        combo["Risk Flags"] = combo.apply(flag_row, axis=1)
        flagged = combo.loc[combo["Risk Flags"] != ""].sort_values("Revenue", ascending=False)

        if flagged.empty:
            st.success("No region-category combination triggered a risk flag for the selected period.")
        else:
            display_flagged = flagged.rename(
                columns={
                    "Product_Category": "Product Category",
                    "Audit_Attention_Rate": "Audit Attention Rate (%)",
                    "Avg_Inventory_To_Units": "Avg Inventory-to-Units",
                }
            ).round(2)
            st.dataframe(display_flagged.head(15), use_container_width=True, hide_index=True)

        st.caption(
            "Flags use quartile thresholds within the current filter selection and are intended to "
            "prioritise manual review, not to trigger automated action."
        )

with reviews_tab:
    st.header("Customer Reviews")

    name = st.text_input("Enter Your Name")
    rating = st.slider("Rating", 1, 5, 5)
    review = st.text_area("Write Your Review")

    if st.button("Submit Review"):

        new_review = pd.DataFrame({
            "Name": [name],
            "Rating": [rating],
            "Review": [review]
        })

        if os.path.exists("reviews.csv"):
            new_review.to_csv("reviews.csv", mode="a", header=False, index=False)
        else:
            new_review.to_csv("reviews.csv", index=False)

        st.success("Thank you! Your review has been submitted.")

    if os.path.exists("reviews.csv"):

        st.subheader("Previous Reviews")

        reviews = pd.read_csv("reviews.csv")

        for _, row in reviews.iterrows():
            st.write(f"Rating: {int(row['Rating'])}/5")
            st.write(f"**{row['Name']}**")
            st.write(row["Review"])
            st.divider()

st.sidebar.markdown("---")
st.sidebar.markdown("### Data status")
st.sidebar.caption(
    f"Source: {'Uploaded CSV' if uploaded_file is not None else 'Bundled project dataset'}\n\n"
    f"Filtered rows: {len(filtered_df):,} / {len(df):,}\n\n"
    f"Data quality score: {quality_report.quality_score:.1f}%"
)
