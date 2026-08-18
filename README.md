# Retail Intelligence and Sales Performance Analytics

An internship-ready retail analytics project that converts transaction data into an interactive management dashboard.

## Technology Stack

- Python
- Pandas and NumPy
- Plotly
- Streamlit
- Jupyter Notebook

## Project Objective

The project helps a retail manager answer five practical questions:

1. How is revenue performing over time?
2. Which products, regions and stores contribute most?
3. Where are inventory or audit exceptions appearing?
4. How do promotions, channels and payment methods perform?
5. Is the source data reliable enough for analysis?

## Industry-Level Features

- Executive KPI dashboard with previous-period comparison
- Dynamic date, region, category, channel, store and promotion filters
- Automatic daily, weekly or monthly trend aggregation
- Product-category positioning and regional contribution analysis
- Store scorecard with revenue, AOV, footfall and audit indicators
- Quartile-based operational exception signals
- Promotion effectiveness and discount-band analysis
- Holiday and sales-channel comparison
- Automated management insights
- Data schema validation and source quality score
- Filtered CSV and management-summary downloads
- Modular project structure using reusable `src` modules
- Streamlit theme and deployment-ready requirements

## Project Structure

```text
Retail_Data_Analytics_Internship_Project/
├── .streamlit/
│   └── config.toml
├── src/
│   ├── __init__.py
│   ├── analytics.py
│   └── data_processing.py
├── app.py
├── Basic_Retail_Data_Analytics.ipynb
├── Retail_Dataset_Rupees_4000_Clean.csv
├── INTERNSHIP_GUIDE.md
├── PROJECT_ARCHITECTURE.md
├── PROJECT_REPORT_TEMPLATE.md
├── requirements.txt
└── run_app.bat
```

## Installation

Open Command Prompt or Terminal inside the project folder:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Dashboard

```bash
python -m streamlit run app.py
```

Windows users can also double-click `run_app.bat` after installing the requirements.

## Run the Notebook

```bash
jupyter notebook
```

Open `Basic_Retail_Data_Analytics.ipynb` and run the cells sequentially.

## Recommended Project Title

**Retail Intelligence and Sales Performance Analytics Using Python and Streamlit**

## Analytical Limitations

- Sales revenue is analysed, but profit cannot be calculated without cost data.
- Promotion comparisons are descriptive and do not establish causal impact.
- Inventory values are transaction-level observations, not a complete stock ledger.
- Customer-level data are unavailable, so retention and customer segmentation are outside the present scope.
- Operational signals use statistical screening rules and should be validated by management.
