# Project Architecture

## 1. Presentation Layer

`app.py` contains the Streamlit user interface. It manages:

- Sidebar filters
- KPI cards
- Dashboard tabs
- Interactive Plotly visualisations
- Data previews and downloads

## 2. Data Processing Layer

`src/data_processing.py` manages:

- CSV loading
- Required-column validation
- Currency and numeric conversion
- Date conversion
- Duplicate and invalid-row handling
- Derived business columns
- Dimension and date filtering
- Data-quality reporting

## 3. Analytics Layer

`src/analytics.py` contains reusable business calculations:

- KPI calculation
- Previous-period percentage changes
- Revenue trend aggregation
- Category performance summary
- Store scorecard
- Promotion performance summary
- Operational exception signals
- Executive insights

## 4. Configuration Layer

`.streamlit/config.toml` stores dashboard theme and application-level settings.

## Why This Structure Is Better

A beginner project often keeps everything in one script. This version separates user interface, data preparation and business logic. The separation makes the project easier to test, maintain, explain and extend.

## Possible Production Extension

For a larger implementation, the CSV can be replaced with a SQL database or API. User authentication, scheduled refresh, role-based access, logging, automated tests and cloud deployment can then be added without rewriting the core analytics layer.
