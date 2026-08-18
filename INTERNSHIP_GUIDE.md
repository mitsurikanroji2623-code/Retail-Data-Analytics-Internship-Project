# Internship Submission and Viva Guide

## Suggested Title

**Retail Intelligence and Sales Performance Analytics Using Python and Streamlit**

## How to Present the Project

### 1. Start With the Business Need

Explain that managers need more than raw sales rows. They need trends, comparisons, exceptions and downloadable reports to support decisions.

### 2. Explain the Workflow

Use this sequence:

```text
CSV Data → Validation → Cleaning → Feature Engineering → KPI Analysis
→ Interactive Visualisation → Business Insights → Export
```

### 3. Demonstrate the Dashboard

1. Show the complete-date executive dashboard.
2. Explain the five KPIs and their previous-period deltas.
3. Change one region and one category filter.
4. Show how product and regional charts respond.
5. Open the store scorecard and exception signals.
6. Compare promotions and channels.
7. Open the data-quality section.
8. Download filtered data and the management summary.

### 4. Explain the Industry-Level Improvements

- Modular code rather than one long script
- Schema validation before analysis
- Reusable KPI and summary functions
- Comparative rather than only descriptive KPIs
- Operational exception detection
- Explicit analytical limitations
- Data-quality monitoring
- Report export and deployment configuration

## Recommended Presentation Slides

1. Title and student details
2. Business problem
3. Project objectives
4. Dataset and data dictionary
5. Technology stack
6. System architecture
7. Data-cleaning workflow
8. Executive KPI dashboard
9. Product and regional analysis
10. Store, inventory and audit analysis
11. Promotion and channel analysis
12. Findings and recommendations
13. Limitations
14. Future scope
15. Conclusion

## Strong Viva Answers

### Why did you use Streamlit?

Streamlit allows a Python analytics workflow to be converted into an interactive web dashboard without building a separate frontend.

### Why is the code divided into modules?

The separation keeps data preparation, calculations and user-interface code independent. It improves maintainability, testing and future extension.

### What is average order value?

Average order value is total revenue divided by the number of unique transactions.

### How are previous-period deltas calculated?

The dashboard takes a period of equal length immediately before the selected reporting period and compares current KPIs against it.

### Are promotion uplifts causal?

No. The dashboard shows observed differences. A controlled experiment or stronger statistical design would be required to establish causation.

### Is inventory-to-units a formal turnover ratio?

No. It is a transaction-level operational proxy because complete cost of goods sold and average inventory data are unavailable.

### How are operational signals generated?

The project uses quartiles. High demand with low inventory and low demand with high inventory are flagged for review. Audit remarks also generate follow-up signals.

### What would you add for a real company?

I would connect the dashboard to a database, automate refreshes, add user authentication and logging, include cost and customer data, and deploy it securely to a cloud platform.

## Three Defensible Recommendations

1. Prioritise stock availability for categories repeatedly showing high demand and low inventory.
2. Review stores and records with higher audit-attention rates before taking operational action.
3. Evaluate promotions using profit, customer and experiment data before increasing promotional spending.

## Final Submission Checklist

- Dashboard runs without errors
- Notebook runs from first cell to last
- Screenshots are placed in the report
- Numbers in the report match the dashboard
- Limitations are stated clearly
- Source code, dataset, report and presentation are placed in separate labelled folders when submitting
