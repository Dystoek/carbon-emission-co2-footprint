# Sustainable CO2 Dashboard

This project loads the provided Excel datasets and exposes an interactive local dashboard with 3D Plotly visualizations, hover information, and a custom benchmark formula builder.

## Setup

1. Open a terminal in the project folder.
2. Activate the virtual environment:
   - `source .venv/bin/activate`
3. Run the dashboard:
   - `streamlit run app.py`

## Usage

- Select a dataset from the sidebar.
- Enable raw dataset preview to inspect the cleaned table.
- Select numeric series to render the 3D interactive chart.
- Use the custom benchmark formula section to combine multiple series into a single benchmark score.
- Use the ML prediction section to forecast future values for a selected series.

## Notes

- The app loads the `Daten` sheet from each Excel file.
- It automatically attempts to infer year columns and numeric series.
- Forecasting uses linear and polynomial regression models to extend trends into future years.
- The theme is styled with sustainable green colors for a clean local host experience.
