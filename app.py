import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

DATA_DIR = Path("data")

st.set_page_config(
    page_title="Sustainable CO2 Dashboard",
    page_icon="🌱",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #0f2c0f 0%, #132713 45%, #1c391c 100%);
        color: #e9f5ea;
    }
    .css-1d391kg {
        background-color: rgba(9, 44, 9, 0.75);
    }
    .stSidebar {
        background-color: #113011;
    }
    .stButton>button {
        background-color: #1c6b22;
        color: white;
    }
    .stButton>button:hover {
        background-color: #409a3c;
        color: white;
    }
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
        color: #e7f0db;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def is_year_like(value):
    try:
        number = float(value)
        return 1900 <= number <= 2050
    except Exception:
        return False


def find_first_numeric_row(df: pd.DataFrame):
    for idx, row in df.iterrows():
        numeric_count = row.apply(lambda v: isinstance(v, (int, float, np.integer, np.floating)) and not pd.isna(v)).sum()
        if numeric_count >= 2:
            return idx
    return None


def normalize_header(name):
    if pd.isna(name):
        return ""
    text = str(name).strip()
    if not text or text.lower().startswith("unnamed"):
        return ""
    return re.sub(r"\s+", " ", text)


def infer_headers(df: pd.DataFrame, numeric_start: int):
    default = [f"column_{i}" for i in range(df.shape[1])]
    if numeric_start is None or numeric_start == 0:
        return default

    header = df.iloc[numeric_start - 1].fillna("").apply(normalize_header)
    fallback = df.iloc[numeric_start - 2].fillna("").apply(normalize_header) if numeric_start >= 2 else pd.Series([""] * df.shape[1])

    names = []
    for idx, value in enumerate(header):
        if value:
            names.append(value)
        elif fallback.iloc[idx]:
            names.append(fallback.iloc[idx])
        else:
            names.append(default[idx])
    unique = []
    seen = {}
    for item in names:
        key = item or "column"
        seen[key] = seen.get(key, 0) + 1
        unique.append(f"{key}" if seen[key] == 1 else f"{key}_{seen[key]}")
    return unique


def transpose_if_needed(data: pd.DataFrame):
    if data.shape[0] <= 4 and data.shape[1] > 3:
        first = data.iloc[0]
        second = data.iloc[1] if data.shape[0] > 1 else None
        year_count = sum(is_year_like(v) for v in first)
        if second is not None and year_count >= 4:
            values = pd.to_numeric(second, errors="coerce")
            years = pd.to_numeric(first, errors="coerce")
            if values.notna().sum() >= 4:
                df = pd.DataFrame({"Year": years, "Value": values})
                return df.dropna(subset=["Year", "Value"]).reset_index(drop=True)
    return data


def load_dataset(path: Path):
    try:
        raw = pd.read_excel(path, sheet_name="Daten", header=None)
    except Exception as exc:
        st.error(f"Unable to read {path.name}: {exc}")
        return pd.DataFrame()

    if path.name == "renewable_energy.xlsx":
        clean = raw.dropna(how="all", axis=1)
        years = pd.to_numeric(clean.iloc[12], errors="coerce")
        values = pd.to_numeric(clean.iloc[13], errors="coerce")
        valid = years.notna() & values.notna()
        return pd.DataFrame(
            {
                "Year": years[valid].astype(int).values,
                "Share of renewables": values[valid].values,
            }
        ).reset_index(drop=True)

    raw = raw.dropna(how="all", axis=0).reset_index(drop=True)
    start = find_first_numeric_row(raw)
    if start is None:
        return pd.DataFrame()

    headers = infer_headers(raw, start)
    data = raw.iloc[start:].reset_index(drop=True)
    data.columns = headers[: data.shape[1]]
    data = data.loc[:, data.apply(lambda col: col.notna().any())]

    def try_numeric(col):
        if col.dtype == "object":
            numeric = pd.to_numeric(col, errors="coerce")
            if numeric.notna().sum() >= len(col) / 2:
                return numeric
        return col

    data = data.apply(try_numeric)
    data = data.drop(columns=[col for col in data.columns if data[col].isna().all()], errors="ignore")

    transposed = transpose_if_needed(data)
    if not transposed.empty and list(transposed.columns) == ["Year", "Value"]:
        return transposed

    return data


def get_year_column(df: pd.DataFrame):
    candidates = [c for c in df.columns if re.search(r"year|jahr|zeit|period", str(c), re.I)]
    numeric = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    year_likes = [c for c in numeric if df[c].dropna().apply(is_year_like).sum() >= max(3, len(df) // 4)]
    if candidates:
        return candidates[0]
    if year_likes:
        return year_likes[0]
    return numeric[0] if numeric else None


def get_numeric_columns(df: pd.DataFrame, exclude=None):
    exclude = exclude or []
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]


def build_3d_figure(df: pd.DataFrame, x_col: str):
    numeric_cols = get_numeric_columns(df, exclude=[x_col])
    if not numeric_cols:
        return None
    long = df.melt(id_vars=[x_col], value_vars=numeric_cols, var_name="Series", value_name="Value")
    long = long.dropna(subset=["Value"]).reset_index(drop=True)
    if long.empty:
        return None
    fig = px.scatter_3d(
        long,
        x=x_col,
        y="Series",
        z="Value",
        color="Series",
        symbol="Series",
        hover_data={"Value": True, x_col: True, "Series": True},
        title="3D benchmark view",
        opacity=0.85,
    )
    fig.update_traces(marker=dict(size=6, line=dict(width=1, color="#ffffff")))
    fig.update_layout(
        scene=dict(
            xaxis_title=x_col,
            yaxis_title="Series",
            zaxis_title="Value",
            xaxis=dict(backgroundcolor="black", gridcolor="#444", zerolinecolor="#666", color="#ddd"),
            yaxis=dict(backgroundcolor="black", gridcolor="#444", zerolinecolor="#666", color="#ddd"),
            zaxis=dict(backgroundcolor="black", gridcolor="#444", zerolinecolor="#666", color="#ddd"),
            bgcolor="black",
            camera=dict(eye=dict(x=1.6, y=1.4, z=0.9)),
        ),
        paper_bgcolor="black",
        plot_bgcolor="black",
        font=dict(color="#eeeeee", family="Arial"),
        legend=dict(bgcolor="rgba(0,0,0,0.4)", bordercolor="#555", borderwidth=1),
    )
    return fig

def build_3d_line_figure(df: pd.DataFrame, x_col: str):
    numeric_cols = get_numeric_columns(df, exclude=[x_col])
    if not numeric_cols:
        return None
    fig = go.Figure()
    for series in numeric_cols:
        fig.add_trace(
            go.Scatter3d(
                x=df[x_col],
                y=[series] * len(df),
                z=df[series],
                name=series,
                mode="lines+markers",
                marker=dict(size=4, color="white", opacity=0.8),
                line=dict(width=3),
                hovertemplate=f"%{{x}}<br>{series}: %{{z:.3f}}<extra></extra>",
            )
        )
    fig.update_layout(
        scene=dict(
            xaxis_title=x_col,
            yaxis_title="Series",
            zaxis_title="Value",
            xaxis=dict(backgroundcolor="black", gridcolor="#444", zerolinecolor="#666", color="#ddd"),
            yaxis=dict(backgroundcolor="black", gridcolor="#444", zerolinecolor="#666", color="#ddd"),
            zaxis=dict(backgroundcolor="black", gridcolor="#444", zerolinecolor="#666", color="#ddd"),
            bgcolor="black",
            camera=dict(eye=dict(x=1.4, y=1.3, z=0.8)),
        ),
        paper_bgcolor="black",
        plot_bgcolor="black",
        font=dict(color="#e8e8e8", family="Arial"),
        legend=dict(bgcolor="rgba(0,0,0,0.4)", bordercolor="#555", borderwidth=1),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def build_3d_surface_figure(df: pd.DataFrame, x_col: str):
    numeric_cols = get_numeric_columns(df, exclude=[x_col])
    if len(numeric_cols) < 2:
        return None
    long = df.melt(id_vars=[x_col], value_vars=numeric_cols, var_name="Series", value_name="Value")
    long = long.dropna(subset=["Value"]).reset_index(drop=True)
    if long.empty:
        return None

    x_values = sorted(long[x_col].unique())
    series_labels = list(long["Series"].unique())
    y_positions = np.arange(len(series_labels))
    z = np.full((len(series_labels), len(x_values)), np.nan)
    value_map = long.set_index([x_col, "Series"])["Value"]

    for ix, x_val in enumerate(x_values):
        for iy, series in enumerate(series_labels):
            z[iy, ix] = value_map.get((x_val, series), np.nan)

    if np.all(np.isnan(z)):
        return None

    surface_labels = np.array([series_labels])
    custom_data = np.repeat(surface_labels, len(x_values), axis=0)
    fig = go.Figure(
        data=go.Surface(
            x=x_values,
            y=y_positions,
            z=z,
            customdata=custom_data,
            colorscale="Viridis",
            opacity=0.9,
            showscale=False,
            hovertemplate="Year: %{x}<br>Series: %{customdata}<br>Value: %{z:.2f}<extra></extra>",
        )
    )
    fig.update_layout(
        scene=dict(
            xaxis_title=x_col,
            yaxis_title="Series",
            zaxis_title="Value",
            xaxis=dict(backgroundcolor="black", gridcolor="#444", zerolinecolor="#666", color="#ddd"),
            yaxis=dict(
                backgroundcolor="black",
                gridcolor="#444",
                zerolinecolor="#666",
                tickmode="array",
                tickvals=y_positions,
                ticktext=series_labels,
                color="#ddd",
            ),
            zaxis=dict(backgroundcolor="black", gridcolor="#444", zerolinecolor="#666", color="#ddd"),
            bgcolor="black",
            camera=dict(eye=dict(x=1.7, y=1.2, z=0.8)),
        ),
        paper_bgcolor="black",
        plot_bgcolor="black",
        font=dict(color="#e8e8e8", family="Arial"),
        margin=dict(l=0, r=0, t=40, b=0),
    )
    return fig


def build_benchmark_table(df: pd.DataFrame, formula_cols, weights, x_col):
    if not formula_cols or x_col is None:
        return pd.DataFrame()
    benchmark = pd.Series(0.0, index=df.index)
    details = []
    for col, weight in zip(formula_cols, weights):
        benchmark = benchmark + df[col].fillna(0) * weight
        details.append(f"{weight}×{col}")
    result = df.copy()
    result["Benchmark_Score"] = benchmark
    return result[[x_col, *formula_cols, "Benchmark_Score"]]


def build_forecast(df: pd.DataFrame, year_col: str, target_col: str, periods: int, model_type: str, degree: int):
    data = df[[year_col, target_col]].copy()
    data[year_col] = pd.to_numeric(data[year_col], errors="coerce")
    data[target_col] = pd.to_numeric(data[target_col], errors="coerce")
    data = data.dropna().groupby(year_col, as_index=False)[target_col].mean().sort_values(year_col)
    if data.shape[0] < 3:
        return None

    X = data[year_col].values.reshape(-1, 1)
    y = data[target_col].values
    if model_type == "Polynomial Regression":
        poly = PolynomialFeatures(degree)
        X_train = poly.fit_transform(X)
    else:
        poly = None
        X_train = X

    model = LinearRegression()
    model.fit(X_train, y)

    last_year = int(np.nanmax(X))
    future_years = np.arange(last_year + 1, last_year + periods + 1).reshape(-1, 1)
    X_future = poly.transform(future_years) if poly is not None else future_years
    predictions = model.predict(X_future)

    history = data.rename(columns={target_col: "Actual"})
    forecast = pd.DataFrame({year_col: future_years.flatten(), "Predicted": predictions})

    combined = pd.concat([
        history.assign(Type="Historical"),
        forecast.rename(columns={"Predicted": target_col}).assign(Type="Predicted"),
    ], ignore_index=True)
    return history, forecast, combined


def display_stats(df: pd.DataFrame):
    if df.empty:
        return
    numeric = get_numeric_columns(df)
    if not numeric:
        return
    stats = df[numeric].describe().transpose().reset_index()
    st.write("### Data summary")
    st.dataframe(stats.style.format({"mean": "{:.2f}", "std": "{:.2f}", "min": "{:.2f}", "max": "{:.2f}"}))


# --- App layout ---

st.title("🌱 Sustainable CO2 and Energy Benchmark Dashboard")
st.markdown(
    "Explore the provided German climate, energy and transport datasets in interactive 3D visuals with hover details and formula-based benchmarking."
)

files = sorted(DATA_DIR.glob("*.xlsx"))
if not files:
    st.error("No dataset files found under the `data/` directory.")
    st.stop()

selected_file = st.sidebar.selectbox("Select dataset", [f.name for f in files])
show_raw = st.sidebar.checkbox("Show raw dataset preview", value=True)

path = DATA_DIR / selected_file
raw_df = load_dataset(path)

st.sidebar.markdown("---")
st.sidebar.markdown("## Benchmark controls")

if raw_df.empty:
    st.error("Unable to load a clean table from this dataset. Check the Excel structure or choose a different file.")
    st.stop()

year_column = get_year_column(raw_df)
all_numeric = get_numeric_columns(raw_df, exclude=[year_column])

st.sidebar.write(f"**Detected year column:** {year_column or 'None'}")

if all_numeric:
    default_cols = all_numeric[:3]
    selected_metrics = st.sidebar.multiselect(
        "Select series to include in the 3D view",
        all_numeric,
        default=default_cols,
        help="Pick up to 5 numeric series to compare in the interactive 3D graph.",
    )
else:
    selected_metrics = []

if year_column is None and all_numeric:
    year_column = all_numeric[0]

custom_formula = st.sidebar.checkbox("Use custom benchmark formula")
formula_cols = []
weights = []
if custom_formula and all_numeric:
    st.sidebar.write("### Custom formula weights")
    formula_cols = st.sidebar.multiselect("Choose up to 3 fields", all_numeric, default=all_numeric[:3])
    for idx, col in enumerate(formula_cols):
        weights.append(st.sidebar.slider(f"Weight for {col}", 0.0, 3.0, 1.0, 0.1))

forecast_target = None
forecast_horizon = 5
forecast_model = "Linear Regression"
forecast_degree = 2
if all_numeric:
    st.sidebar.markdown("---")
    st.sidebar.write("### ML prediction")
    forecast_choices = ["None"] + all_numeric
    selected_forecast = st.sidebar.selectbox("Select a target series to forecast", forecast_choices, index=0)
    forecast_target = selected_forecast if selected_forecast != "None" else None
    forecast_horizon = st.sidebar.slider("Forecast years ahead", 1, 15, 5)
    forecast_model = st.sidebar.radio("Prediction model", ["Linear Regression", "Polynomial Regression"], index=0)
    if forecast_model == "Polynomial Regression":
        forecast_degree = st.sidebar.slider("Polynomial degree", 2, 5, 2)

chart_title = st.sidebar.text_input("Panel title", "Climate & energy benchmark chart")

st.markdown(f"## Dataset: {selected_file}")

visualisation_tab, analysis_tab = st.tabs(["Visualisations", "Analytics"])

with visualisation_tab:
    st.markdown("### Professional 3D Visualisations")
    if year_column not in raw_df.columns:
        st.warning("The selected year column is not available in the cleaned table.")

    if selected_metrics and year_column in raw_df.columns:
        plot_df = raw_df[[year_column] + selected_metrics].copy()
        plot_df = plot_df.dropna(subset=[year_column])
        fig1 = build_3d_figure(plot_df, year_column)
        fig2 = build_3d_line_figure(plot_df, year_column)
        fig3 = build_3d_surface_figure(plot_df, year_column)

        st.markdown("#### 3D benchmark scatter")
        if fig1 is not None:
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.warning("Unable to build the 3D scatter visualization.")

        st.markdown("#### 3D trend lines")
        if fig2 is not None:
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.warning("Unable to build the 3D line visualization.")

        st.markdown("#### 3D surface topology")
        if fig3 is not None:
            st.plotly_chart(fig3, use_container_width=True)
        else:
            st.info("Surface topology is not available for this dataset.")
    else:
        st.info("Pick numeric series on the sidebar to create high-level professional visualisations.")

with analysis_tab:
    st.markdown("### Data preview & analytics")
    with st.expander("Dataset preview and structure", expanded=True):
        st.write(f"Loaded rows: {raw_df.shape[0]}, columns: {raw_df.shape[1]}")
        if show_raw:
            st.dataframe(raw_df.head(10))
        display_stats(raw_df)

    if forecast_target and year_column is not None:
        prediction_result = build_forecast(raw_df, year_column, forecast_target, forecast_horizon, forecast_model, forecast_degree)
        if prediction_result is not None:
            history_df, forecast_df, combined_df = prediction_result
            st.markdown("## Machine learning forecast")
            st.markdown(
                f"Forecasting **{forecast_target}** for the next **{forecast_horizon}** years using **{forecast_model}**."
            )
            fig_forecast = px.line(
                combined_df,
                x=year_column,
                y=forecast_target,
                color="Type",
                line_dash="Type",
                markers=True,
                title=f"Forecast for {forecast_target}",
                labels={forecast_target: forecast_target, year_column: year_column},
            )
            fig_forecast.update_layout(
                paper_bgcolor="#0f2c0f",
                plot_bgcolor="#0f2c0f",
                font_color="#e9f5ea",
                legend=dict(bgcolor="rgba(255,255,255,0.06)", bordercolor="#444", borderwidth=1),
            )
            st.plotly_chart(fig_forecast, use_container_width=True)
            st.markdown("### Forecast results")
            st.dataframe(forecast_df.head(forecast_horizon))
        else:
            st.warning("Not enough valid historical data to train the prediction model.")
    elif forecast_target and year_column is None:
        st.warning("A valid year column is required for prediction.")

    if custom_formula and formula_cols and year_column is not None:
        benchmark_df = build_benchmark_table(raw_df, formula_cols, weights, year_column)
        if not benchmark_df.empty:
            st.markdown("## Custom formula benchmark")
            formula_terms = " + ".join([f"{w}×{c}" for c, w in zip(formula_cols, weights)])
            st.markdown(f"**Formula:** {formula_terms}")
            fig2 = px.line(
                benchmark_df,
                x=year_column,
                y="Benchmark_Score",
                markers=True,
                title="Benchmark score over time",
            )
            fig2.update_layout(paper_bgcolor="#0f2c0f", plot_bgcolor="#0f2c0f", font_color="#e9f5ea")
            st.plotly_chart(fig2, use_container_width=True)

            if len(formula_cols) >= 2:
                fig3 = px.bar(
                    benchmark_df,
                    x=year_column,
                    y="Benchmark_Score",
                    title="Benchmark score by year",
                    labels={"Benchmark_Score": "Benchmark Score"},
                )
                fig3.update_layout(paper_bgcolor="#0f2c0f", plot_bgcolor="#0f2c0f", font_color="#e9f5ea")
                st.plotly_chart(fig3, use_container_width=True)

            st.dataframe(benchmark_df.head(10))
        else:
            st.warning("Select at least one numeric field to compute a custom benchmark formula.")

st.markdown("---")
st.markdown(
    "### Research and benchmarking notes\n"
    "This dashboard uses a structured data extraction strategy from each workbook's `Daten` sheet, applies numeric conversion, and renders 3D interactive visuals with hover details.\n"
    "Use the sidebar to select datasets, choose the best year column, and compare multiple series with a custom benchmark formula."
)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "### Local host usage\n"
    "Run this dashboard with: `source .venv/bin/activate && streamlit run app.py`\n"
    "Then open the local address shown in the terminal."
)
