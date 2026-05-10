import io

import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Data Analytics Studio",
    page_icon=":bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_csv(uploaded_file: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(uploaded_file))


def get_numeric_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(include=np.number).columns.tolist()


def get_categorical_columns(df: pd.DataFrame) -> list[str]:
    return df.select_dtypes(exclude=np.number).columns.tolist()


def get_datetime_candidates(df: pd.DataFrame) -> list[str]:
    candidates: list[str] = []
    for column in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            candidates.append(column)
            continue

        if df[column].dtype == "object":
            parsed = pd.to_datetime(df[column], errors="coerce")
            if parsed.notna().mean() >= 0.75:
                candidates.append(column)
    return candidates


def summarize_dataset(df: pd.DataFrame) -> dict[str, str | int]:
    memory_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
    duplicate_rows = int(df.duplicated().sum())
    missing_cells = int(df.isna().sum().sum())

    return {
        "Rows": f"{df.shape[0]:,}",
        "Columns": f"{df.shape[1]:,}",
        "Missing Cells": f"{missing_cells:,}",
        "Duplicate Rows": f"{duplicate_rows:,}",
        "Memory": f"{memory_mb:.2f} MB",
    }


def filter_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df.copy()
    columns = st.sidebar.multiselect(
        "Filter columns",
        options=df.columns.tolist(),
        default=[],
        help="Pick columns to add filters.",
    )

    for column in columns:
        series = filtered[column]
        if pd.api.types.is_numeric_dtype(series):
            min_value = float(series.min())
            max_value = float(series.max())
            if min_value == max_value:
                st.sidebar.info(f"{column}: all values are {min_value:g}")
                continue
            selected = st.sidebar.slider(
                column,
                min_value=min_value,
                max_value=max_value,
                value=(min_value, max_value),
            )
            filtered = filtered[filtered[column].between(selected[0], selected[1])]
        else:
            values = sorted(series.dropna().astype(str).unique().tolist())
            selected_values = st.sidebar.multiselect(column, values, default=values[:25])
            if selected_values:
                filtered = filtered[series.astype(str).isin(selected_values)]

    return filtered


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    st.sidebar.subheader("Cleaning")

    if st.sidebar.checkbox("Remove duplicate rows"):
        cleaned = cleaned.drop_duplicates()

    missing_strategy = st.sidebar.selectbox(
        "Missing values",
        ["Keep as-is", "Drop rows with missing values", "Fill numeric with median"],
    )
    if missing_strategy == "Drop rows with missing values":
        cleaned = cleaned.dropna()
    elif missing_strategy == "Fill numeric with median":
        numeric_columns = get_numeric_columns(cleaned)
        for column in numeric_columns:
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    return cleaned


def render_overview(df: pd.DataFrame) -> None:
    st.subheader("Dataset Overview")
    summary = summarize_dataset(df)
    cols = st.columns(len(summary))
    for col, (label, value) in zip(cols, summary.items()):
        col.metric(label, value)

    st.dataframe(df.head(100), use_container_width=True, height=360)


def render_data_quality(df: pd.DataFrame) -> None:
    st.subheader("Data Quality")
    missing = (
        df.isna()
        .sum()
        .reset_index()
        .rename(columns={"index": "column", 0: "missing_count"})
    )
    missing["missing_percent"] = (missing["missing_count"] / max(len(df), 1) * 100).round(2)
    missing = missing.sort_values("missing_count", ascending=False)

    left, right = st.columns([1.1, 1])
    with left:
        st.dataframe(missing, use_container_width=True, height=330)
    with right:
        chart_data = missing[missing["missing_count"] > 0].set_index("column")
        if chart_data.empty:
            st.success("No missing values found.")
        else:
            st.bar_chart(chart_data["missing_count"], use_container_width=True)


def render_statistics(df: pd.DataFrame) -> None:
    st.subheader("Statistics")
    numeric_columns = get_numeric_columns(df)
    categorical_columns = get_categorical_columns(df)

    if numeric_columns:
        st.caption("Numeric summary")
        st.dataframe(df[numeric_columns].describe().T, use_container_width=True)
    else:
        st.info("No numeric columns detected.")

    if categorical_columns:
        st.caption("Categorical summary")
        categorical_summary = df[categorical_columns].describe().T
        st.dataframe(categorical_summary, use_container_width=True)


def render_charts(df: pd.DataFrame) -> None:
    st.subheader("Charts")
    numeric_columns = get_numeric_columns(df)
    categorical_columns = get_categorical_columns(df)
    datetime_columns = get_datetime_candidates(df)

    chart_type = st.selectbox(
        "Chart type",
        [
            "Line chart",
            "Bar chart",
            "Area chart",
            "Scatter chart",
            "Histogram",
            "Correlation heatmap",
            "Box plot",
        ],
    )

    if chart_type in {"Line chart", "Area chart"}:
        if not numeric_columns:
            st.info("Select a CSV with numeric columns to draw this chart.")
            return
        y_columns = st.multiselect("Y values", numeric_columns, default=numeric_columns[:2])
        x_column = st.selectbox("X axis", ["Row number"] + datetime_columns + df.columns.tolist())
        plot_df = df.copy()
        if x_column != "Row number":
            plot_df = plot_df.set_index(x_column)
        if y_columns:
            if chart_type == "Line chart":
                st.line_chart(plot_df[y_columns], use_container_width=True)
            else:
                st.area_chart(plot_df[y_columns], use_container_width=True)

    elif chart_type == "Bar chart":
        if not categorical_columns or not numeric_columns:
            st.info("Bar charts need at least one categorical column and one numeric column.")
            return
        category = st.selectbox("Category", categorical_columns)
        value = st.selectbox("Value", numeric_columns)
        aggregation = st.selectbox("Aggregation", ["mean", "sum", "count", "median"])
        chart_df = (
            df.groupby(category, dropna=False)[value]
            .agg(aggregation)
            .sort_values(ascending=False)
            .head(30)
        )
        st.bar_chart(chart_df, use_container_width=True)

    elif chart_type == "Scatter chart":
        if len(numeric_columns) < 2:
            st.info("Scatter charts need at least two numeric columns.")
            return
        x_column = st.selectbox("X value", numeric_columns)
        y_column = st.selectbox("Y value", [col for col in numeric_columns if col != x_column])
        st.scatter_chart(df, x=x_column, y=y_column, use_container_width=True)

    elif chart_type == "Histogram":
        if not numeric_columns:
            st.info("Histograms need a numeric column.")
            return
        column = st.selectbox("Column", numeric_columns)
        bins = st.slider("Bins", min_value=5, max_value=100, value=25)
        counts, bin_edges = np.histogram(df[column].dropna(), bins=bins)
        histogram_df = pd.DataFrame(
            {"count": counts},
            index=pd.IntervalIndex.from_breaks(bin_edges).astype(str),
        )
        st.bar_chart(histogram_df, use_container_width=True)

    elif chart_type == "Correlation heatmap":
        if len(numeric_columns) < 2:
            st.info("Correlation needs at least two numeric columns.")
            return
        corr = df[numeric_columns].corr(numeric_only=True)
        st.dataframe(corr.style.background_gradient(cmap="RdBu", vmin=-1, vmax=1), use_container_width=True)

    elif chart_type == "Box plot":
        if not numeric_columns:
            st.info("Box plots need a numeric column.")
            return
        column = st.selectbox("Column", numeric_columns)
        stats = df[column].describe(percentiles=[0.25, 0.5, 0.75]).to_frame("value")
        st.dataframe(stats, use_container_width=True)
        st.caption("Box-plot statistics shown as quartiles and spread.")


def render_column_explorer(df: pd.DataFrame) -> None:
    st.subheader("Column Explorer")
    column = st.selectbox("Explore column", df.columns.tolist())
    series = df[column]

    left, right = st.columns([1, 1])
    with left:
        st.metric("Unique Values", f"{series.nunique(dropna=True):,}")
        st.metric("Missing Values", f"{series.isna().sum():,}")
        st.write("Most frequent values")
        st.dataframe(series.value_counts(dropna=False).head(20), use_container_width=True)

    with right:
        if pd.api.types.is_numeric_dtype(series):
            st.bar_chart(series.dropna().value_counts(bins=20).sort_index(), use_container_width=True)
        else:
            st.bar_chart(series.astype(str).value_counts().head(20), use_container_width=True)


def render_download(df: pd.DataFrame) -> None:
    st.subheader("Export")
    csv = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download filtered CSV",
        data=csv,
        file_name="filtered_data.csv",
        mime="text/csv",
        use_container_width=True,
    )


st.title("Data Analytics Studio")
st.caption("Upload a CSV, profile it, clean it, filter it, chart it, and export the result.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is None:
    st.info("Upload a CSV file to begin.")
    st.stop()

try:
    raw_df = load_csv(uploaded_file.getvalue())
except Exception as exc:
    st.error(f"Could not read this CSV: {exc}")
    st.stop()

cleaned_df = clean_dataframe(raw_df)
filtered_df = filter_dataframe(cleaned_df)

st.sidebar.subheader("Dataset")
st.sidebar.metric("Original rows", f"{len(raw_df):,}")
st.sidebar.metric("Active rows", f"{len(filtered_df):,}")
st.sidebar.metric("Active columns", f"{filtered_df.shape[1]:,}")

tabs = st.tabs(
    [
        "Overview",
        "Quality",
        "Statistics",
        "Charts",
        "Column Explorer",
        "Export",
    ]
)

with tabs[0]:
    render_overview(filtered_df)

with tabs[1]:
    render_data_quality(filtered_df)

with tabs[2]:
    render_statistics(filtered_df)

with tabs[3]:
    render_charts(filtered_df)

with tabs[4]:
    render_column_explorer(filtered_df)

with tabs[5]:
    render_download(filtered_df)
