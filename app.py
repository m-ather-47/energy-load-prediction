from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from forecast_core import (
    DATASET_DIR,
    MODEL_TYPES,
    SUM_ALL_COLUMNS,
    TARGET_CONFIGS,
    list_dataset_files,
    list_load_options,
    missing_packages,
    run_forecast,
)


st.set_page_config(
    page_title="Energy Load Forecasting",
    layout="wide",
)


def dependency_gate() -> None:
    missing = missing_packages(("pandas", "numpy", "sklearn"))
    if missing:
        st.error(
            "Missing required package(s): "
            + ", ".join(missing)
            + ". Run `python3 -m pip install -r requirements.txt`."
        )
        st.stop()


def format_metric(value: float, suffix: str = "") -> str:
    if value != value:
        return "n/a"
    if abs(value) >= 100:
        return f"{value:,.0f}{suffix}"
    return f"{value:,.2f}{suffix}"


def make_forecast_plot(result) -> go.Figure:
    history_tail = result.history.tail(900)
    holdout = result.holdout
    forecast = result.forecast
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=history_tail["datetime"],
            y=history_tail["load"],
            mode="lines",
            name="Historical load",
            line=dict(color="#1f77b4", width=1.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=holdout["datetime"],
            y=holdout["predicted"],
            mode="lines",
            name="Validation forecast",
            line=dict(color="#ff7f0e", width=1.7),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["datetime"],
            y=forecast["lower_95"],
            mode="lines",
            line=dict(color="rgba(44, 160, 44, 0)", width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["datetime"],
            y=forecast["upper_95"],
            mode="lines",
            name="95% interval",
            fill="tonexty",
            fillcolor="rgba(44, 160, 44, 0.18)",
            line=dict(color="rgba(44, 160, 44, 0)", width=0),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["datetime"],
            y=forecast["forecast"],
            mode="lines+markers",
            name="Future forecast",
            line=dict(color="#2ca02c", width=2.6),
            marker=dict(size=5),
        )
    )
    fig.add_hline(
        y=result.peak_threshold,
        line_dash="dot",
        line_color="#d62728",
        annotation_text="Peak threshold",
        annotation_position="top left",
    )
    fig.update_layout(
        height=520,
        margin=dict(l=10, r=10, t=20, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        hovermode="x unified",
        xaxis_title="Datetime",
        yaxis_title="MW",
        template="plotly_white",
    )
    return fig


def render_result(result) -> None:
    st.subheader(result.target_label)
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("MAE", format_metric(result.metrics["MAE"]))
    col2.metric("RMSE", format_metric(result.metrics["RMSE"]))
    col3.metric("MAPE", format_metric(result.metrics["MAPE"], "%"))
    col4.metric("sMAPE", format_metric(result.metrics["sMAPE"], "%"))
    col5.metric("Rows", f"{result.rows_used:,}")

    st.plotly_chart(make_forecast_plot(result), width='stretch')

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("**Future forecast**")
        st.dataframe(
            result.forecast.assign(
                forecast=lambda frame: frame["forecast"].round(2),
                lower_95=lambda frame: frame["lower_95"].round(2),
                upper_95=lambda frame: frame["upper_95"].round(2),
            ),
            width='stretch',
            hide_index=True,
        )
    with right:
        st.markdown("**Peak-load alerts**")
        if result.peak_alerts.empty:
            st.success("No forecasted periods cross the historical 95th percentile.")
        else:
            st.warning(f"{len(result.peak_alerts)} forecasted period(s) cross the threshold.")
            st.dataframe(
                result.peak_alerts.assign(
                    forecast=lambda frame: frame["forecast"].round(2),
                    above_threshold=lambda frame: frame["above_threshold"].round(2),
                ),
                width='stretch',
                hide_index=True,
            )

    if result.walk_forward_metrics:
        st.markdown("**Walk-forward validation**")
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("MAE", format_metric(result.walk_forward_metrics["MAE"]))
        w2.metric("RMSE", format_metric(result.walk_forward_metrics["RMSE"]))
        w3.metric("MAPE", format_metric(result.walk_forward_metrics["MAPE"], "%"))
        w4.metric("sMAPE", format_metric(result.walk_forward_metrics["sMAPE"], "%"))


dependency_gate()

st.title("Energy Load Forecasting")

dataset_files = list_dataset_files(DATASET_DIR)
if not dataset_files:
    st.error("No CSV files were found in the dataset folder.")
    st.stop()

default_index = 0
for index, path in enumerate(dataset_files):
    if path.name == "PJM_Load_hourly.csv":
        default_index = index
        break

with st.sidebar:
    st.header("Run Settings")
    dataset_path = st.selectbox(
        "Dataset",
        dataset_files,
        index=default_index,
        format_func=lambda path: Path(path).name,
    )

    load_options = list_load_options(dataset_path)
    load_labels = [label for label, _ in load_options]
    default_load_index = 0
    if len(load_options) == 1:
        default_load_index = 0
    selected_load_label = st.selectbox("Load target", load_labels, index=default_load_index)
    load_column = dict(load_options)[selected_load_label]

    selected_targets = st.multiselect(
        "Forecast targets",
        list(TARGET_CONFIGS.keys()),
        default=["hour", "day", "week"],
        format_func=lambda key: TARGET_CONFIGS[key].label,
    )

    model_type = st.selectbox("Model", MODEL_TYPES, index=0)
    test_fraction = st.slider("Validation split", 0.10, 0.30, 0.20, 0.05)
    max_rows = st.number_input(
        "Recent rows limit",
        min_value=0,
        value=0,
        step=500,
        help="0 uses the full available history after resampling.",
    )
    clip_outliers = st.checkbox("Clip extreme outliers", value=True)
    run_walk_forward = st.checkbox("Run walk-forward validation", value=False)

    st.divider()
    horizons: dict[str, int] = {}
    for key, config in TARGET_CONFIGS.items():
        horizons[key] = st.number_input(
            f"{config.label} periods",
            min_value=1,
            max_value=500,
            value=config.default_periods,
            step=1,
        )

    run_button = st.button("Run forecast", type="primary", width='stretch')

if not selected_targets:
    st.info("Choose at least one forecast target.")
    st.stop()

if not run_button:
    st.info("Pick the dataset and targets, then run the forecast.")
    st.stop()

results = []
for target in selected_targets:
    with st.spinner(f"Training {TARGET_CONFIGS[target].label.lower()} model..."):
        results.append(
            run_forecast(
                csv_path=dataset_path,
                load_column=load_column,
                target=target,
                periods=horizons[target],
                model_type=model_type,
                test_fraction=test_fraction,
                max_rows=int(max_rows) if max_rows else None,
                clip_outliers=clip_outliers,
                run_walk_forward=run_walk_forward,
            )
        )

summary = ", ".join(result.target_label.lower() for result in results)
st.caption(
    f"Dataset: {Path(dataset_path).name} | target column: "
    f"{'grid total' if load_column == SUM_ALL_COLUMNS else load_column} | model: {model_type} | "
    f"forecasts: {summary}"
)

tabs = st.tabs([result.target_label for result in results])
for tab, result in zip(tabs, results):
    with tab:
        render_result(result)
