from __future__ import annotations

import json
import math
import os
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

from forecast_core import (
    DATASET_DIR,
    TABULAR_MODEL_TYPES,
    DEEP_MODEL_TYPES,
    MODEL_TYPES,
    SUM_ALL_COLUMNS,
    TARGET_CONFIGS,
    run_forecast,
)

PJMW_CSV = DATASET_DIR / "PJMW_hourly.csv"
PJMW_COLUMN = "PJMW_MW"
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
TARGETS = ["hour", "day", "week"]
ALL_MODELS = list(MODEL_TYPES)


def fmt_metric(value: float, suffix: str = "") -> str:
    if value != value:
        return "n/a"
    if abs(value) >= 100:
        return f"{value:,.0f}{suffix}"
    return f"{value:,.2f}{suffix}"


def plot_forecast(result, output_path: Path) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(16, 14), sharex=False)

    history_tail = result.history.tail(900)
    axes[0].plot(history_tail["datetime"], history_tail["load"],
                 color="#1f77b4", linewidth=1.4, label="Historical load")
    axes[0].set_title("Historical Load (last 900 points)")
    axes[0].set_ylabel("MW")
    axes[0].legend(loc="upper left")
    axes[0].grid(True, alpha=0.3)
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

    holdout = result.holdout
    axes[1].plot(holdout["datetime"], holdout["actual"],
                 color="#1f77b4", linewidth=1.2, label="Actual")
    axes[1].plot(holdout["datetime"], holdout["predicted"],
                 color="#ff7f0e", linewidth=1.2, label="Predicted")
    axes[1].fill_between(holdout["datetime"],
                         holdout["actual"], holdout["predicted"],
                         alpha=0.15, color="gray", label="Error")
    axes[1].set_title("Holdout Validation: Actual vs Predicted")
    axes[1].set_ylabel("MW")
    axes[1].legend(loc="upper left")
    axes[1].grid(True, alpha=0.3)
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

    forecast = result.forecast
    axes[2].plot(forecast["datetime"], forecast["forecast"],
                 color="#2ca02c", linewidth=2, marker="o", markersize=4,
                 label="Forecast")
    axes[2].fill_between(forecast["datetime"],
                         forecast["lower_95"], forecast["upper_95"],
                         alpha=0.18, color="#2ca02c", label="95% CI")
    axes[2].axhline(y=result.peak_threshold, color="#d62728",
                    linestyle=":", linewidth=1.5, label="Peak threshold")
    axes[2].set_title(f"Future Forecast ({result.target_label})")
    axes[2].set_ylabel("MW")
    axes[2].legend(loc="upper left")
    axes[2].grid(True, alpha=0.3)
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))

    fig.suptitle(
        f"{result.target_label} Forecast | {result.model_name} | {result.load_name}",
        fontsize=14, fontweight="bold", y=0.98
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metrics_comparison(all_metrics: dict, output_path: Path) -> None:
    models = list(all_metrics.keys())
    metric_names = ["MAE", "RMSE", "MAPE", "sMAPE"]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for ax, metric in zip(axes.flat, metric_names):
        values = []
        labels = []
        for model in models:
            for target in TARGETS:
                key = f"{model}_{target}"
                if key in all_metrics[model] and metric in all_metrics[model][key]:
                    val = all_metrics[model][key][metric]
                    if val == val:
                        values.append(val)
                        labels.append(f"{model}\n({TARGET_CONFIGS[target].label})")
        if values:
            colors = plt.cm.Set2(np.linspace(0, 1, len(values)))
            bars = ax.barh(range(len(values)), values, color=colors)
            ax.set_yticks(range(len(values)))
            ax.set_yticklabels(labels, fontsize=7)
            ax.set_xlabel(metric if metric not in ("MAPE", "sMAPE") else f"{metric} (%)")
            ax.set_title(metric, fontweight="bold")
            ax.grid(True, alpha=0.3, axis="x")
            for bar, val in zip(bars, values):
                suffix = "%" if metric in ("MAPE", "sMAPE") else ""
                ax.text(bar.get_width() + max(values) * 0.02, bar.get_y() + bar.get_height() / 2,
                        fmt_metric(val, suffix), va="center", fontsize=7)

    fig.suptitle("Model Comparison: All Targets (PJMW Dataset)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_error_distribution(result, output_path: Path) -> None:
    holdout = result.holdout
    errors = holdout["error"].values

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(errors, bins=50, color="#1f77b4", edgecolor="white", alpha=0.8)
    axes[0].axvline(x=0, color="red", linestyle="--", linewidth=1.5)
    axes[0].set_title("Error Distribution")
    axes[0].set_xlabel("Error (MW)")
    axes[0].set_ylabel("Count")
    axes[0].grid(True, alpha=0.3)

    axes[1].scatter(holdout["actual"], holdout["predicted"],
                    alpha=0.3, s=8, color="#2ca02c")
    lims = [min(holdout["actual"].min(), holdout["predicted"].min()),
            max(holdout["actual"].max(), holdout["predicted"].max())]
    axes[1].plot(lims, lims, color="red", linestyle="--", linewidth=1.5, label="Perfect")
    axes[1].set_title("Actual vs Predicted")
    axes[1].set_xlabel("Actual (MW)")
    axes[1].set_ylabel("Predicted (MW)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle(f"{result.target_label} | {result.model_name} | Error Analysis",
                 fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def generate_report(all_metrics: dict, output_path: Path) -> None:
    lines = []
    lines.append("=" * 80)
    lines.append("PJMW_hourly.csv - Training Report")
    lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("=" * 80)
    lines.append("")
    lines.append("Dataset: PJMW_hourly.csv")
    lines.append("Load column: PJMW_MW")
    lines.append("Rows: 143,206 hourly observations (2002-2018)")
    lines.append("Targets: Next hour, Next day, Next week")
    lines.append(f"Models trained: {', '.join(ALL_MODELS)}")
    lines.append("")
    lines.append("=" * 40)
    lines.append("TABULAR MODELS")
    lines.append("=" * 40)

    for model in TABULAR_MODEL_TYPES:
        lines.append("-" * 60)
        lines.append(f"Model: {model}")
        lines.append("-" * 60)
        for target in TARGETS:
            key = f"{model}_{target}"
            if key in all_metrics[model]:
                m = all_metrics[model][key]
                wf = all_metrics[model].get(f"{key}_wf", {})
                config = TARGET_CONFIGS[target]
                lines.append(f"\n  Target: {config.label} ({target})")
                lines.append(f"  Rows used: {all_metrics[model].get(f'{key}_rows', 'n/a')}")
                lines.append(f"  Holdout metrics:")
                for name in ("MAE", "RMSE", "MAPE", "sMAPE"):
                    lines.append(f"    {name}: {fmt_metric(m.get(name, float('nan')), '%' if name in ('MAPE', 'sMAPE') else '')}")
                if wf:
                    lines.append(f"  Walk-forward metrics:")
                    for name in ("MAE", "RMSE", "MAPE", "sMAPE"):
                        lines.append(f"    {name}: {fmt_metric(wf.get(name, float('nan')), '%' if name in ('MAPE', 'sMAPE') else '')}")
                lines.append(f"  Peak threshold: {fmt_metric(all_metrics[model].get(f'{key}_peak', float('nan')), ' MW')}")
                lines.append(f"  Peak alerts: {all_metrics[model].get(f'{key}_alerts', 0)}")
        lines.append("")

    lines.append("=" * 40)
    lines.append("DEEP LEARNING MODELS")
    lines.append("=" * 40)

    for model in DEEP_MODEL_TYPES:
        lines.append("-" * 60)
        lines.append(f"Model: {model}")
        lines.append("-" * 60)
        for target in TARGETS:
            key = f"{model}_{target}"
            if key in all_metrics[model]:
                m = all_metrics[model][key]
                wf = all_metrics[model].get(f"{key}_wf", {})
                config = TARGET_CONFIGS[target]
                lines.append(f"\n  Target: {config.label} ({target})")
                lines.append(f"  Rows used: {all_metrics[model].get(f'{key}_rows', 'n/a')}")
                lines.append(f"  Holdout metrics:")
                for name in ("MAE", "RMSE", "MAPE", "sMAPE"):
                    lines.append(f"    {name}: {fmt_metric(m.get(name, float('nan')), '%' if name in ('MAPE', 'sMAPE') else '')}")
                if wf:
                    lines.append(f"  Walk-forward metrics:")
                    for name in ("MAE", "RMSE", "MAPE", "sMAPE"):
                        lines.append(f"    {name}: {fmt_metric(wf.get(name, float('nan')), '%' if name in ('MAPE', 'sMAPE') else '')}")
                lines.append(f"  Peak threshold: {fmt_metric(all_metrics[model].get(f'{key}_peak', float('nan')), ' MW')}")
                lines.append(f"  Peak alerts: {all_metrics[model].get(f'{key}_alerts', 0)}")
        lines.append("")

    lines.append("=" * 80)
    lines.append("END OF REPORT")
    lines.append("=" * 80)

    with open(output_path, "w") as f:
        f.write("\n".join(lines))


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    all_metrics: dict = {}

    for model_type in ALL_MODELS:
        all_metrics[model_type] = {}
        is_deep = model_type in DEEP_MODEL_TYPES
        for target in TARGETS:
            config = TARGET_CONFIGS[target]
            category = "Deep" if is_deep else "Tabular"
            max_rows = 5000 if (is_deep and target == "hour") else None
            print(f"\nTraining {model_type} ({category}) | {config.label} ({target})...")
            try:
                result = run_forecast(
                    csv_path=PJMW_CSV,
                    load_column=PJMW_COLUMN,
                    target=target,
                    periods=config.default_periods,
                    model_type=model_type,
                    test_fraction=0.2,
                    max_rows=max_rows,
                    clip_outliers=True,
                    run_walk_forward=False if is_deep else True,
                )

                key = f"{model_type}_{target}"
                all_metrics[model_type][key] = result.metrics
                all_metrics[model_type][f"{key}_wf"] = result.walk_forward_metrics or {}
                all_metrics[model_type][f"{key}_rows"] = result.rows_used
                all_metrics[model_type][f"{key}_peak"] = result.peak_threshold
                all_metrics[model_type][f"{key}_alerts"] = len(result.peak_alerts)

                safe_model = model_type.replace(" ", "_").lower()
                plot_forecast(result, REPORTS_DIR / f"forecast_{safe_model}_{target}.png")
                plot_error_distribution(result, REPORTS_DIR / f"errors_{safe_model}_{target}.png")

                csv_name = f"forecast_{safe_model}_{target}.csv"
                result.forecast.to_csv(REPORTS_DIR / csv_name, index=False)

                print(f"  MAE: {fmt_metric(result.metrics['MAE'])}")
                print(f"  RMSE: {fmt_metric(result.metrics['RMSE'])}")
                print(f"  MAPE: {fmt_metric(result.metrics['MAPE'], '%')}")
                print(f"  sMAPE: {fmt_metric(result.metrics['sMAPE'], '%')}")
                print(f"  Walk-forward: {result.walk_forward_metrics is not None}")
                print(f"  Peak alerts: {len(result.peak_alerts)}")
            except Exception as e:
                print(f"  FAILED: {e}")
                all_metrics[model_type][f"{model_type}_{target}_error"] = str(e)

    plot_metrics_comparison(all_metrics, REPORTS_DIR / "metrics_comparison.png")
    generate_report(all_metrics, REPORTS_DIR / "training_report.txt")

    with open(REPORTS_DIR / "metrics_summary.json", "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)

    print(f"\nAll done! Reports and plots saved to: {REPORTS_DIR}")
    print("Files generated:")
    for p in sorted(REPORTS_DIR.iterdir()):
        print(f"  {p.name}")


if __name__ == "__main__":
    main()