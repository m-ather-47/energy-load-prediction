from __future__ import annotations

import argparse
from pathlib import Path

from forecast_core import (
    MODEL_TYPES,
    SUM_ALL_COLUMNS,
    TARGET_CONFIGS,
    list_dataset_files,
    run_forecast,
)


def parse_args() -> argparse.Namespace:
    default_dataset = Path("dataset/PJM_Load_hourly.csv")
    if not default_dataset.exists():
        files = list_dataset_files()
        default_dataset = files[0] if files else Path("dataset")

    parser = argparse.ArgumentParser(description="Train energy load forecasts.")
    parser.add_argument("--file", default=str(default_dataset), help="CSV file from the dataset folder.")
    parser.add_argument(
        "--column",
        default=None,
        help=(
            "Load column to forecast. Omit to use the available load column, or the "
            f"grid total for multi-column files. Use {SUM_ALL_COLUMNS!r} explicitly "
            "to sum all numeric columns."
        ),
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["hour", "day", "week"],
        choices=list(TARGET_CONFIGS),
        help="Forecast targets to train.",
    )
    parser.add_argument("--model", default="Gradient Boosting", choices=MODEL_TYPES)
    parser.add_argument("--hour-periods", type=int, default=TARGET_CONFIGS["hour"].default_periods)
    parser.add_argument("--day-periods", type=int, default=TARGET_CONFIGS["day"].default_periods)
    parser.add_argument("--week-periods", type=int, default=TARGET_CONFIGS["week"].default_periods)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--max-rows", type=int, default=0, help="0 uses full history after resampling.")
    parser.add_argument("--no-clip-outliers", action="store_true")
    parser.add_argument("--walk-forward", action="store_true")
    parser.add_argument("--save-forecasts", action="store_true", help="Write forecast CSV files in this folder.")
    return parser.parse_args()


def print_metrics(label: str, metrics: dict[str, float]) -> None:
    print(f"{label}:")
    for name in ("MAE", "RMSE", "MAPE", "sMAPE"):
        value = metrics.get(name)
        if value != value:
            formatted = "n/a"
        elif name in {"MAPE", "sMAPE"}:
            formatted = f"{value:.2f}%"
        else:
            formatted = f"{value:,.2f}"
        print(f"  {name}: {formatted}")


def main() -> None:
    args = parse_args()
    periods_by_target = {
        "hour": args.hour_periods,
        "day": args.day_periods,
        "week": args.week_periods,
    }

    for target in args.targets:
        result = run_forecast(
            csv_path=args.file,
            load_column=args.column,
            target=target,
            periods=periods_by_target[target],
            model_type=args.model,
            test_fraction=args.test_fraction,
            max_rows=args.max_rows or None,
            clip_outliers=not args.no_clip_outliers,
            run_walk_forward=args.walk_forward,
        )
        print()
        print(f"{result.target_label} forecast using {result.model_name}")
        print(f"Rows used: {result.rows_used:,} | Load: {result.load_name}")
        print_metrics("Holdout validation", result.metrics)
        if result.walk_forward_metrics:
            print_metrics("Walk-forward validation", result.walk_forward_metrics)
        print(f"Peak threshold: {result.peak_threshold:,.2f} MW")
        print(f"Peak alerts: {len(result.peak_alerts)}")

        if args.save_forecasts:
            output = Path(f"forecast_{target}.csv")
            result.forecast.to_csv(output, index=False)
            print(f"Saved {output}")


if __name__ == "__main__":
    main()
