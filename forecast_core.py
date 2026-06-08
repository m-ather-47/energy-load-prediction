from __future__ import annotations

import importlib.util
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
SUM_ALL_COLUMNS = "__sum_all_numeric__"


@dataclass(frozen=True)
class TargetConfig:
    key: str
    label: str
    frequency: str
    default_periods: int
    validation_periods: int
    lags: tuple[int, ...]
    rolling_windows: tuple[int, ...]


TARGET_CONFIGS: dict[str, TargetConfig] = {
    "hour": TargetConfig(
        key="hour",
        label="Next hour",
        frequency="h",
        default_periods=24,
        validation_periods=24 * 21,
        lags=(1, 2, 3, 6, 12, 24, 48, 168),
        rolling_windows=(3, 6, 12, 24, 168),
    ),
    "day": TargetConfig(
        key="day",
        label="Next day",
        frequency="D",
        default_periods=14,
        validation_periods=90,
        lags=(1, 2, 3, 7, 14, 30, 365),
        rolling_windows=(3, 7, 14, 30, 90),
    ),
    "week": TargetConfig(
        key="week",
        label="Next week",
        frequency="W-SUN",
        default_periods=12,
        validation_periods=26,
        lags=(1, 2, 4, 8, 13, 26, 52),
        rolling_windows=(2, 4, 8, 13, 26),
    ),
}


TABULAR_MODEL_TYPES = (
    "Gradient Boosting",
    "Random Forest",
    "Ridge Regression",
)

DEEP_MODEL_TYPES = (
    "LSTM",
    "GRU",
    "1D CNN",
    "Transformer",
)

MODEL_TYPES = TABULAR_MODEL_TYPES + DEEP_MODEL_TYPES


@dataclass
class ForecastResult:
    target: str
    target_label: str
    model_name: str
    load_name: str
    metrics: dict[str, float]
    walk_forward_metrics: dict[str, float] | None
    history: Any
    holdout: Any
    forecast: Any
    peak_alerts: Any
    peak_threshold: float
    rows_used: int


def missing_packages(packages: tuple[str, ...] = ("pandas", "numpy", "sklearn")) -> list[str]:
    return [package for package in packages if importlib.util.find_spec(package) is None]


def require_packages(packages: tuple[str, ...] = ("pandas", "numpy", "sklearn")) -> None:
    missing = missing_packages(packages)
    if missing:
        joined = ", ".join(missing)
        raise RuntimeError(
            f"Missing required package(s): {joined}. Install them with "
            "`python3 -m pip install -r requirements.txt`."
        )


def _pd_np():
    require_packages(("pandas", "numpy"))
    import numpy as np
    import pandas as pd

    return pd, np


def list_dataset_files(dataset_dir: Path = DATASET_DIR) -> list[Path]:
    if not dataset_dir.exists():
        return []
    return sorted(dataset_dir.glob("*.csv"))


def infer_datetime_column(columns: list[str]) -> str:
    preferred = ("datetime", "date_time", "timestamp", "date", "time")
    lowered = {column.lower().strip(): column for column in columns}
    for name in preferred:
        if name in lowered:
            return lowered[name]
    return columns[0]


def list_load_options(csv_path: str | Path) -> list[tuple[str, str]]:
    pd, _ = _pd_np()
    df = pd.read_csv(csv_path, nrows=5)
    datetime_column = infer_datetime_column(list(df.columns))
    load_columns = [column for column in df.columns if column != datetime_column]
    options: list[tuple[str, str]] = []
    if len(load_columns) > 1:
        options.append(("Grid total (sum all numeric columns)", SUM_ALL_COLUMNS))
    options.extend((column, column) for column in load_columns)
    return options


def load_energy_series(
    csv_path: str | Path,
    load_column: str | None = None,
) -> tuple[Any, str]:
    pd, np = _pd_np()
    df = pd.read_csv(csv_path)
    if df.empty:
        raise ValueError(f"{csv_path} is empty.")

    datetime_column = infer_datetime_column(list(df.columns))
    df[datetime_column] = pd.to_datetime(df[datetime_column], errors="coerce")
    df = df.dropna(subset=[datetime_column])
    if df.empty:
        raise ValueError(f"No valid datetime values found in {csv_path}.")

    candidate_columns = [column for column in df.columns if column != datetime_column]
    if not candidate_columns:
        raise ValueError(f"No load columns found in {csv_path}.")

    for column in candidate_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if load_column in (None, SUM_ALL_COLUMNS):
        value_frame = df[candidate_columns]
        series = value_frame.sum(axis=1, min_count=1)
        load_name = "Grid_Load_MW"
    else:
        if load_column not in candidate_columns:
            raise ValueError(f"Column {load_column!r} was not found in {csv_path}.")
        series = df[load_column]
        load_name = str(load_column)

    clean = pd.DataFrame(
        {
            "datetime": df[datetime_column],
            "load": pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan),
        }
    )
    clean = clean.dropna(subset=["load"])
    if clean.empty:
        raise ValueError(f"No numeric load values found in {csv_path}.")
    return clean, load_name


def prepare_series(
    raw: Any,
    target: str,
    clip_outliers: bool = True,
) -> Any:
    pd, np = _pd_np()
    config = TARGET_CONFIGS[target]
    frame = raw.copy()
    frame = frame.sort_values("datetime")
    frame = frame.groupby("datetime", as_index=False)["load"].mean()
    frame = frame.set_index("datetime").sort_index()

    series = frame["load"].astype(float).resample(config.frequency).mean()
    series = series.replace([np.inf, -np.inf], np.nan)
    series = series.interpolate(method="time").ffill().bfill()
    series = series.dropna()

    if clip_outliers and len(series) >= 100:
        lower = series.quantile(0.005)
        upper = series.quantile(0.995)
        series = series.clip(lower=lower, upper=upper)

    return series


def _holiday_flags(index: Any) -> Any:
    pd, _ = _pd_np()
    try:
        from pandas.tseries.holiday import USFederalHolidayCalendar

        calendar = USFederalHolidayCalendar()
        holidays = calendar.holidays(
            start=index.min().normalize(),
            end=index.max().normalize(),
        )
        return index.normalize().isin(holidays).astype(int)
    except Exception:
        return pd.Series(0, index=index, dtype=int)


def _calendar_features(index: Any, target: str) -> Any:
    pd, np = _pd_np()
    frame = pd.DataFrame(index=index)
    frame["month"] = index.month
    frame["quarter"] = index.quarter
    frame["day_of_week"] = index.dayofweek
    frame["is_weekend"] = (index.dayofweek >= 5).astype(int)
    frame["is_holiday"] = _holiday_flags(index)

    if target == "hour":
        frame["hour"] = index.hour
        frame["hour_sin"] = np.sin(2 * np.pi * index.hour / 24)
        frame["hour_cos"] = np.cos(2 * np.pi * index.hour / 24)
        frame["dow_sin"] = np.sin(2 * np.pi * index.dayofweek / 7)
        frame["dow_cos"] = np.cos(2 * np.pi * index.dayofweek / 7)
        frame["year_sin"] = np.sin(2 * np.pi * index.dayofyear / 365.25)
        frame["year_cos"] = np.cos(2 * np.pi * index.dayofyear / 365.25)
    elif target == "day":
        frame["day_of_month"] = index.day
        frame["day_of_year"] = index.dayofyear
        frame["dow_sin"] = np.sin(2 * np.pi * index.dayofweek / 7)
        frame["dow_cos"] = np.cos(2 * np.pi * index.dayofweek / 7)
        frame["year_sin"] = np.sin(2 * np.pi * index.dayofyear / 365.25)
        frame["year_cos"] = np.cos(2 * np.pi * index.dayofyear / 365.25)
    else:
        iso_week = index.isocalendar().week.astype(int)
        frame["week_of_year"] = iso_week
        frame["week_sin"] = np.sin(2 * np.pi * iso_week / 52.18)
        frame["week_cos"] = np.cos(2 * np.pi * iso_week / 52.18)

    return frame


def make_feature_frame(series: Any, target: str) -> Any:
    pd, np = _pd_np()
    config = TARGET_CONFIGS[target]
    frame = _calendar_features(series.index, target)
    frame["trend"] = np.arange(len(series), dtype=float)
    frame["target"] = series.values

    for lag in config.lags:
        frame[f"lag_{lag}"] = frame["target"].shift(lag)
    for window in config.rolling_windows:
        shifted = frame["target"].shift(1)
        frame[f"rolling_mean_{window}"] = shifted.rolling(window).mean()
        frame[f"rolling_std_{window}"] = shifted.rolling(window).std()

    frame["last_diff"] = frame["target"].shift(1) - frame["target"].shift(2)
    frame["last_pct_change"] = frame["target"].shift(1).pct_change()
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()

    if frame.empty:
        raise ValueError(
            f"Not enough history for the {target} target after lag/rolling features."
        )
    return frame


def feature_columns(feature_frame: Any) -> list[str]:
    return [column for column in feature_frame.columns if column != "target"]


def _build_tabular_model(model_type: str):
    require_packages(("sklearn",))
    if model_type == "Gradient Boosting":
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            max_iter=350,
            learning_rate=0.05,
            l2_regularization=0.02,
            random_state=42,
        )
    if model_type == "Random Forest":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=250,
            min_samples_leaf=4,
            n_jobs=-1,
            random_state=42,
        )
    if model_type == "Ridge Regression":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), Ridge(alpha=4.0))
    raise ValueError(f"Unknown tabular model type: {model_type}")


class KerasFeatureRegressor:
    def __init__(self, architecture: str, epochs: int = 35, batch_size: int = 64):
        self.architecture = architecture
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.x_mean = None
        self.x_std = None
        self.y_mean = None
        self.y_std = None

    def _reshape(self, values: Any) -> Any:
        return values.reshape(values.shape[0], values.shape[1], 1)

    def fit(self, x, y):
        pd, np = _pd_np()
        if importlib.util.find_spec("tensorflow") is None:
            raise RuntimeError(
                "TensorFlow is required for deep models. Install it separately with "
                "`python3 -m pip install tensorflow`."
            )
        import tensorflow as tf

        x_values = x.to_numpy(dtype=float) if hasattr(x, "to_numpy") else np.asarray(x, dtype=float)
        y_values = y.to_numpy(dtype=float) if hasattr(y, "to_numpy") else np.asarray(y, dtype=float)

        self.x_mean = x_values.mean(axis=0)
        self.x_std = x_values.std(axis=0)
        self.x_std[self.x_std == 0] = 1.0
        self.y_mean = float(y_values.mean())
        self.y_std = float(y_values.std() or 1.0)

        x_scaled = self._reshape((x_values - self.x_mean) / self.x_std)
        y_scaled = (y_values - self.y_mean) / self.y_std
        n_features = x_scaled.shape[1]

        inputs = tf.keras.Input(shape=(n_features, 1))
        if self.architecture == "LSTM":
            x_layer = tf.keras.layers.LSTM(48)(inputs)
        elif self.architecture == "GRU":
            x_layer = tf.keras.layers.GRU(48)(inputs)
        elif self.architecture == "1D CNN":
            x_layer = tf.keras.layers.Conv1D(48, kernel_size=3, padding="same", activation="relu")(inputs)
            x_layer = tf.keras.layers.GlobalAveragePooling1D()(x_layer)
        elif self.architecture == "Transformer":
            attention = tf.keras.layers.MultiHeadAttention(num_heads=4, key_dim=16)(inputs, inputs)
            x_layer = tf.keras.layers.Add()([inputs, attention])
            x_layer = tf.keras.layers.LayerNormalization()(x_layer)
            x_layer = tf.keras.layers.GlobalAveragePooling1D()(x_layer)
        else:
            raise ValueError(f"Unknown deep model type: {self.architecture}")

        x_layer = tf.keras.layers.Dense(48, activation="relu")(x_layer)
        x_layer = tf.keras.layers.Dropout(0.1)(x_layer)
        outputs = tf.keras.layers.Dense(1)(x_layer)
        self.model = tf.keras.Model(inputs, outputs)
        self.model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss="mse")
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
            )
        ]
        validation_split = 0.1 if len(x_scaled) >= 50 else 0.0
        self.model.fit(
            x_scaled,
            y_scaled,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            callbacks=callbacks if validation_split else None,
            shuffle=False,
            verbose=0,
        )
        return self

    def predict(self, x):
        _, np = _pd_np()
        if self.model is None:
            raise RuntimeError("Model has not been fitted.")
        x_values = x.to_numpy(dtype=float) if hasattr(x, "to_numpy") else np.asarray(x, dtype=float)
        x_scaled = self._reshape((x_values - self.x_mean) / self.x_std)
        pred = self.model.predict(x_scaled, verbose=0).reshape(-1)
        return pred * self.y_std + self.y_mean


def build_model(model_type: str):
    if model_type in TABULAR_MODEL_TYPES:
        return _build_tabular_model(model_type)
    if model_type in DEEP_MODEL_TYPES:
        return KerasFeatureRegressor(model_type)
    raise ValueError(f"Unknown model type: {model_type}")


def metric_summary(actual: Any, predicted: Any) -> dict[str, float]:
    _, np = _pd_np()
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    error = actual_values - predicted_values
    non_zero = np.abs(actual_values) > 1e-9
    denominator = np.abs(actual_values) + np.abs(predicted_values)
    smape_mask = denominator > 1e-9

    return {
        "MAE": float(np.mean(np.abs(error))),
        "RMSE": float(math.sqrt(np.mean(error**2))),
        "MAPE": float(np.mean(np.abs(error[non_zero] / actual_values[non_zero])) * 100)
        if non_zero.any()
        else float("nan"),
        "sMAPE": float(np.mean(2 * np.abs(error[smape_mask]) / denominator[smape_mask]) * 100)
        if smape_mask.any()
        else float("nan"),
    }


def choose_test_size(rows: int, config: TargetConfig, requested_fraction: float) -> int:
    requested = max(1, int(rows * requested_fraction))
    requested = max(requested, min(config.validation_periods, max(1, rows // 5)))
    return min(requested, max(1, rows // 3))


def evaluate_holdout(feature_frame: Any, model_type: str, config: TargetConfig, test_fraction: float):
    pd, _ = _pd_np()
    columns = feature_columns(feature_frame)
    test_size = choose_test_size(len(feature_frame), config, test_fraction)
    train = feature_frame.iloc[:-test_size]
    test = feature_frame.iloc[-test_size:]
    if train.empty or test.empty:
        raise ValueError("Not enough rows for a time-based train/test split.")

    model = build_model(model_type)
    model.fit(train[columns], train["target"])
    predictions = model.predict(test[columns])
    metrics = metric_summary(test["target"].values, predictions)
    holdout = pd.DataFrame(
        {
            "datetime": test.index,
            "actual": test["target"].values,
            "predicted": predictions,
            "error": test["target"].values - predictions,
        }
    )
    return holdout, metrics


def walk_forward_validation(
    feature_frame: Any,
    model_type: str,
    folds: int = 3,
) -> dict[str, float]:
    _, np = _pd_np()
    columns = feature_columns(feature_frame)
    rows = len(feature_frame)
    if rows < 80:
        return {}

    minimum_train = int(rows * 0.6)
    fold_size = max(1, (rows - minimum_train) // folds)
    fold_metrics: list[dict[str, float]] = []

    for fold in range(folds):
        test_start = minimum_train + fold * fold_size
        test_end = rows if fold == folds - 1 else min(rows, test_start + fold_size)
        if test_end <= test_start:
            continue
        train = feature_frame.iloc[:test_start]
        test = feature_frame.iloc[test_start:test_end]
        model = build_model(model_type)
        model.fit(train[columns], train["target"])
        predictions = model.predict(test[columns])
        fold_metrics.append(metric_summary(test["target"].values, predictions))

    if not fold_metrics:
        return {}

    keys = fold_metrics[0].keys()
    return {key: float(np.nanmean([metrics[key] for metrics in fold_metrics])) for key in keys}


def _single_future_feature(values: Any, timestamp: Any, target: str, trend: int) -> dict[str, float]:
    _, np = _pd_np()
    config = TARGET_CONFIGS[target]
    row = _calendar_features(type(values.index)([timestamp]), target).iloc[0].to_dict()
    row["trend"] = float(trend)

    history = values.astype(float)
    for lag in config.lags:
        row[f"lag_{lag}"] = float(history.iloc[-lag]) if len(history) >= lag else float(history.iloc[0])
    for window in config.rolling_windows:
        tail = history.iloc[-window:] if len(history) >= window else history
        row[f"rolling_mean_{window}"] = float(tail.mean())
        row[f"rolling_std_{window}"] = float(tail.std(ddof=1) if len(tail) > 1 else 0.0)

    row["last_diff"] = float(history.iloc[-1] - history.iloc[-2]) if len(history) >= 2 else 0.0
    if len(history) >= 2 and abs(float(history.iloc[-2])) > 1e-9:
        row["last_pct_change"] = float((history.iloc[-1] - history.iloc[-2]) / history.iloc[-2])
    else:
        row["last_pct_change"] = 0.0
    return row


def forecast_future(
    model: Any,
    series: Any,
    target: str,
    periods: int,
    residual_std: float,
    columns: list[str],
) -> Any:
    pd, np = _pd_np()
    config = TARGET_CONFIGS[target]
    offset = pd.tseries.frequencies.to_offset(config.frequency)
    future_index = pd.date_range(
        start=series.index[-1] + offset,
        periods=periods,
        freq=config.frequency,
    )

    values = series.copy()
    rows: list[dict[str, float]] = []
    for step, timestamp in enumerate(future_index, start=1):
        row = _single_future_feature(values, timestamp, target, len(values))
        feature_row = pd.DataFrame([row], columns=columns).fillna(0.0)
        prediction = float(model.predict(feature_row)[0])
        prediction = max(0.0, prediction)
        values.loc[timestamp] = prediction

        interval = 1.96 * residual_std * math.sqrt(step)
        rows.append(
            {
                "datetime": timestamp,
                "forecast": prediction,
                "lower_95": max(0.0, prediction - interval),
                "upper_95": prediction + interval,
                "step": step,
            }
        )

    return pd.DataFrame(rows)


def make_peak_alerts(forecast: Any, series: Any, quantile: float = 0.95) -> tuple[Any, float]:
    threshold = float(series.quantile(quantile))
    alerts = forecast.loc[forecast["forecast"] >= threshold].copy()
    if not alerts.empty:
        alerts["above_threshold"] = alerts["forecast"] - threshold
    return alerts, threshold


def run_forecast(
    csv_path: str | Path,
    load_column: str | None,
    target: str,
    periods: int | None = None,
    model_type: str = "Gradient Boosting",
    test_fraction: float = 0.2,
    max_rows: int | None = None,
    clip_outliers: bool = True,
    run_walk_forward: bool = False,
) -> ForecastResult:
    if target not in TARGET_CONFIGS:
        raise ValueError(f"Unknown target {target!r}. Choose from: {', '.join(TARGET_CONFIGS)}")
    if model_type not in MODEL_TYPES:
        raise ValueError(f"Unknown model {model_type!r}. Choose from: {', '.join(MODEL_TYPES)}")

    config = TARGET_CONFIGS[target]
    raw, load_name = load_energy_series(csv_path, load_column)
    series = prepare_series(raw, target, clip_outliers=clip_outliers)
    if max_rows and max_rows > 0:
        series = series.tail(max_rows)
    if len(series) < max(max(config.lags), max(config.rolling_windows)) + 20:
        raise ValueError(
            f"Not enough {target} history after preprocessing. "
            f"Got {len(series)} rows."
        )

    features = make_feature_frame(series, target)
    holdout, metrics = evaluate_holdout(features, model_type, config, test_fraction)
    residual_std = float(holdout["error"].std() or 0.0)

    columns = feature_columns(features)
    final_model = build_model(model_type)
    final_model.fit(features[columns], features["target"])
    periods = periods or config.default_periods
    forecast = forecast_future(final_model, series, target, periods, residual_std, columns)
    alerts, threshold = make_peak_alerts(forecast, series)

    wf_metrics = None
    if run_walk_forward:
        wf_metrics = walk_forward_validation(features, model_type, folds=3)

    history = series.reset_index()
    history.columns = ["datetime", "load"]

    return ForecastResult(
        target=target,
        target_label=config.label,
        model_name=model_type,
        load_name=load_name,
        metrics=metrics,
        walk_forward_metrics=wf_metrics,
        history=history,
        holdout=holdout,
        forecast=forecast,
        peak_alerts=alerts,
        peak_threshold=threshold,
        rows_used=len(series),
    )
