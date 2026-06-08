# Energy Load Forecasting

This project builds forecasts directly from the CSV files in `dataset/`. It supports all three requested targets:

- Next hour: hourly resampling and hourly load forecasts.
- Next day: daily mean load forecasts.
- Next week: weekly mean load forecasts.

The system prepares the data, handles missing values, clips extreme outliers, creates calendar/holiday, lag, and rolling-window features, trains with a time-based holdout split, can run walk-forward validation, and shows MAE, RMSE, MAPE, sMAPE, confidence intervals, and peak-load alerts.

## Install

```bash
python3 -m pip install -r requirements.txt
```

TensorFlow is optional. Install it only if you want to use the LSTM, GRU, 1D CNN, or Transformer choices:

```bash
python3 -m pip install tensorflow
```

## Dashboard

```bash
streamlit run app.py
```

Use the sidebar to choose a dataset, target load column, forecast targets, model, validation split, and future horizon. The default run trains all three targets: hour, day, and week.

## CLI Training

```bash
python3 train.py --file dataset/PJM_Load_hourly.csv --targets hour day week --save-forecasts
```

For multi-column files such as `pjm_hourly_est.csv`, use the grid-level total:

```bash
python3 train.py --file dataset/pjm_hourly_est.csv --column __sum_all_numeric__ --targets hour day week
```

Forecast CSVs are written to this parent folder when `--save-forecasts` is used. No project subfolder is required.

## PJMW Dataset — Full Training Results

The PJMW_hourly.csv dataset (143,206 hourly observations, 2002–2018) was trained across **7 models** — 3 tabular (Gradient Boosting, Random Forest, Ridge Regression) and 4 deep learning (LSTM, GRU, 1D CNN, Transformer) — on all 3 forecast targets (hour, day, week). Tabular models include walk-forward validation; deep models use holdout only (hour target uses last 5,000 rows for CPU feasibility). All outputs are stored in **`reports/`**.

### How to reproduce

```bash
conda activate workenv
python3 train_pjmw.py
```

### Reports & Plots

#### Core Reports

| File | Description |
|------|-------------|
| `reports/training_report.txt` | Full text report — all metrics for all 7 models |
| `reports/metrics_summary.json` | Machine-readable metrics JSON |
| `reports/metrics_comparison.png` | Bar chart comparing all models across all targets |

#### Tabular Model Forecast Plots

| File | Description |
|------|-------------|
| `reports/forecast_gradient_boosting_hour.png` | GB hourly: history + holdout + future |
| `reports/forecast_gradient_boosting_day.png` | GB daily: history + holdout + future |
| `reports/forecast_gradient_boosting_week.png` | GB weekly: history + holdout + future |
| `reports/forecast_random_forest_hour.png` | RF hourly: history + holdout + future |
| `reports/forecast_random_forest_day.png` | RF daily: history + holdout + future |
| `reports/forecast_random_forest_week.png` | RF weekly: history + holdout + future |
| `reports/forecast_ridge_regression_hour.png` | Ridge hourly: history + holdout + future |
| `reports/forecast_ridge_regression_day.png` | Ridge daily: history + holdout + future |
| `reports/forecast_ridge_regression_week.png` | Ridge weekly: history + holdout + future |

#### Deep Learning Model Forecast Plots

| File | Description |
|------|-------------|
| `reports/forecast_lstm_hour.png` | LSTM hourly: history + holdout + future |
| `reports/forecast_lstm_day.png` | LSTM daily: history + holdout + future |
| `reports/forecast_lstm_week.png` | LSTM weekly: history + holdout + future |
| `reports/forecast_gru_hour.png` | GRU hourly: history + holdout + future |
| `reports/forecast_gru_day.png` | GRU daily: history + holdout + future |
| `reports/forecast_gru_week.png` | GRU weekly: history + holdout + future |
| `reports/forecast_1d_cnn_hour.png` | 1D CNN hourly: history + holdout + future |
| `reports/forecast_1d_cnn_day.png` | 1D CNN daily: history + holdout + future |
| `reports/forecast_1d_cnn_week.png` | 1D CNN weekly: history + holdout + future |
| `reports/forecast_transformer_hour.png` | Transformer hourly: history + holdout + future |
| `reports/forecast_transformer_day.png` | Transformer daily: history + holdout + future |
| `reports/forecast_transformer_week.png` | Transformer weekly: history + holdout + future |

#### Error Analysis Plots (all 7 models × 3 targets)

| Pattern | Description |
|---------|-------------|
| `reports/errors_{model}_{target}.png` | Error histogram + actual-vs-predicted scatter |
| 21 files total | Covers GB, RF, Ridge, LSTM, GRU, 1D CNN, Transformer × hour/day/week |

#### Forecast CSVs (all 7 models × 3 targets)

| Pattern | Description |
|---------|-------------|
| `reports/forecast_{model}_{target}.csv` | Future forecast values with 95% confidence intervals |
| 21 files total | Covers GB, RF, Ridge, LSTM, GRU, 1D CNN, Transformer × hour/day/week |

### Metrics Summary — Tabular Models

| Model | Target | MAE | RMSE | MAPE | sMAPE | WF MAE | WF MAPE |
|-------|--------|-----|------|------|-------|--------|---------|
| Gradient Boosting | Hour | 49.60 | 64.16 | 0.90% | 0.90% | 49.85 | 0.90% |
| Gradient Boosting | Day | 227 | 305 | 4.01% | 3.98% | 236 | 4.11% |
| Gradient Boosting | Week | 325 | 420 | 5.75% | 5.69% | 331 | 5.79% |
| Random Forest | Hour | 52.27 | 68.81 | 0.95% | 0.95% | 52.98 | 0.96% |
| Random Forest | Day | 227 | 304 | 4.02% | 4.01% | 233 | 4.07% |
| Random Forest | Week | 307 | 393 | 5.42% | 5.37% | 301 | 5.25% |
| Ridge Regression | Hour | 75.77 | 98.54 | 1.38% | 1.38% | 78.72 | 1.43% |
| Ridge Regression | Day | 232 | 307 | 4.10% | 4.10% | 236 | 4.13% |
| Ridge Regression | Week | 294 | 380 | 5.17% | 5.15% | 288 | 5.03% |

### Metrics Summary — Deep Learning Models

| Model | Target | Rows | MAE | RMSE | MAPE | sMAPE |
|-------|--------|------|-----|------|------|-------|
| LSTM | Hour | 5,000 | 257 | 307 | 4.20% | 4.30% |
| LSTM | Day | 5,969 | 289 | 375 | 5.18% | 5.12% |
| LSTM | Week | 853 | 325 | 414 | 5.81% | 5.72% |
| GRU | Hour | 5,000 | 276 | 332 | 4.62% | 4.76% |
| GRU | Day | 5,969 | 299 | 388 | 5.40% | 5.29% |
| GRU | Week | 853 | 323 | 410 | 5.78% | 5.71% |
| 1D CNN | Hour | 5,000 | 413 | 505 | 7.01% | 7.09% |
| 1D CNN | Day | 5,969 | 386 | 490 | 6.99% | 6.89% |
| 1D CNN | Week | 853 | 426 | 522 | 7.87% | 7.63% |
| Transformer | Hour | 5,000 | 924 | 1,101 | 15.60% | 15.68% |
| Transformer | Day | 5,969 | 596 | 740 | 10.81% | 10.65% |
| Transformer | Week | 853 | 498 | 611 | 9.04% | 8.92% |

**Key findings:**
- **Tabular models dominate:** Gradient Boosting achieves MAPE 0.90% on hourly target, far outperforming all deep models.
- **LSTM is the best deep model:** MAPE 4.20% on hourly, competitive with tabular models on daily/weekly targets.
- **1D CNN and Transformer underperform:** These architectures need more tuning/hyperparameter search and GPU training to be competitive.
- **Walk-forward validation** (tabular only) confirms holdout metrics are stable and not overfit.
- Deep model hourly targets used only last 5,000 rows for CPU feasibility; full-history training would require GPU.