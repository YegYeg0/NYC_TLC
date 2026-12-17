"""Phase 3

Forecasting contract
--------------------
* Observation: one (LocationID, hour_ts) zone-hour.
* Target: net_flow = dropoffs - pickups during hour t.
* Forecast time: start of hour t. Predictors must therefore be known by t-1.
* Evaluation: chronological Train -> Validation -> locked Test.

This module never uses current-hour pickups, dropoffs, net_flow, or trip aggregates.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "net_flow"
RANDOM_SEED = 42

CALENDAR_FEATURES = [
    "hour", "dayofweek", "is_weekend", "is_holiday", "is_rush_hour",
    "is_nightlife", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]
LAG_FEATURES = (
    [f"net_flow_lag_{k}h" for k in (1, 2, 3, 24, 48, 168)]
    + [f"{name}_lag_{k}h" for name in ("pickups", "dropoffs") for k in (1, 24, 168)]
    + [
        "net_flow_diff_1h", "net_flow_diff_24h",
        "net_flow_roll_mean_3h", "net_flow_roll_std_3h",
        "net_flow_roll_mean_24h", "activity_roll_mean_3h",
        "city_activity_lag_1h", "boro_net_flow_lag_1h",
        "other_boro_net_flow_lag_1h",
        "do_avg_speed_lag_1h", "do_avg_duration_lag_1h",
    ]
)
BASE_FEATURES = CALENDAR_FEATURES + LAG_FEATURES + ["is_airport_zone"]


def add_completed_trip_lags(splits: Mapping[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Add lagged dropoff-trip speed/duration, preserving split boundaries.

    A trip assigned to dropoff hour t-1 has ended before hour t starts. This is
    better for an at-the-start-of-hour forecast than pickup
    aggregates, which can include trips still in progress at the forecast time.
    The input split frames must cover consecutive hours for each zone.
    """
    if not splits:
        raise ValueError("splits must contain at least one DataFrame")

    frames = []
    for split_name, frame in splits.items():
        required = {"LocationID", "hour_ts", "do_avg_speed", "do_avg_duration"}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(
                "Cannot construct completed-trip lags; missing columns: "
                + ", ".join(sorted(missing))
            )
        part = frame.copy()
        part["hour_ts"] = pd.to_datetime(part["hour_ts"])
        part["_phase3_split"] = split_name
        frames.append(part)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["LocationID", "hour_ts"], kind="mergesort")
    if combined.duplicated(["LocationID", "hour_ts"]).any():
        raise ValueError("Duplicate (LocationID, hour_ts) rows found across splits")

    grouped = combined.groupby("LocationID", sort=False)
    previous_time = grouped["hour_ts"].shift(1)
    is_previous_hour = (combined["hour_ts"] - previous_time) == pd.Timedelta(hours=1)
    combined["do_avg_speed_lag_1h"] = grouped["do_avg_speed"].shift(1).where(is_previous_hour)
    combined["do_avg_duration_lag_1h"] = grouped["do_avg_duration"].shift(1).where(is_previous_hour)

    output: Dict[str, pd.DataFrame] = {}
    for split_name in splits:
        output[split_name] = (
            combined.loc[combined["_phase3_split"] == split_name]
            .drop(columns="_phase3_split")
            .sort_values(["hour_ts", "LocationID"])
            .reset_index(drop=True)
        )
    return output


def get_zone_categories(train_df: pd.DataFrame) -> list:
    """Use only zone IDs present in the training split for fixed one-hot columns."""
    return sorted(pd.to_numeric(train_df["LocationID"], errors="raise").astype(int).unique().tolist())


def build_feature_matrix(df: pd.DataFrame, zone_categories: Sequence[int]) -> pd.DataFrame:
    """Build a numeric, fixed-width feature matrix with no target-derived stats.

    Train-only zone means and Phase-2 cluster labels are intentionally excluded:
    they were computed over the complete Jan 1-21 Train window, so for early
    training timestamps they contain information from later hours in Train.
    Static zone identity is represented by one-hot LocationID instead.
    """
    missing = [c for c in BASE_FEATURES if c not in df.columns]
    if missing:
        raise ValueError("Missing required Phase-3 feature columns: " + ", ".join(missing))

    X = df[BASE_FEATURES].copy()
    ids = pd.to_numeric(df["LocationID"], errors="raise").astype(int)
    zone_dummies = pd.get_dummies(ids.astype(str), prefix="zone", dtype=np.int8)
    expected = [f"zone_{int(zone)}" for zone in zone_categories]
    zone_dummies = zone_dummies.reindex(columns=expected, fill_value=0)
    X = pd.concat([X.reset_index(drop=True), zone_dummies.reset_index(drop=True)], axis=1)
    X = X.replace([np.inf, -np.inf], np.nan)
    return X.astype(np.float32)


def get_features_and_target(
    df: pd.DataFrame, zone_categories: Sequence[int] | None = None
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Compatibility helper: create X and y for one already lag-enriched split."""
    if zone_categories is None:
        zone_categories = get_zone_categories(df)
    X = build_feature_matrix(df, zone_categories)
    y = pd.to_numeric(df[TARGET], errors="raise").to_numpy(dtype=float)
    return X, y


def zone_hour_median(fit_df: pd.DataFrame, eval_df: pd.DataFrame) -> np.ndarray:
    """ baseline learned only from fit data: zone x weekend x hour median."""
    keys = ["LocationID", "is_weekend", "hour"]
    table = fit_df.groupby(keys, observed=True)[TARGET].median().rename("prediction").reset_index()
    result = eval_df[keys].merge(table, on=keys, how="left", sort=False)["prediction"]
    return result.fillna(float(fit_df[TARGET].median())).to_numpy(dtype=float)


def baseline_predictions(fit_df: pd.DataFrame, eval_df: pd.DataFrame) -> Dict[str, np.ndarray]:
    """Simple, reproducible baselines; all lag inputs are available at time t."""
    required = ["net_flow_lag_1h", "net_flow_lag_168h"]
    missing = [c for c in required if c not in eval_df.columns]
    if missing:
        raise ValueError("Missing baseline lag columns: " + ", ".join(missing))
    return {
        "Baseline_Zero": np.zeros(len(eval_df), dtype=float),
        "Baseline_LastHour": eval_df["net_flow_lag_1h"].to_numpy(dtype=float),
        "Baseline_LastWeek": eval_df["net_flow_lag_168h"].to_numpy(dtype=float),
        "Baseline_ZoneWeekendHourMedian": zone_hour_median(fit_df, eval_df),
    }


def make_model(family: str, params: dict, seed: int = RANDOM_SEED) -> Pipeline:
    """Create a preprocessing/model pipeline; learned preprocessing fits on fit data only."""
    if family == "Ridge":
        estimator = Ridge(**params)
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ])
    if family == "RandomForest":
        estimator = RandomForestRegressor(
            **params, random_state=seed, n_jobs=-1
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ])
    if family == "HistGradientBoosting":
        estimator = HistGradientBoostingRegressor(
            **params, early_stopping=False, random_state=seed
        )
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", estimator),
        ])
    raise ValueError(f"Unknown model family: {family}")


DEFAULT_SEARCH_SPACE = {
    "Ridge": [
        {"alpha": 0.1}, {"alpha": 1.0}, {"alpha": 10.0},
    ],
    "RandomForest": [
        {"n_estimators": 120, "max_depth": 16, "min_samples_leaf": 3,
         "max_features": 0.7},
        {"n_estimators": 120, "max_depth": 24, "min_samples_leaf": 6,
         "max_features": 0.7},
    ],
    "HistGradientBoosting": [
        {"max_iter": 200, "learning_rate": 0.05, "max_leaf_nodes": 15,
         "l2_regularization": 0.1},
        {"max_iter": 200, "learning_rate": 0.08, "max_leaf_nodes": 31,
         "l2_regularization": 0.1},
        {"max_iter": 350, "learning_rate": 0.05, "max_leaf_nodes": 15,
         "l2_regularization": 1.0},
    ],
}


def tune_models(
    search_space: Mapping[str, Sequence[dict]],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    seed: int = RANDOM_SEED,
) -> Tuple[dict, pd.DataFrame]:
    """Tune each model family using Validation MAE; Test is never used here."""
    best: dict = {}
    records = []
    for family, candidates in search_space.items():
        if not candidates:
            raise ValueError(f"Empty hyperparameter search space for {family}")
        for params in candidates:
            model = make_model(family, params, seed)
            model.fit(X_train, y_train)
            pred_train = model.predict(X_train)
            pred_val = model.predict(X_val)
            train_mae = mean_absolute_error(y_train, pred_train)
            val_mae = mean_absolute_error(y_val, pred_val)
            records.append({
                "family": family,
                "parameters": repr(params),
                "train_MAE": float(train_mae),
                "validation_MAE": float(val_mae),
            })
            if family not in best or val_mae < best[family]["validation_MAE"]:
                best[family] = {
                    "parameters": dict(params),
                    "validation_MAE": float(val_mae),
                    "model": model,
                }
            print(f"{family:22s} validation MAE={val_mae:8.3f} | {params}")
    return best, pd.DataFrame(records)


def evaluate_metrics(
    y_true: Iterable[float], y_pred: Iterable[float], label: str = "Model",
    shortage_threshold: float = 0.0,
) -> dict:
    """Regression metrics plus threshold-based shortage precision/recall."""
    y = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    if y.shape != pred.shape:
        raise ValueError(f"Shape mismatch: y_true={y.shape}, y_pred={pred.shape}")
    if not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError("Targets and predictions must be finite before evaluation")

    actual_shortage = y < shortage_threshold
    predicted_shortage = pred < shortage_threshold
    true_positive = int(np.sum(actual_shortage & predicted_shortage))
    precision = true_positive / int(predicted_shortage.sum()) if predicted_shortage.any() else np.nan
    recall = true_positive / int(actual_shortage.sum()) if actual_shortage.any() else np.nan
    return {
        "Model": label,
        "MAE": float(mean_absolute_error(y, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y, pred))),
        "R2": float(r2_score(y, pred)) if len(y) > 1 else np.nan,
        "shortage_precision": float(precision),
        "shortage_recall": float(recall),
        "actual_shortage_rate": float(actual_shortage.mean()),
        "predicted_shortage_rate": float(predicted_shortage.mean()),
    }


def moving_block_bootstrap_mae(
    df: pd.DataFrame,
    predictions: Mapping[str, np.ndarray],
    reference: str,
    n_iterations: int = 1000,
    block_hours: int = 24,
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Moving-block bootstrap over hours, keeping all zones in each sampled hour.

    This respects both within-hour cross-zone dependence and short-range temporal
    dependence better than resampling individual zone-hour rows independently.
    The reported model-reference difference is paired on the same sampled hours.
    """
    if reference not in predictions:
        raise KeyError(f"Reference prediction '{reference}' is not in predictions")
    work = df[["hour_ts", TARGET]].copy()
    work["hour_ts"] = pd.to_datetime(work["hour_ts"])
    hours = np.array(sorted(work["hour_ts"].unique()))
    if len(hours) == 0:
        raise ValueError("Cannot bootstrap an empty evaluation set")
    block = max(1, min(int(block_hours), len(hours)))

    hourly_counts = work.groupby("hour_ts", sort=True).size().reindex(hours).to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(len(hours) / block))
    starts = rng.integers(0, len(hours) - block + 1, size=(n_iterations, n_blocks))
    sampled_hour_indices = (
        starts[:, :, None] + np.arange(block)[None, None, :]
    ).reshape(n_iterations, -1)[:, :len(hours)]
    sampled_counts = hourly_counts[sampled_hour_indices].sum(axis=1)

    y = work[TARGET].to_numpy(dtype=float)
    hour_codes = pd.factorize(work["hour_ts"], sort=True)[0]
    results: Dict[str, np.ndarray] = {}
    for name, pred in predictions.items():
        pred = np.asarray(pred, dtype=float)
        if pred.shape != y.shape:
            raise ValueError(f"Prediction length mismatch for {name}")
        absolute_error_by_hour = np.bincount(
            hour_codes, weights=np.abs(y - pred), minlength=len(hours)
        )
        sampled_error = absolute_error_by_hour[sampled_hour_indices].sum(axis=1)
        results[name] = sampled_error / sampled_counts

    rows = []
    reference_mae = results[reference]
    for name, boot_mae in results.items():
        delta = boot_mae - reference_mae
        rows.append({
            "Model": name,
            "MAE_CI_low": float(np.percentile(boot_mae, 2.5)),
            "MAE_CI_high": float(np.percentile(boot_mae, 97.5)),
            f"delta_vs_{reference}_CI_low": float(np.percentile(delta, 2.5)),
            f"delta_vs_{reference}_CI_high": float(np.percentile(delta, 97.5)),
        })
    return pd.DataFrame(rows)


def subgroup_error_table(
    df: pd.DataFrame, y_pred: np.ndarray, baseline_pred: np.ndarray | None = None
) -> pd.DataFrame:
    """Evaluate errors by borough, zone, hour, date, and Phase-2"""
    work = df.copy().reset_index(drop=True)
    pred = np.asarray(y_pred, dtype=float)
    if len(work) != len(pred):
        raise ValueError("Prediction length does not match evaluation DataFrame")
    work["absolute_error"] = np.abs(work[TARGET].to_numpy(dtype=float) - pred)
    work["signed_error"] = pred - work[TARGET].to_numpy(dtype=float)
    if baseline_pred is not None:
        work["baseline_absolute_error"] = np.abs(
            work[TARGET].to_numpy(dtype=float) - np.asarray(baseline_pred, dtype=float)
        )

    group_specs = {
        "borough": "Borough",
        "zone": "Zone",
        "hour_of_day": "hour",
        "date": "_date",
    }
    if "zone_cluster_id" in work.columns:
        group_specs["phase2_cluster"] = "zone_cluster_id"
    work["_date"] = pd.to_datetime(work["hour_ts"]).dt.strftime("%Y-%m-%d")

    outputs = []
    for group_type, column in group_specs.items():
        grouped = work.groupby(column, dropna=False, observed=True)
        table = grouped.agg(
            n=("absolute_error", "size"),
            MAE=("absolute_error", "mean"),
            mean_signed_error=("signed_error", "mean"),
        ).reset_index().rename(columns={column: "group"})
        table.insert(0, "group_type", group_type)
        if baseline_pred is not None:
            base = grouped["baseline_absolute_error"].mean().to_numpy()
            table["baseline_MAE"] = base
            table["MAE_improvement_vs_baseline"] = table["baseline_MAE"] - table["MAE"]
        outputs.append(table)
    return pd.concat(outputs, ignore_index=True)


def largest_error_cases(df: pd.DataFrame, y_pred: np.ndarray, n: int = 50) -> pd.DataFrame:
    """Return the largest absolute-error zone-hours for qualitative inspection."""
    cols = [c for c in [
        "hour_ts", "LocationID", "Zone", "Borough", "pickups", "dropoffs",
        "net_flow", "net_flow_lag_1h", "net_flow_lag_168h", "is_holiday",
    ] if c in df.columns]
    out = df[cols].copy().reset_index(drop=True)
    out["prediction"] = np.asarray(y_pred, dtype=float)
    out["signed_error"] = out["prediction"] - out[TARGET]
    out["absolute_error"] = out["signed_error"].abs()
    return out.sort_values("absolute_error", ascending=False).head(n)


def plot_test_results(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    baseline_pred: np.ndarray,
    output_dir: Path,
    baseline_label: str = "Best baseline",
) -> None:

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    y = df[TARGET].to_numpy(dtype=float)
    pred = np.asarray(y_pred, dtype=float)
    baseline = np.asarray(baseline_pred, dtype=float)

    # Error by hour of day
    temp = pd.DataFrame({
        "hour": df["hour"].to_numpy(),
        "model_error": np.abs(y - pred),
        "baseline_error": np.abs(y - baseline),
    })
    by_hour = temp.groupby("hour").mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(by_hour.index, by_hour["model_error"], marker="o", label="Selected model")
    ax.plot(by_hour.index, by_hour["baseline_error"], marker="o", label=baseline_label)
    ax.set(title="Test MAE by Hour of Day", xlabel="Hour of day", ylabel="Mean absolute error (taxis/hour)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "fig_test_mae_by_hour.png", dpi=200)
    plt.close(fig)

    # Predicted versus actual
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(y, pred, s=5, alpha=0.2)
    low = float(min(y.min(), pred.min()))
    high = float(max(y.max(), pred.max()))
    ax.plot([low, high], [low, high], "k--", linewidth=1)
    ax.set(title="Test: Predicted vs Actual Net Flow", xlabel="Actual net_flow", ylabel="Predicted net_flow")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output_dir / "fig_test_predicted_vs_actual.png", dpi=200)
    plt.close(fig)

    # Citywide mean actual and predicted net-flow by hour
    time_frame = pd.DataFrame({
        "hour_ts": pd.to_datetime(df["hour_ts"]).to_numpy(),
        "actual": y,
        "predicted": pred,
    }).groupby("hour_ts", as_index=False).mean(numeric_only=True)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(time_frame["hour_ts"], time_frame["actual"], label="Actual mean zone net-flow", linewidth=1.2)
    ax.plot(time_frame["hour_ts"], time_frame["predicted"], label="Predicted mean zone net-flow", linewidth=1.2)
    ax.set(title="Test Period: Mean Zone Net Flow Over Time", xlabel="Hour", ylabel="Mean net_flow (taxis/hour)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "fig_test_mean_net_flow_over_time.png", dpi=200)
    plt.close(fig)
