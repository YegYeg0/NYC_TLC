import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config

import joblib
import modeling as p3


PHASE3_REPORTS_DIR = config.ROOT_DIR / "reports" / "phase3"
PHASE4_REPORTS_DIR = config.ROOT_DIR / "reports" / "phase4"
PHASE4_FIGURES_DIR = config.ROOT_DIR / "figures" / "phase4"
PHASE3_MODELS_DIR = config.ROOT_DIR / "models" / "phase3"


CLUSTER_NAMES = {
    0: "Peripheral dropoff sinks",
    1: "Quiet outer periphery",
    2: "Dense residential",
    3: "Office / commuter hubs",
    4: "Transit / nightlife",
    5: "Airports",
}

# Exact 34 non-OHE Phase 3 features (+ 220 LocationID OHE = 254 features)
CALENDAR_FEATURES = [
    "hour", "dayofweek", "is_weekend", "is_holiday", "is_rush_hour", "is_nightlife",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]
CYCLICAL_ONLY_FEATURES = ["hour_sin", "hour_cos", "dow_sin", "dow_cos"]

WEEKLY_LAG_FEATURES = ["net_flow_lag_168h", "pickups_lag_168h", "dropoffs_lag_168h"]
DAILY_LAG_FEATURES = [
    "net_flow_lag_24h", "net_flow_lag_48h", "pickups_lag_24h", "dropoffs_lag_24h",
]
SHORT_LAG_MOMENTUM_FEATURES = [
    "net_flow_lag_1h", "net_flow_lag_2h", "net_flow_lag_3h",
    "pickups_lag_1h", "dropoffs_lag_1h",
    "net_flow_diff_1h", "net_flow_diff_24h",
]
ROLLING_FEATURES = [
    "net_flow_roll_mean_3h", "net_flow_roll_std_3h",
    "net_flow_roll_mean_24h", "activity_roll_mean_3h",
]
SPATIAL_SPILLOVER_FEATURES = [
    "city_activity_lag_1h", "boro_net_flow_lag_1h", "other_boro_net_flow_lag_1h",
]
TRAFFIC_FEATURES = ["do_avg_speed_lag_1h", "do_avg_duration_lag_1h"]
STATIC_NUM_FEATURES = ["is_airport_zone"]

CORE_NUM_FEATURES = list(p3.BASE_FEATURES)


# Semantic groups for grouped permutation importance, ablations, and local explanations
FEATURE_GROUPS = {
    "Weekly_Lag_168h": WEEKLY_LAG_FEATURES,
    "Daily_Lags_24_48h": DAILY_LAG_FEATURES,
    "Short_Lags_1_3h_Momentum": SHORT_LAG_MOMENTUM_FEATURES,
    "Rolling_Stats_3h_24h": ROLLING_FEATURES,
    "Calendar_Cyclical": CALENDAR_FEATURES,
    "Spatial_Spillover": SPATIAL_SPILLOVER_FEATURES,
    "Traffic_Completed_Lag1h": TRAFFIC_FEATURES,
    "Zone_Identity_Static": ["LocationID", "is_airport_zone"],
}


def ensure_phase4_dirs():
    PHASE4_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PHASE4_FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_phase3_hyperparams() -> dict:
    hp_path = PHASE3_REPORTS_DIR / "hyperparameters.json"
    if hp_path.exists():
        with open(hp_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {
        "random_seed": config.RANDOM_SEED,
        "best_per_family": {
            "Ridge": {"parameters": {"alpha": 10.0}},
            "RandomForest": {
                "parameters": {
                    "n_estimators": 120,
                    "max_depth": 24,
                    "min_samples_leaf": 6,
                    "max_features": 0.7,
                }
            },
            "HistGradientBoosting": {
                "parameters": {
                    "max_iter": 200,
                    "learning_rate": 0.08,
                    "max_leaf_nodes": 31,
                    "l2_regularization": 0.1,
                }
            },
        },
    }


def load_phase3_datasets():
    """Loads train/val/test parquets """
    train_raw = pd.read_parquet(config.PROCESSED_DATA_DIR / "train_ml.parquet")
    val_raw = pd.read_parquet(config.PROCESSED_DATA_DIR / "val_ml.parquet")
    test_raw = pd.read_parquet(config.PROCESSED_DATA_DIR / "test_ml.parquet")

    enriched = p3.add_completed_trip_lags({
        "train": train_raw,
        "val": val_raw,
        "test": test_raw,
    })

    out = []
    for name in ("train", "val", "test"):
        df = enriched[name].copy()
        lag_168_date = (df["hour_ts"] - pd.Timedelta(hours=168)).dt.strftime("%Y-%m-%d")
        df["lag_168h_was_holiday"] = lag_168_date.isin(config.JAN_2025_HOLIDAYS).astype(np.int8)
        if "zone_cluster_id" in df.columns:
            df["cluster_name"] = df["zone_cluster_id"].map(CLUSTER_NAMES).fillna("Other")
        else:
            df["cluster_name"] = "Unknown"
        out.append(df)

    return out[0], out[1], out[2]


def fit_predict_median_baseline(fit_df: pd.DataFrame, eval_df: pd.DataFrame) -> np.ndarray:
    """Reuses Phase 3's exact Zone-Weekend-Hour median baseline."""
    return p3.zone_hour_median(fit_df, eval_df)


def _make_ohe():
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_model_pipeline(
    family: str,
    params: dict,
    num_features: list = None,
    include_zone_ohe: bool = True,
    seed: int = config.RANDOM_SEED,
) -> Pipeline:
    num_cols = list(CORE_NUM_FEATURES if num_features is None else num_features)

    if family == "Ridge":
        num_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        estimator = Ridge(**params)
    elif family == "RandomForest":
        num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
        estimator = RandomForestRegressor(
            **params, random_state=seed, n_jobs=-1
        )
    elif family == "HistGradientBoosting":
        num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median"))])
        estimator = HistGradientBoostingRegressor(
            **params, early_stopping=False, random_state=seed
        )
    else:
        raise ValueError(f"Unsupported model family: {family}")

    transformers = [("num", num_pipe, num_cols)]
    if include_zone_ohe:
        transformers.append(("zone_ohe", _make_ohe(), ["LocationID"]))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("prep", preprocessor), ("model", estimator)])



class Phase3JoblibAdapter:
    """Wraps a saved Phase 3 .joblib pipeline so .predict(df) accepts a raw DataFrame."""
    def __init__(self, raw_model, zone_categories):
        self.raw_model = raw_model
        self.zone_categories = list(zone_categories)

    def to_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        return p3.build_feature_matrix(df, self.zone_categories)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.raw_model.predict(self.to_matrix(df))


def load_phase3_final_models(zone_categories) -> dict:
    """Loads the frozen Train+Val models saved by run_phase3.py --final."""
    loaded = {}
    for fam in ("Ridge", "RandomForest", "HistGradientBoosting"):
        path = PHASE3_MODELS_DIR / f"{fam}.joblib"
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Run `python run_phase3.py --final` first."
            )
        loaded[fam] = Phase3JoblibAdapter(joblib.load(path), zone_categories)
    return loaded



def compute_metrics(y_true, y_pred, shortage_cutoff: float = 0.0) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred)) if np.var(y_true) > 0 else np.nan
    bias = float(np.mean(y_pred - y_true))

    actual_short = y_true < shortage_cutoff
    pred_short = y_pred < shortage_cutoff
    tp = int(np.sum(actual_short & pred_short))
    fp = int(np.sum((~actual_short) & pred_short))
    fn = int(np.sum(actual_short & (~pred_short)))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    return {
        "n_rows": len(y_true),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4) if not np.isnan(r2) else np.nan,
        "Bias_PredMinusActual": round(bias, 4),
        "Shortage_Precision": round(prec, 4),
        "Shortage_Recall": round(rec, 4),
        "Shortage_F1": round(f1, 4),
    }


def assign_time_regime(hour_series: pd.Series) -> pd.Series:
    def _map(h):
        if 0 <= h <= 5:
            return "00-05 Late Night"
        if 6 <= h <= 10:
            return "06-10 Morning Rush"
        if 11 <= h <= 16:
            return "11-16 Midday"
        if 17 <= h <= 18:
            return "17-18 Evening Rush"
        return "19-23 Late Evening"
    return hour_series.map(_map)
