import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error

from src import config
from src.phase4_common import (
    CORE_NUM_FEATURES,
    FEATURE_GROUPS,
    PHASE4_FIGURES_DIR,
    PHASE4_REPORTS_DIR,
)


def _grouped_permutation_importance(model, X_df: pd.DataFrame, y_true: np.ndarray, groups: dict, n_repeats: int = 8, seed: int = 42):
    """
    shuffles all columns in each semantic feature group together.
    """
    rng = np.random.default_rng(seed)
    base_mae = mean_absolute_error(y_true, model.predict(X_df))
    rows = []

    for group_name, cols in groups.items():
        present_cols = [c for c in cols if c in X_df.columns]
        if not present_cols:
            continue
        deltas = []
        for _ in range(n_repeats):
            X_perm = X_df.copy()
            perm_idx = rng.permutation(len(X_df))
            for c in present_cols:
                X_perm[c] = X_df[c].values[perm_idx]
            perm_mae = mean_absolute_error(y_true, model.predict(X_perm))
            deltas.append(perm_mae - base_mae)
        rows.append({
            "feature_group": group_name,
            "num_raw_cols": len(present_cols),
            "mae_increase_mean": float(np.mean(deltas)),
            "mae_increase_std": float(np.std(deltas)),
        })
    return pd.DataFrame(rows).sort_values("mae_increase_mean", ascending=False).reset_index(drop=True)


def _individual_permutation_importance(model, X_df: pd.DataFrame, y_true: np.ndarray, n_repeats: int = 5, seed: int = 42):
    """Permutes each of the 34 core numeric features individually plus LocationID (220 OHE cols) as one unit."""
    rng = np.random.default_rng(seed)
    base_mae = mean_absolute_error(y_true, model.predict(X_df))
    cols_to_test = CORE_NUM_FEATURES + ["LocationID"]
    rows = []

    for col in cols_to_test:
        deltas = []
        for _ in range(n_repeats):
            X_perm = X_df.copy()
            X_perm[col] = rng.permutation(X_df[col].values)
            perm_mae = mean_absolute_error(y_true, model.predict(X_perm))
            deltas.append(perm_mae - base_mae)
        rows.append({
            "feature": "LocationID (220 zone OHE)" if col == "LocationID" else col,
            "raw_col": col,
            "mae_increase_mean": float(np.mean(deltas)),
            "mae_increase_std": float(np.std(deltas)),
        })
    return pd.DataFrame(rows).sort_values("mae_increase_mean", ascending=False).reset_index(drop=True)


def run_global_interpretability(rf_model, hgb_model, ridge_model, test_df: pd.DataFrame):
    X_test = test_df[CORE_NUM_FEATURES + ["LocationID"]].copy()
    y_test = test_df["net_flow"].values

    # 1. Grouped permutation importance (RF & HistGB)
    rf_grp = _grouped_permutation_importance(rf_model, X_test, y_test, FEATURE_GROUPS, n_repeats=8, seed=config.RANDOM_SEED)
    rf_grp = rf_grp.rename(columns={"mae_increase_mean": "rf_mae_increase", "mae_increase_std": "rf_mae_std"})

    hgb_grp = _grouped_permutation_importance(hgb_model, X_test, y_test, FEATURE_GROUPS, n_repeats=8, seed=config.RANDOM_SEED)
    hgb_grp = hgb_grp.rename(columns={"mae_increase_mean": "hgb_mae_increase", "mae_increase_std": "hgb_mae_std"})

    grp_df = rf_grp.merge(hgb_grp[["feature_group", "hgb_mae_increase", "hgb_mae_std"]], on="feature_group", how="left")
    grp_df.to_csv(PHASE4_REPORTS_DIR / "global_permutation_importance_groups.csv", index=False)

    # 2. Individual permutation importance (RF) + Ridge standardized coefficients
    feat_df = _individual_permutation_importance(rf_model, X_test, y_test, n_repeats=5, seed=config.RANDOM_SEED)
    raw_ridge = getattr(ridge_model, "raw_model", ridge_model)
    ridge_coefs = raw_ridge.named_steps["model"].coef_[: len(CORE_NUM_FEATURES)]
    ridge_map = dict(zip(CORE_NUM_FEATURES, ridge_coefs))
    feat_df["ridge_std_coef"] = feat_df["raw_col"].map(ridge_map)
    feat_df["ridge_abs_coef"] = feat_df["ridge_std_coef"].abs()
    feat_df.to_csv(PHASE4_REPORTS_DIR / "global_permutation_importance_features.csv", index=False)


    # 4. Figure 1: Grouped (RF vs HistGB) + Top-15 Individual Features (RF)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))

    g_plot = grp_df.sort_values("rf_mae_increase", ascending=True)
    y_pos = np.arange(len(g_plot))
    bar_h = 0.36
    axes[0].barh(y_pos + bar_h / 2, g_plot["rf_mae_increase"], xerr=g_plot["rf_mae_std"], height=bar_h, color="#1b9e77", label="Random Forest")
    axes[0].barh(y_pos - bar_h / 2, g_plot["hgb_mae_increase"], xerr=g_plot["hgb_mae_std"], height=bar_h, color="#d95f02", label="HistGradientBoosting")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(g_plot["feature_group"], fontsize=9)
    axes[0].set_xlabel("Test MAE Increase When Feature Group Permuted (taxis/hr)")
    axes[0].set_title("Grouped Permutation Importance (Handles Correlated Lags)")
    axes[0].legend(loc="lower right", fontsize=9)
    axes[0].grid(axis="x", alpha=0.3)

    top15 = feat_df.head(15).iloc[::-1]
    axes[1].barh(top15["feature"], top15["mae_increase_mean"], xerr=top15["mae_increase_std"], color="#2b8cbe", alpha=0.9)
    axes[1].set_xlabel("Test MAE Increase When Feature Permuted (taxis/hr)")
    axes[1].set_title("Top 15 Individual Features (Random Forest Permutation)")
    axes[1].tick_params(axis="y", labelsize=8.5)
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PHASE4_FIGURES_DIR / "fig1_global_importance.png", dpi=300, bbox_inches="tight")
    plt.close()

    return grp_df, feat_df


def run_case_level_explanations(rf_model, trainval_df: pd.DataFrame, test_df: pd.DataFrame, rf_test_pred: np.ndarray):
    """
    Selects 6 concrete Test cases (2 accurate peaks, 2 severe errors, 2 borderline sign-flip cases)
    and computes local feature-group contributions by replacing each group with its neutral Train+Val reference.
    """
    df = test_df.copy()
    df["rf_pred"] = rf_test_pred
    df["signed_error"] = df["rf_pred"] - df["net_flow"]
    df["abs_error"] = df["signed_error"].abs()

    selected_indices = []
    case_labels = []

    def _add_case(mask, sort_col, ascending, label):
        sub = df[mask & (~df.index.isin(selected_indices))]
        if len(sub) > 0:
            idx = sub.sort_values(sort_col, ascending=ascending).index[0]
            selected_indices.append(idx)
            case_labels.append(label)

    # Case 1: Accurate High-Volume Peak Surplus
    _add_case((df["net_flow"] >= 100), "abs_error", True, "Accurate Peak Surplus")
    # Case 2: Accurate High-Volume Peak Shortage
    _add_case((df["net_flow"] <= -100), "abs_error", True, "Accurate Peak Shortage")
    # Case 3: Severe Error - MLK Holiday Echo (Jan 27 07:00 Midtown Center)
    m_mlk = (df["hour_ts"] == pd.Timestamp("2025-01-27 07:00:00")) & (df["Zone"] == "Midtown Center")
    if m_mlk.any():
        _add_case(m_mlk, "abs_error", False, "Severe Error: MLK Lag-168h Echo")
    else:
        _add_case(df["hour_ts"].dt.day == 27, "abs_error", False, "Severe Error: Jan 27 Echo")
    # Case 4: Severe Error - Local Evening Event (Jan 30 21:00 Lincoln Square East)
    m_linc = (df["hour_ts"] == pd.Timestamp("2025-01-30 21:00:00")) & (df["Zone"] == "Lincoln Square East")
    if m_linc.any():
        _add_case(m_linc, "abs_error", False, "Severe Error: Lincoln Sq 9PM Event")
    else:
        _add_case(df["hour_ts"] < pd.Timestamp("2025-01-31 23:00:00"), "abs_error", False, "Severe Error: Largest Non-Artifact")
    # Case 5: Borderline False Shortage Alarm (pred < 0, actual > 0, near boundary)
    _add_case((df["rf_pred"].between(-20, -3)) & (df["net_flow"] >= 10), "abs_error", False, "Borderline: False Shortage Alarm")
    # Case 6: Borderline Missed Shortage (pred > 0, actual < -10, near boundary)
    _add_case((df["rf_pred"].between(2, 20)) & (df["net_flow"] <= -15), "abs_error", False, "Borderline: Missed Shortage")

    # Neutral reference values from Train+Val (medians for numeric cols, most neutral zone for LocationID)
    ref_medians = trainval_df[CORE_NUM_FEATURES].median().to_dict()
    neutral_zone = int(
        trainval_df.groupby("LocationID")["net_flow"].mean().abs().idxmin()
    )

    records = []
    local_contribs_for_plot = []

    X_cols = CORE_NUM_FEATURES + ["LocationID"]
    for idx, label in zip(selected_indices, case_labels):
        row = df.loc[idx]
        x_case = df.loc[[idx], X_cols].copy()
        base_pred = float(rf_model.predict(x_case)[0])

        # Local leave-one-group-to-reference attribution: pred(x) - pred(x with group g neutralized)
        group_effects = {}
        for gname, gcols in FEATURE_GROUPS.items():
            x_mod = x_case.copy()
            for c in gcols:
                if c == "LocationID":
                    x_mod[c] = neutral_zone
                elif c in ref_medians:
                    x_mod[c] = ref_medians[c]
            mod_pred = float(rf_model.predict(x_mod)[0])
            group_effects[gname] = round(base_pred - mod_pred, 2)

        rec = {
            "case_type": label,
            "hour_ts": row["hour_ts"],
            "Zone": row["Zone"],
            "Borough": row["Borough"],
            "cluster_name": row["cluster_name"],
            "actual_net_flow": int(row["net_flow"]),
            "rf_pred": round(base_pred, 2),
            "signed_error": round(base_pred - row["net_flow"], 2),
            "lag_1h": float(row["net_flow_lag_1h"]),
            "lag_24h": float(row["net_flow_lag_24h"]),
            "lag_168h": float(row["net_flow_lag_168h"]),
            "lag_168h_was_holiday": int(row["lag_168h_was_holiday"]),
        }
        for gname, val in group_effects.items():
            rec[f"contrib_{gname}"] = val
        records.append(rec)
        local_contribs_for_plot.append((label, row, base_pred, group_effects))

    cases_df = pd.DataFrame(records)
    cases_df.to_csv(PHASE4_REPORTS_DIR / "case_studies_local_explanations.csv", index=False)

    # Figure 2: 2x2 grid of 4 key cases (1 Accurate, 2 Severe Errors, 1 Borderline)
    plot_subset = [local_contribs_for_plot[i] for i in [0, 2, 3, 5] if i < len(local_contribs_for_plot)]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 8.5))
    axes = axes.ravel()

    for ax, (label, row, pred, geff) in zip(axes, plot_subset):
        s = pd.Series(geff).sort_values()
        colors = ["#d95f02" if v < 0 else "#1b9e77" for v in s.values]
        ax.barh(s.index, s.values, color=colors, alpha=0.88)
        ax.axvline(0, color="black", linewidth=0.9)
        ts_str = row["hour_ts"].strftime("%b %d %H:00")
        ax.set_title(
            f"{label}\n{row['Zone']} ({ts_str}) | Actual={int(row['net_flow'])}, Pred={pred:.1f}",
            fontsize=9.5,
        )
        ax.set_xlabel("Local Group Contribution to RF Prediction (taxis/hr)", fontsize=8.5)
        ax.tick_params(axis="y", labelsize=8)
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PHASE4_FIGURES_DIR / "fig2_case_studies_local.png", dpi=300, bbox_inches="tight")
    plt.close()

    return cases_df
