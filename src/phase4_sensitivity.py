import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src import config
from src.phase4_common import (
    CORE_NUM_FEATURES,
    CYCLICAL_ONLY_FEATURES,
    DAILY_LAG_FEATURES,
    PHASE4_FIGURES_DIR,
    PHASE4_REPORTS_DIR,
    ROLLING_FEATURES,
    SHORT_LAG_MOMENTUM_FEATURES,
    SPATIAL_SPILLOVER_FEATURES,
    TRAFFIC_FEATURES,
    WEEKLY_LAG_FEATURES,
    build_model_pipeline,
    compute_metrics,
)


def run_feature_ablations_on_val(train_df: pd.DataFrame, val_df: pd.DataFrame, hparams: dict):
    """
    Runs 9 systematic feature-group ablations strictly on Train -> Validation (zero Test leakage).
    """
    ablation_specs = [
        ("Full Model (254 cols)", CORE_NUM_FEATURES, True),
        ("Drop Weekly Lag (168h)", [c for c in CORE_NUM_FEATURES if c not in WEEKLY_LAG_FEATURES], True),
        ("Drop Daily Lags (24h, 48h)", [c for c in CORE_NUM_FEATURES if c not in DAILY_LAG_FEATURES], True),
        ("Drop Short Lags & Momentum (1-3h)", [c for c in CORE_NUM_FEATURES if c not in SHORT_LAG_MOMENTUM_FEATURES], True),
        ("Drop Rolling Stats (3h, 24h)", [c for c in CORE_NUM_FEATURES if c not in ROLLING_FEATURES], True),
        ("Drop Spatial Spillover", [c for c in CORE_NUM_FEATURES if c not in SPATIAL_SPILLOVER_FEATURES], True),
        ("Drop Completed-Trip Traffic", [c for c in CORE_NUM_FEATURES if c not in TRAFFIC_FEATURES], True),
        ("Drop Cyclical Encodings (sin/cos)", [c for c in CORE_NUM_FEATURES if c not in CYCLICAL_ONLY_FEATURES], True),
        ("Drop Zone One-Hot (220 cols)", CORE_NUM_FEATURES, False),
    ]

    rf_params = hparams["best_per_family"]["RandomForest"]["parameters"]
    hgb_params = hparams["best_per_family"]["HistGradientBoosting"]["parameters"]
    y_train = train_df["net_flow"].values
    y_val = val_df["net_flow"].values

    rows = []
    for name, num_cols, use_ohe in ablation_specs:
        cols_in = num_cols + (["LocationID"] if use_ohe else [])
        for fam, params in [("RandomForest", rf_params), ("HistGradientBoosting", hgb_params)]:
            pipe = build_model_pipeline(fam, params, num_features=num_cols, include_zone_ohe=use_ohe)
            pipe.fit(train_df[cols_in], y_train)
            pred = pipe.predict(val_df[cols_in])
            m = compute_metrics(y_val, pred)
            rows.append({
                "ablation": name,
                "model": fam,
                "num_input_cols": len(num_cols) + (220 if use_ohe else 0),
                "val_MAE": m["MAE"],
                "val_RMSE": m["RMSE"],
                "val_R2": m["R2"],
            })

    abl_df = pd.DataFrame(rows)
    # Add delta MAE relative to each model's Full Model
    base_map = abl_df[abl_df["ablation"] == "Full Model (254 cols)"].set_index("model")["val_MAE"].to_dict()
    abl_df["delta_MAE_vs_full"] = (abl_df["val_MAE"] - abl_df["model"].map(base_map)).round(4)
    abl_df.to_csv(PHASE4_REPORTS_DIR / "ablation_sensitivity_val.csv", index=False)
    return abl_df


def run_pipeline_and_holiday_sensitivity_test(
    trainval_df: pd.DataFrame,
    test_df: pd.DataFrame,
    hparams: dict,
    test_preds: dict,
):
    """
    Phase 4 sensitivity diagnostics on Test:
      1. Official Full Test vs. Excluding biased final hour (Jan 31, 23:00 truncation artifact)
      2. MLK-Echo Monday (Jan 27) vs. Normal Weekdays (Jan 28-31)
      3. Diagnostic model adding calendar flag `lag_168h_was_holiday` (known in advance)
    """
    y_test = test_df["net_flow"].values
    no_last_hr = (test_df["hour_ts"] < pd.Timestamp("2025-01-31 23:00:00")).values
    is_jan27 = (test_df["hour_ts"].dt.date == pd.Timestamp("2025-01-27").date()).values
    is_jan28_31_clean = (~is_jan27) & no_last_hr

    # Fit diagnostic RF & HistGB with calendar flag `lag_168h_was_holiday`
    diag_cols = CORE_NUM_FEATURES + ["lag_168h_was_holiday"]
    rf_diag = build_model_pipeline(
        "RandomForest", hparams["best_per_family"]["RandomForest"]["parameters"], num_features=diag_cols
    )
    rf_diag.fit(trainval_df[diag_cols + ["LocationID"]], trainval_df["net_flow"].values)
    pred_rf_diag = rf_diag.predict(test_df[diag_cols + ["LocationID"]])

    hgb_diag = build_model_pipeline(
        "HistGradientBoosting", hparams["best_per_family"]["HistGradientBoosting"]["parameters"], num_features=diag_cols
    )
    hgb_diag.fit(trainval_df[diag_cols + ["LocationID"]], trainval_df["net_flow"].values)
    pred_hgb_diag = hgb_diag.predict(test_df[diag_cols + ["LocationID"]])

    all_models = {
        "RandomForest (Phase 3)": test_preds["RandomForest"],
        "HistGradientBoosting (Phase 3)": test_preds["HistGradientBoosting"],
        "Ridge (Phase 3)": test_preds["Ridge"],
        "Baseline_ZoneWeekendHourMedian": test_preds["Baseline_ZoneWeekendHourMedian"],
        "RF + lag_168h_was_holiday (Diag)": pred_rf_diag,
        "HistGB + lag_168h_was_holiday (Diag)": pred_hgb_diag,
    }

    slices = [
        ("Full Test (Jan 27-31, all 120h)", np.ones(len(test_df), dtype=bool)),
        ("Excl. Biased Final Hour (Jan 31 23:00)", no_last_hr),
        ("Jan 27 Only (MLK Jr. Day +7d Echo)", is_jan27),
        ("Jan 28-31 Clean (Non-Echo Weekdays)", is_jan28_31_clean),
    ]

    rows = []
    for slice_name, mask in slices:
        for mname, preds in all_models.items():
            m = compute_metrics(y_test[mask], preds[mask])
            rows.append({"test_slice": slice_name, "model": mname, **m})

    sens_df = pd.DataFrame(rows)
    sens_df.to_csv(PHASE4_REPORTS_DIR / "pipeline_sensitivity_test.csv", index=False)
    return sens_df


def run_decision_cost_analysis(val_df: pd.DataFrame, test_df: pd.DataFrame, val_preds: dict, test_preds: dict):
    """
    Translates net-flow predictions into an asymmetric-cost taxi repositioning policy:
      - Severe Shortage Event: actual net_flow <= -10 taxis/hour
      - Dispatch Rule: send empty cabs to zone z at hour t if predicted net_flow <= tau
      - False Positive Cost (C_FP = 1.0): wasted deadhead repositioning trip
      - False Negative Cost (C_FN in {1, 2, 3, 5}): passenger wait/churn during severe shortage
    Optimal threshold tau* and Hybrid hour-switching rule are selected STRICTLY on Validation,
    then evaluated out-of-sample on Test.
    """
    severe_cutoff = -10.0
    y_val_sev = (val_df["net_flow"].values <= severe_cutoff).astype(int)
    y_test_sev = (test_df["net_flow"].values <= severe_cutoff).astype(int)

    # Build a Val-selected Hybrid Regime Forecast: per hour-of-day, pick RF if RF Val MAE < Baseline Val MAE else Baseline
    val_hr_rf = pd.Series(np.abs(val_preds["RandomForest"] - val_df["net_flow"].values)).groupby(val_df["hour"]).mean()
    val_hr_bl = pd.Series(np.abs(val_preds["Baseline_ZoneWeekendHourMedian"] - val_df["net_flow"].values)).groupby(val_df["hour"]).mean()
    rf_preferred_hours = set(val_hr_rf[val_hr_rf < val_hr_bl].index.tolist())

    hybrid_val = np.where(
        val_df["hour"].isin(rf_preferred_hours),
        val_preds["RandomForest"],
        val_preds["Baseline_ZoneWeekendHourMedian"],
    )
    hybrid_test = np.where(
        test_df["hour"].isin(rf_preferred_hours),
        test_preds["RandomForest"],
        test_preds["Baseline_ZoneWeekendHourMedian"],
    )

    val_candidates = {
        "RandomForest": val_preds["RandomForest"],
        "HistGradientBoosting": val_preds["HistGradientBoosting"],
        "Ridge": val_preds["Ridge"],
        "MedianBaseline": val_preds["Baseline_ZoneWeekendHourMedian"],
        "Hybrid_ValSelectedHours": hybrid_val,
    }
    test_candidates = {
        "RandomForest": test_preds["RandomForest"],
        "HistGradientBoosting": test_preds["HistGradientBoosting"],
        "Ridge": test_preds["Ridge"],
        "MedianBaseline": test_preds["Baseline_ZoneWeekendHourMedian"],
        "Hybrid_ValSelectedHours": hybrid_test,
    }

    tau_grid = np.arange(-40.0, 5.5, 1.0)
    cost_ratios = [1.0, 2.0, 3.0, 5.0]  # C_FN / C_FP (with C_FP = 1.0)
    rows = []

    for c_fn in cost_ratios:
        c_fp = 1.0
        # Reference naive policies on Test
        never_cost = float((y_test_sev == 1).sum() * c_fn / len(y_test_sev))
        always_cost = float((y_test_sev == 0).sum() * c_fp / len(y_test_sev))

        for mname in val_candidates:
            v_pred = val_candidates[mname]
            t_pred = test_candidates[mname]

            # Tune tau strictly on Validation
            best_tau, best_val_cost = None, np.inf
            for tau in tau_grid:
                dispatch_v = (v_pred <= tau).astype(int)
                fp_v = np.sum((dispatch_v == 1) & (y_val_sev == 0))
                fn_v = np.sum((dispatch_v == 0) & (y_val_sev == 1))
                cost_v = (fp_v * c_fp + fn_v * c_fn) / len(y_val_sev)
                if cost_v < best_val_cost:
                    best_val_cost = cost_v
                    best_tau = float(tau)

            # Evaluate fixed tau* on Test
            dispatch_t = (t_pred <= best_tau).astype(int)
            tp = int(np.sum((dispatch_t == 1) & (y_test_sev == 1)))
            fp = int(np.sum((dispatch_t == 1) & (y_test_sev == 0)))
            fn = int(np.sum((dispatch_t == 0) & (y_test_sev == 1)))
            test_cost = float((fp * c_fp + fn * c_fn) / len(y_test_sev))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0

            rows.append({
                "C_FN_to_C_FP_ratio": c_fn,
                "model": mname,
                "val_tuned_tau": best_tau,
                "test_avg_cost_per_zone_hr": round(test_cost, 5),
                "test_total_cost": round(test_cost * len(y_test_sev), 1),
                "cost_reduction_vs_never_pct": round(100.0 * (never_cost - test_cost) / never_cost, 2),
                "dispatch_rate_pct": round(100.0 * dispatch_t.mean(), 2),
                "severe_shortage_precision": round(prec, 4),
                "severe_shortage_recall": round(rec, 4),
                "never_dispatch_avg_cost": round(never_cost, 5),
                "always_dispatch_avg_cost": round(always_cost, 5),
            })

    cost_df = pd.DataFrame(rows)
    cost_df.to_csv(PHASE4_REPORTS_DIR / "decision_cost_analysis.csv", index=False)

    # Figure 6: Threshold Precision-Recall Tradeoff (Left) & Cost Comparison Across Ratios (Right)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))

    # Left: Precision & Recall vs tau on Test for RandomForest & MedianBaseline
    for mname, color, ls in [("RandomForest", "#1b9e77", "-"), ("MedianBaseline", "#d95f02", "--")]:
        precs, recs = [], []
        t_pred = test_candidates[mname]
        for tau in tau_grid:
            d = (t_pred <= tau).astype(int)
            tp = np.sum((d == 1) & (y_test_sev == 1))
            fp = np.sum((d == 1) & (y_test_sev == 0))
            fn = np.sum((d == 0) & (y_test_sev == 1))
            precs.append(tp / (tp + fp) if (tp + fp) > 0 else np.nan)
            recs.append(tp / (tp + fn) if (tp + fn) > 0 else 0.0)
        axes[0].plot(recs, precs, color=color, linestyle=ls, linewidth=2.0, label=mname)

    axes[0].set_title(f"Severe Shortage Dispatch Trade-Off on Test (Actual net_flow <= {int(severe_cutoff)})")
    axes[0].set_xlabel("Recall (Share of Severe Shortages Caught)")
    axes[0].set_ylabel("Precision (Share of Dispatches Truly Needed)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # Right: Expected Test Cost across C_FN / C_FP ratios
    for mname, color, marker in [
        ("RandomForest", "#1b9e77", "o"),
        ("HistGradientBoosting", "#2b8cbe", "s"),
        ("MedianBaseline", "#d95f02", "^"),
        ("Hybrid_ValSelectedHours", "#7570b3", "D"),
    ]:
        sub = cost_df[cost_df["model"] == mname]
        axes[1].plot(sub["C_FN_to_C_FP_ratio"], sub["test_avg_cost_per_zone_hr"], marker=marker, linewidth=2.0, color=color, label=mname)

    never_sub = cost_df[cost_df["model"] == "RandomForest"]
    axes[1].plot(never_sub["C_FN_to_C_FP_ratio"], never_sub["never_dispatch_avg_cost"], linestyle=":", color="gray", linewidth=1.6, label="Never Dispatch")
    axes[1].set_title("Operational Test Cost Under Asymmetric Error Penalties (Val-Tuned Thresholds)")
    axes[1].set_xlabel("Missed-Shortage to Wasted-Trip Cost Ratio (C_FN / C_FP)")
    axes[1].set_ylabel("Average Cost per Zone-Hour")
    axes[1].set_xticks(cost_ratios)
    axes[1].legend(fontsize=8.5)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(PHASE4_FIGURES_DIR / "fig6_decision_cost_curves.png", dpi=300, bbox_inches="tight")
    plt.close()

    return cost_df, sorted(rf_preferred_hours)
