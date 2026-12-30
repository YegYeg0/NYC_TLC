import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr

from src import config
from src.phase4_common import (
    CLUSTER_NAMES,
    PHASE4_FIGURES_DIR,
    PHASE4_REPORTS_DIR,
    assign_time_regime,
    compute_metrics,
)


def run_subgroup_and_temporal_shift(val_df: pd.DataFrame, test_df: pd.DataFrame, val_preds: dict, test_preds: dict, abl_df: pd.DataFrame):
    models = ["RandomForest", "HistGradientBoosting", "Ridge", "Baseline_ZoneWeekendHourMedian"]

    # 1. Detailed Subgroup Breakdown by Phase 2 Zone Cluster (Test)
    cluster_rows = []
    for cid, cname in CLUSTER_NAMES.items():
        mask = (test_df["zone_cluster_id"] == cid).values
        for mname in models:
            m = compute_metrics(test_df.loc[mask, "net_flow"].values, test_preds[mname][mask])
            cluster_rows.append({"cluster_id": cid, "cluster_name": cname, "model": mname, **m})
    cluster_df = pd.DataFrame(cluster_rows)
    cluster_df.to_csv(PHASE4_REPORTS_DIR / "subgroup_cluster_metrics.csv", index=False)

    # 2. Subgroup Breakdown by Time-of-Day Regime & Activity Volume Tier (Test)
    test_reg = assign_time_regime(test_df["hour"])
    regime_rows = []
    for reg in sorted(test_reg.unique()):
        mask = (test_reg == reg).values
        for mname in models:
            m = compute_metrics(test_df.loc[mask, "net_flow"].values, test_preds[mname][mask])
            regime_rows.append({"subgroup_type": "Time_Regime", "subgroup": reg, "model": mname, **m})

    # Activity volume tiers defined strictly from Train+Val-free zone static activity (using lagged rolling activity or cluster size)
    # Using zone's median total_activity in val_df to avoid test-target sorting leakage
    zone_vol = val_df.groupby("LocationID")["total_activity"].mean()
    q33, q67 = zone_vol.quantile([0.33, 0.67])
    tier_map = zone_vol.apply(lambda v: "Low Activity" if v <= q33 else ("Medium Activity" if v <= q67 else "High Activity")).to_dict()
    test_tiers = test_df["LocationID"].map(tier_map).fillna("Medium Activity")
    for tier in ["Low Activity", "Medium Activity", "High Activity"]:
        mask = (test_tiers == tier).values
        for mname in models:
            m = compute_metrics(test_df.loc[mask, "net_flow"].values, test_preds[mname][mask])
            regime_rows.append({"subgroup_type": "Volume_Tier", "subgroup": tier, "model": mname, **m})

    regime_df = pd.DataFrame(regime_rows)
    regime_df.to_csv(PHASE4_REPORTS_DIR / "subgroup_time_regime_metrics.csv", index=False)

    # 3. Temporal Shift Analysis: Val Weekdays vs Val Weekend vs Test Jan 27 Echo vs Test Jan 28-31
    shift_slices = [
        ("Val Weekdays (Jan 22-24)", val_df, val_preds, (val_df["is_weekend"] == 0).values),
        ("Val Weekend (Jan 25-26)", val_df, val_preds, (val_df["is_weekend"] == 1).values),
        ("Test Mon MLK-Echo (Jan 27)", test_df, test_preds, (test_df["hour_ts"].dt.day == 27).values),
        ("Test Normal Wkdays (Jan 28-31)", test_df, test_preds, (test_df["hour_ts"].dt.day >= 28).values),
    ]
    shift_rows = []
    for sname, df_s, preds_s, mask in shift_slices:
        for mname in models:
            m = compute_metrics(df_s.loc[mask, "net_flow"].values, preds_s[mname][mask])
            shift_rows.append({"period": sname, "model": mname, **m})
    shift_df = pd.DataFrame(shift_rows)
    shift_df.to_csv(PHASE4_REPORTS_DIR / "temporal_shift_weekday_weekend.csv", index=False)

    # Figure 3: Left = Validation Feature Ablation Delta MAE | Right = Temporal Shift MAE (RF vs HistGB vs Baseline)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.4))

    rf_abl = abl_df[(abl_df["model"] == "RandomForest") & (abl_df["ablation"] != "Full Model (254 cols)")].sort_values("delta_MAE_vs_full")
    colors_abl = ["#1b9e77" if v < 0 else "#d95f02" for v in rf_abl["delta_MAE_vs_full"]]
    axes[0].barh(rf_abl["ablation"], rf_abl["delta_MAE_vs_full"], color=colors_abl, alpha=0.9)
    axes[0].axvline(0, color="black", linewidth=0.9)
    axes[0].set_title("Validation Feature-Group Ablation (Random Forest)")
    axes[0].set_xlabel("Change in Validation MAE vs. Full Model (positive = worse)")
    axes[0].tick_params(axis="y", labelsize=8.5)
    axes[0].grid(axis="x", alpha=0.3)

    piv_shift = shift_df[shift_df["model"].isin(["RandomForest", "HistGradientBoosting", "Baseline_ZoneWeekendHourMedian"])].pivot(
        index="period", columns="model", values="MAE"
    ).loc[[s[0] for s in shift_slices]]
    piv_shift.plot(kind="bar", ax=axes[1], color=["#d95f02", "#2b8cbe", "#1b9e77"], width=0.72)
    axes[1].set_title("Temporal Shift: Validation (Wkday vs. Wkend) vs. Test Periods")
    axes[1].set_ylabel("MAE (taxis/hour)")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=18, labelsize=8.5)
    axes[1].legend(title="", fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PHASE4_FIGURES_DIR / "fig3_ablation_and_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close()

    # 4. 2D Spatiotemporal Error Matrix: Cluster x Hour (RF MAE minus Baseline MAE)
    st_df = test_df[["cluster_name", "hour", "net_flow"]].copy()
    st_df["ae_rf"] = np.abs(test_preds["RandomForest"] - st_df["net_flow"])
    st_df["ae_bl"] = np.abs(test_preds["Baseline_ZoneWeekendHourMedian"] - st_df["net_flow"])
    st_df["ae_diff_rf_minus_bl"] = st_df["ae_rf"] - st_df["ae_bl"]

    piv_diff = st_df.pivot_table(index="cluster_name", columns="hour", values="ae_diff_rf_minus_bl", aggfunc="mean")
    order = [CLUSTER_NAMES[i] for i in [5, 3, 4, 2, 0, 1] if CLUSTER_NAMES[i] in piv_diff.index]
    piv_diff = piv_diff.loc[order]
    piv_diff.to_csv(PHASE4_REPORTS_DIR / "spatiotemporal_cluster_hour_diff.csv")

    fig, ax = plt.subplots(figsize=(14.5, 4.8))
    vmax = max(abs(piv_diff.values.min()), abs(piv_diff.values.max()))
    sns.heatmap(
        piv_diff, cmap="RdBu_r", center=0.0, vmin=-min(vmax, 15.0), vmax=min(vmax, 15.0),
        linewidths=0.3, cbar_kws={"label": "RF MAE minus Median Baseline MAE (Blue = RF Better, Red = Baseline Better)"},
        ax=ax,
    )
    ax.set_title("Spatiotemporal Error Difference on Test: Random Forest vs. Seasonal Median Baseline (Cluster x Hour)")
    ax.set_xlabel("Hour of Day (0-23)")
    ax.set_ylabel("")
    plt.tight_layout()
    plt.savefig(PHASE4_FIGURES_DIR / "fig4_spatiotemporal_heatmap.png", dpi=300, bbox_inches="tight")
    plt.close()

    return cluster_df, regime_df, shift_df, piv_diff


def _load_full_month_panel_for_events(train_df, val_df, test_df):
    """Loads complete Jan 1-31 panel (including Jan 1-7) if raw trip parquet is present; else uses Jan 8-31."""
    if config.TRIP_FILE.exists() and config.ZONE_FILE.exists():
        from src.pipeline import build_hourly_net_flow_panel, load_and_clean_trips
        trips, zones, _ = load_and_clean_trips()
        panel, _ = build_hourly_net_flow_panel(trips, zones)
        panel["hour"] = panel["hour_ts"].dt.hour
        panel["dayofweek"] = panel["hour_ts"].dt.dayofweek
        panel["is_weekend"] = (panel["dayofweek"] >= 5).astype(int)
        return panel, True
    full = pd.concat([train_df, val_df, test_df], ignore_index=True)
    return full, False


def run_event_anomaly_and_causality_audit(train_df: pd.DataFrame, val_df: pd.DataFrame, test_df: pd.DataFrame, test_preds: dict):
    full_panel, has_jan1_7 = _load_full_month_panel_for_events(train_df, val_df, test_df)
    event_rows = []

    # --- Event 1: MLK Jr. Day (Jan 20) & Its 168h Lag Echo on Monday Jan 27 (Midtown Center) ---
    mid = full_panel[full_panel["Zone"] == "Midtown Center"].copy()
    for d_str, label in [("2025-01-13", "Normal Mon (Jan 13)"), ("2025-01-20", "MLK Holiday Mon (Jan 20)"), ("2025-01-27", "Post-MLK Mon Echo (Jan 27)")]:
        sub = mid[mid["hour_ts"].dt.strftime("%Y-%m-%d") == d_str]
        if len(sub) > 0:
            am = sub[sub["hour"].between(7, 9)]["net_flow"].mean()
            pm = sub[sub["hour"].between(18, 20)]["net_flow"].mean()
            tot_pu = sub["pickups"].sum()
            event_rows.append({
                "event": "MLK Jr. Day & 168h Echo",
                "window": label,
                "zone_scope": "Midtown Center",
                "metric_1_name": "Mean AM Rush (7-9h) NetFlow",
                "metric_1_val": round(float(am), 2),
                "metric_2_name": "Mean PM Peak (18-20h) NetFlow",
                "metric_2_val": round(float(pm), 2),
                "metric_3_name": "Daily Pickups",
                "metric_3_val": float(tot_pu),
            })

    # --- Event 2: NRF 2025 Retail's Big Show at Javits Center (Jan 12-14, West Chelsea/Hudson Yards) ---
    hy = full_panel[(full_panel["Zone"] == "West Chelsea/Hudson Yards") & (full_panel["hour"].between(13, 16))].copy()
    for d_start, d_end, label in [
        ("2025-01-08", "2025-01-11", "Pre-Event (Jan 8-11)"),
        ("2025-01-12", "2025-01-14", "During NRF Show (Jan 12-14)"),
        ("2025-01-15", "2025-01-17", "Post-Event (Jan 15-17)"),
    ]:
        sub = hy[hy["hour_ts"].dt.strftime("%Y-%m-%d").between(d_start, d_end)]
        if len(sub) > 0:
            event_rows.append({
                "event": "NRF Javits Convention",
                "window": label,
                "zone_scope": "West Chelsea/Hudson Yards (13-16h)",
                "metric_1_name": "Mean Afternoon NetFlow",
                "metric_1_val": round(float(sub["net_flow"].mean()), 2),
                "metric_2_name": "Min Hourly NetFlow",
                "metric_2_val": float(sub["net_flow"].min()),
                "metric_3_name": "Mean Afternoon Pickups/hr",
                "metric_3_val": round(float(sub["pickups"].mean()), 2),
            })

    # --- Event 3: NYC CBD Congestion Pricing Launch (Jan 5) - Strictly Descriptive! ---
    if has_jan1_7:
        manh = full_panel[full_panel["Borough"] == "Manhattan"].copy()
        for d_start, d_end, label in [
            ("2025-01-01", "2025-01-04", "Pre-Jan 5 (Jan 1-4, Holiday Confounded)"),
            ("2025-01-05", "2025-01-11", "Week 1 Post-Launch (Jan 5-11)"),
            ("2025-01-12", "2025-01-21", "Weeks 2-3 Post-Launch (Jan 12-21)"),
        ]:
            sub = manh[manh["hour_ts"].dt.strftime("%Y-%m-%d").between(d_start, d_end)]
            event_rows.append({
                "event": "CBD Congestion Pricing (Descriptive Only)",
                "window": label,
                "zone_scope": "All Active Manhattan Zones",
                "metric_1_name": "Mean Hourly Pickups/Zone",
                "metric_1_val": round(float(sub["pickups"].mean()), 2),
                "metric_2_name": "Mean Pickup Speed (mph)",
                "metric_2_val": round(float(sub["pu_avg_speed"].mean()), 2),
                "metric_3_name": "Mean |NetFlow| per Zone-Hr",
                "metric_3_val": round(float(sub["net_flow"].abs().mean()), 2),
            })

    event_df = pd.DataFrame(event_rows)
    event_df.to_csv(PHASE4_REPORTS_DIR / "event_analysis_summary.csv", index=False)

    # --- Test-Period Anomaly Audit: Separate Data Artifact vs. Real Local Events ---
    trainval_df = pd.concat([train_df, val_df], ignore_index=True)
    grp_cols = ["LocationID", "is_weekend", "hour"]
    ctx = trainval_df.groupby(grp_cols)["net_flow"].agg(
        ctx_median="median",
        ctx_mad=lambda s: np.median(np.abs(s - np.median(s))),
    ).reset_index()

    td = test_df.copy()
    td["rf_pred"] = test_preds["RandomForest"]
    td["bl_pred"] = test_preds["Baseline_ZoneWeekendHourMedian"]
    td["rf_abs_err"] = np.abs(td["rf_pred"] - td["net_flow"])
    td["bl_abs_err"] = np.abs(td["bl_pred"] - td["net_flow"])
    td = td.merge(ctx, on=grp_cols, how="left")
    td["robust_z"] = (td["net_flow"] - td["ctx_median"]) / (1.4826 * td["ctx_mad"] + 1.0)
    td["is_final_hour_artifact"] = td["hour_ts"] == pd.Timestamp("2025-01-31 23:00:00")
    td["is_real_event_anomaly"] = (~td["is_final_hour_artifact"]) & (td["robust_z"].abs() >= 5.0) & (td["net_flow"].abs() >= 30)

    def _cat(r):
        if r["is_final_hour_artifact"]:
            return "Data Artifact (Jan 31 23:00 Month-End Truncation)"
        if r["is_real_event_anomaly"]:
            return "Real Event / Demand Shock Candidate"
        return "Normal Zone-Hour"

    td["anomaly_class"] = td.apply(_cat, axis=1)

    anom_summary = td.groupby("anomaly_class", as_index=False).agg(
        n_rows=("net_flow", "size"),
        mean_abs_netflow=("net_flow", lambda s: round(float(s.abs().mean()), 2)),
        rf_MAE=("rf_abs_err", lambda s: round(float(s.mean()), 4)),
        baseline_MAE=("bl_abs_err", lambda s: round(float(s.mean()), 4)),
    )
    anom_summary.to_csv(PHASE4_REPORTS_DIR / "test_anomaly_summary.csv", index=False)

    top_test_anoms = td[td["anomaly_class"] != "Normal Zone-Hour"].sort_values(
        "robust_z", key=lambda s: s.abs(), ascending=False
    )[["hour_ts", "Zone", "Borough", "pickups", "dropoffs", "net_flow", "ctx_median", "robust_z", "rf_pred", "rf_abs_err", "anomaly_class"]].head(30)
    top_test_anoms.to_csv(PHASE4_REPORTS_DIR / "test_anomaly_audit.csv", index=False)

    # --- Figure 5: Event & Anomaly Diagnostics ---
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 7.6))

    # Top panel: Midtown Center 24h wave on Jan 13 (Normal Mon) vs Jan 20 (MLK) vs Jan 27 (Actual & RF Pred)
    for d_str, lbl, color, ls in [
        ("2025-01-13", "Mon Jan 13 (Normal)", "#7570b3", "--"),
        ("2025-01-20", "Mon Jan 20 (MLK Holiday = Lag 168h for Jan 27)", "#e7298a", ":"),
        ("2025-01-27", "Mon Jan 27 Actual", "#1b9e77", "-"),
    ]:
        sub = mid[mid["hour_ts"].dt.strftime("%Y-%m-%d") == d_str].sort_values("hour")
        if len(sub) > 0:
            axes[0].plot(sub["hour"], sub["net_flow"], label=lbl, color=color, linestyle=ls, linewidth=2.0, marker="o", markersize=3.5)

    mid_t27 = td[(td["Zone"] == "Midtown Center") & (td["hour_ts"].dt.day == 27)].sort_values("hour")
    axes[0].plot(mid_t27["hour"], mid_t27["rf_pred"], label="Mon Jan 27 RF Prediction (Pulled by MLK Lag)", color="#d95f02", linewidth=2.2, marker="s", markersize=4)
    axes[0].axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.5)
    axes[0].set_title("Event Analysis: How MLK Jr. Day (Jan 20) Echoes Through Lag-168h Into Jan 27 Midtown Center Forecasts")
    axes[0].set_xlabel("Hour of Day (0-23)")
    axes[0].set_ylabel("Hourly Net Flow (Dropoffs - Pickups)")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend(fontsize=8.5, loc="lower left")
    axes[0].grid(alpha=0.3)

    # Bottom panel: West Chelsea/Hudson Yards Daily Mean Afternoon (13-16h) Net Flow across January (NRF Show Jan 12-14)
    hy_daily = hy.groupby(hy["hour_ts"].dt.date)["net_flow"].mean().reset_index()
    hy_daily.columns = ["date", "mean_pm_netflow"]
    bar_colors = ["#d95f02" if str(d) in {"2025-01-12", "2025-01-13", "2025-01-14"} else "#2b8cbe" for d in hy_daily["date"]]
    axes[1].bar(hy_daily["date"].astype(str), hy_daily["mean_pm_netflow"], color=bar_colors, alpha=0.88)
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set_title("Event Analysis: West Chelsea / Hudson Yards Afternoon (13:00-16:00) Net Flow (Orange = NRF Show Jan 12-14)")
    axes[1].set_ylabel("Mean Net Flow (taxis/hr)")
    axes[1].tick_params(axis="x", rotation=45, labelsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(PHASE4_FIGURES_DIR / "fig5_event_and_test_anomalies.png", dpi=300, bbox_inches="tight")
    plt.close()

    # --- Correlation vs. Causality Quantitative Check ---
    corr_checks = [
        (
            "net_flow_lag_168h",
            "Strong predictive association driven by recurring weekly commuter schedules; NOT causal (last week's trips do not physically force this week's trips, as proven when Jan 20 MLK holiday breaks Jan 27).",
        ),
        (
            "other_boro_net_flow_lag_1h",
            "Predictive spatial spillover signal; confounded by shared borough-wide commuter waves, weather, and transit disruptions rather than pure empty-taxi diffusion.",
        ),
        (
            "do_avg_speed_lag_1h",
            "Weak-to-moderate predictive association with congestion; confounded by time-of-day traffic cycles (speeds drop midday/evening when office outflows peak).",
        ),
        (
            "is_rush_hour",
            "Calendar proxy for synchronized work schedules; association reverses sign between Office clusters (+AM/-PM) and Residential clusters (-AM/+PM).",
        ),
    ]
    corr_rows = []
    for col, note in corr_checks:
        valid = trainval_df[[col, "net_flow"]].dropna()
        pear = float(valid[col].corr(valid["net_flow"]))
        spear = float(spearmanr(valid[col], valid["net_flow"]).statistic)
        corr_rows.append({
            "feature": col,
            "pearson_r_trainval": round(pear, 4),
            "spearman_rho_trainval": round(spear, 4),
            "why_association_not_causality": note,
        })
    corr_df = pd.DataFrame(corr_rows)
    corr_df.to_csv(PHASE4_REPORTS_DIR / "correlation_vs_causality_checks.csv", index=False)

    return event_df, anom_summary, top_test_anoms, corr_df
