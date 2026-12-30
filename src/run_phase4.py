import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import pandas as pd

from phase4_common import (
        PHASE3_REPORTS_DIR,
        PHASE4_FIGURES_DIR,
        PHASE4_REPORTS_DIR,
        Phase3JoblibAdapter,
        compute_metrics,
        ensure_phase4_dirs,
        fit_predict_median_baseline,
        load_phase3_datasets,
        load_phase3_final_models,
        load_phase3_hyperparams,
        p3,
    )
from phase4_interpret import run_case_level_explanations, run_global_interpretability
from phase4_sensitivity import (
    run_decision_cost_analysis,
    run_feature_ablations_on_val,
    run_pipeline_and_holiday_sensitivity_test,
)
from src.phase4_path_a import (
    run_event_anomaly_and_causality_audit,
    run_subgroup_and_temporal_shift,
)
import numpy as np


def main():
    ensure_phase4_dirs()

    # Inside main():
    print("=== [1/6] Loading Phase 3 Artifacts & Saved .joblib Models ===")
    train_df, val_df, test_df = load_phase3_datasets()
    trainval_df = pd.concat([train_df, val_df], ignore_index=True).sort_values(["hour_ts", "LocationID"]).reset_index(
        drop=True)
    hparams = load_phase3_hyperparams()
    zone_categories = p3.get_zone_categories(train_df)

    # 1. Train-only Validation predictions (Phase 3 only saved Train+Val .joblib models,
    #    so Train-only models are needed for leak-free Val threshold tuning & shift checks)
    X_train = p3.build_feature_matrix(train_df, zone_categories)
    X_val = p3.build_feature_matrix(val_df, zone_categories)
    val_preds = {
        "Baseline_ZoneWeekendHourMedian": fit_predict_median_baseline(train_df, val_df)
    }
    for fam in ["Ridge", "RandomForest", "HistGradientBoosting"]:
        params = hparams["best_per_family"][fam]["parameters"]
        pipe = p3.make_model(fam, params, seed=hparams["random_seed"])
        pipe.fit(X_train, train_df["net_flow"].to_numpy(dtype=float))
        val_preds[fam] = pipe.predict(X_val)

    # 2. Load the EXACT frozen final models saved in Phase 3 (NO retraining on Train+Val!)
    final_models = load_phase3_final_models(zone_categories)
    test_preds = {
        "Baseline_ZoneWeekendHourMedian": fit_predict_median_baseline(trainval_df, test_df)
    }
    for fam, model in final_models.items():
        test_preds[fam] = model.predict(test_df)

    # 3. Sanity check: confirm exact match with reports/phase3/test_predictions.csv
    saved_p3_preds = pd.read_csv(PHASE3_REPORTS_DIR / "test_predictions.csv")
    assert np.allclose(test_preds["RandomForest"], saved_p3_preds["prediction"].values, atol=1e-6), \
        "Mismatch between loaded RandomForest.joblib and Phase 3 test_predictions.csv!"
    print("Verified: Loaded RandomForest.joblib matches Phase 3 test_predictions.csv exactly.")

    print("\n=== [2/6] Running Global & Case-Level Interpretability ===")
    grp_imp, feat_imp = run_global_interpretability(
        final_models["RandomForest"],
        final_models["HistGradientBoosting"],
        final_models["Ridge"],
        test_df,
    )
    print("\nGrouped Permutation Importance (Test):\n", grp_imp.to_string(index=False))
    print("\nTop 10 Individual Features (RF Permutation + Ridge Std Coef):\n", feat_imp.head(10).to_string(index=False))

    cases_df = run_case_level_explanations(
        final_models["RandomForest"], trainval_df, test_df, test_preds["RandomForest"]
    )
    print("\nCase-Level Explanations:\n", cases_df[["case_type", "hour_ts", "Zone", "actual_net_flow", "rf_pred", "signed_error", "lag_168h", "lag_168h_was_holiday"]].to_string(index=False))

    print("\n=== [3/6] Running Leak-Free Validation Ablations & Test Sensitivity Checks ===")
    abl_df = run_feature_ablations_on_val(train_df, val_df, hparams)
    print("\nValidation Ablation Study:\n", abl_df.to_string(index=False))

    sens_df = run_pipeline_and_holiday_sensitivity_test(trainval_df, test_df, hparams, test_preds)
    print("\nTest Pipeline & Holiday-Echo Sensitivity:\n", sens_df[["test_slice", "model", "n_rows", "MAE", "RMSE", "R2"]].to_string(index=False))

    print("\n=== [4/6] Running Subgroup, Temporal Shift & Spatiotemporal Analyses (Path A) ===")
    cluster_df, regime_df, shift_df, _ = run_subgroup_and_temporal_shift(
        val_df, test_df, val_preds, test_preds, abl_df
    )
    print("\nTemporal Shift (Val Weekday vs Val Weekend vs Test):\n", shift_df[["period", "model", "n_rows", "MAE", "RMSE", "R2"]].to_string(index=False))
    print("\nSubgroup Performance by Time Regime (RF vs Baseline):")
    print(regime_df[regime_df["model"].isin(["RandomForest", "Baseline_ZoneWeekendHourMedian"])][["subgroup_type", "subgroup", "model", "MAE", "RMSE", "Shortage_F1"]].to_string(index=False))

    print("\n=== [5/6] Running Event Analysis, Test Anomaly Audit & Causality Check (Path A) ===")
    event_df, anom_sum, top_anoms, corr_df = run_event_anomaly_and_causality_audit(
        train_df, val_df, test_df, test_preds
    )
    print("\nDescriptive Event Analysis:\n", event_df.to_string(index=False))
    print("\nTest Anomaly Separation (Data Artifact vs Real Event vs Normal):\n", anom_sum.to_string(index=False))
    print("\nTop 10 Test Anomaly Candidates:\n", top_anoms.head(10)[["hour_ts", "Zone", "net_flow", "ctx_median", "robust_z", "rf_pred", "anomaly_class"]].to_string(index=False))
    print("\nCorrelation vs. Causality Audit:\n", corr_df[["feature", "pearson_r_trainval", "spearman_rho_trainval"]].to_string(index=False))

    print("\n=== [6/6] Running Asymmetric-Cost Decision Analysis (Taxi Repositioning) ===")
    cost_df, rf_hours = run_decision_cost_analysis(val_df, test_df, val_preds, test_preds)
    print(f"Val-selected RF-preferred hours for Hybrid Policy: {rf_hours}")
    print("\nDecision Cost Analysis (Test):\n", cost_df[["C_FN_to_C_FP_ratio", "model", "val_tuned_tau", "test_avg_cost_per_zone_hr", "cost_reduction_vs_never_pct", "severe_shortage_precision", "severe_shortage_recall"]].to_string(index=False))

    print("\nALL PHASE 4 ARTIFACTS GENERATED SUCCESSFULLY!")
    print(f"Figures saved in: {PHASE4_FIGURES_DIR}")
    print(f"Tables saved in:  {PHASE4_REPORTS_DIR}")


if __name__ == "__main__":
    main()
