"""Phase 3

    python run_phase3.py           # tuning and Validation report; Test is not read
    python run_phase3.py --final   # one evaluation on the locked Test set
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import config
from modeling import (
    DEFAULT_SEARCH_SPACE,
    add_completed_trip_lags,
    baseline_predictions,
    build_feature_matrix,
    evaluate_metrics,
    get_zone_categories,
    largest_error_cases,
    make_model,
    moving_block_bootstrap_mae,
    plot_test_results,
    subgroup_error_table,
    tune_models,
)


def _load_split(name: str) -> pd.DataFrame:
    path = config.PROCESSED_DATA_DIR / f"{name}_ml.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run the Phase 2 pipeline first (python run_phase2.py)."
        )
    frame = pd.read_parquet(path)
    frame["hour_ts"] = pd.to_datetime(frame["hour_ts"])
    return frame


def _save_metrics(rows: list[dict], path: Path) -> pd.DataFrame:
    table = pd.DataFrame(rows).sort_values("MAE", ascending=True)
    table.to_csv(path, index=False)
    return table


def _subgroups(df, predictions, families, reference) -> pd.DataFrame:
    """Subgroup errors for every fitted family (linear vs non-linear comparison)."""
    tables = []
    for family in families:
        table = subgroup_error_table(df, predictions[family], baseline_pred=predictions[reference])
        table.insert(0, "Model", family)
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--final", action="store_true", help="evaluate the locked Test set")
    args = parser.parse_args()
    seed = int(getattr(config, "RANDOM_SEED", 42))
    reports_dir = config.ROOT_DIR / "reports" / "phase3"
    figures_dir = config.ROOT_DIR / "figures" / "phase3"
    models_dir = config.ROOT_DIR / "models" / "phase3"
    for directory in (reports_dir, figures_dir, models_dir):
        directory.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading Train and Validation only")
    train_raw = _load_split("train")
    val_raw = _load_split("val")

    # The feature engineering step uses only completed trips from t-1.
    enriched = add_completed_trip_lags({"train": train_raw, "val": val_raw})
    train_df, val_df = enriched["train"], enriched["val"]
    zone_categories = get_zone_categories(train_df)
    X_train = build_feature_matrix(train_df, zone_categories)
    X_val = build_feature_matrix(val_df, zone_categories)
    y_train = train_df["net_flow"].to_numpy(dtype=float)
    y_val = val_df["net_flow"].to_numpy(dtype=float)

    if X_train.columns.tolist() != X_val.columns.tolist():
        raise RuntimeError("Train and Validation feature columns are not identical")
    print(f"Train: {X_train.shape}; Validation: {X_val.shape}; zones: {len(zone_categories)}")

    print("\n[2/5] Validation baselines and hyperparameter tuning")
    val_predictions = baseline_predictions(train_df, val_df)
    best_by_family, tuning_log = tune_models(
        DEFAULT_SEARCH_SPACE, X_train, y_train, X_val, y_val, seed
    )
    tuning_log.to_csv(reports_dir / "hyperparameter_search.csv", index=False)

    for family, info in best_by_family.items():
        val_predictions[family] = info["model"].predict(X_val)

    validation_rows = [
        evaluate_metrics(y_val, pred, label=name)
        for name, pred in val_predictions.items()
    ]
    validation_table = _save_metrics(
        validation_rows, reports_dir / "validation_benchmark.csv"
    )
    print("\nValidation benchmark (lower MAE/RMSE is better):")
    print(validation_table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Compare against the STRONGEST baseline, chosen on Validation.
    reference_name = validation_table.loc[
        validation_table["Model"].str.startswith("Baseline_"), "Model"
    ].iloc[0]
    _subgroups(val_df, val_predictions, best_by_family, reference_name).to_csv(
        reports_dir / "validation_subgroup_errors.csv", index=False
    )

    # Select by validation MAE only. This is the sole model-selection criterion.
    selected_name = validation_table.iloc[0]["Model"]
    selected_family = selected_name if selected_name in best_by_family else None
    selected_params = best_by_family[selected_family]["parameters"] if selected_family else None
    print(f"\nSelected using Validation MAE: {selected_name}")

    hyperparameters = {
        "random_seed": seed,
        "selection_metric": "Validation MAE",
        "selected_model": selected_name,
        "selected_parameters": selected_params,
        "search_space": DEFAULT_SEARCH_SPACE,
        "reference_baseline": reference_name,
        "best_per_family": {
            family: {"parameters": info["parameters"], "validation_MAE": info["validation_MAE"]}
            for family, info in best_by_family.items()
        },
        "feature_policy": (
            "Explicit calendar + causal lag features + static airport flag + train-zone one-hot. "
            "Train-period zone aggregates and Phase-2 cluster labels are excluded because they "
            "were computed using the complete Jan 1-21 Train window and would leak later Train hours "
            "into earlier training observations."
        ),
        "forecast_issue_time": "start of hour t",
        "target": "net_flow = dropoffs - pickups",
    }
    with (reports_dir / "hyperparameters.json").open("w", encoding="utf-8") as file:
        json.dump(hyperparameters, file, indent=2)

    if not args.final:
        print(f"Test not read. Reference baseline: {reference_name}. Use --final when done.")
        return

    print("\n[3/5] Refit the best model of each family on Train + Validation")
    dev_df = pd.concat([train_df, val_df], ignore_index=True)
    dev_df = dev_df.sort_values(["hour_ts", "LocationID"]).reset_index(drop=True)
    X_dev = build_feature_matrix(dev_df, zone_categories)
    y_dev = dev_df["net_flow"].to_numpy(dtype=float)

    final_models = {}
    for family, info in best_by_family.items():
        final_models[family] = make_model(family, info["parameters"], seed).fit(X_dev, y_dev)
        joblib.dump(final_models[family], models_dir / f"{family}.joblib", compress=3)

    print("\n[4/5] Loading the locked Test split for one final evaluation")
    test_raw = _load_split("test")
    # Recreate completed-trip lags across all chronological splits so the first
    # Test hour can use the immediately preceding Validation hour.
    all_enriched = add_completed_trip_lags({
        "train": train_raw, "val": val_raw, "test": test_raw
    })
    test_df = all_enriched["test"]
    X_test = build_feature_matrix(test_df, zone_categories)
    y_test = test_df["net_flow"].to_numpy(dtype=float)

    test_predictions = baseline_predictions(dev_df, test_df)
    for family, model in final_models.items():
        test_predictions[family] = model.predict(X_test)

    test_rows = [
        evaluate_metrics(y_test, pred, label=name)
        for name, pred in test_predictions.items()
    ]
    test_table = _save_metrics(test_rows, reports_dir / "test_benchmark.csv")
    print("\nFinal Test benchmark:")
    print(test_table.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # Bootstrap uncertainty is computed only after the final model is fixed.
    bootstrap_table = moving_block_bootstrap_mae(
        test_df,
        test_predictions,
        reference=reference_name,
        n_iterations=1000,
        block_hours=24,
        seed=seed,
    )
    bootstrap_table.to_csv(reports_dir / "test_bootstrap_uncertainty.csv", index=False)

    selected_test_pred = test_predictions[selected_name]
    baseline_for_comparison = test_predictions[reference_name]
    subgroup_table = _subgroups(test_df, test_predictions, final_models, reference_name)
    subgroup_table.to_csv(reports_dir / "test_subgroup_errors.csv", index=False)
    worst = largest_error_cases(test_df, selected_test_pred, n=100)
    worst.to_csv(reports_dir / "test_largest_error_cases.csv", index=False)

    prediction_output = test_df[[
        "hour_ts", "LocationID", "Zone", "Borough", "pickups", "dropoffs", "net_flow"
    ]].copy()
    prediction_output["prediction"] = selected_test_pred
    prediction_output["signed_error"] = selected_test_pred - y_test
    prediction_output.to_csv(reports_dir / "test_predictions.csv", index=False)

    plot_test_results(test_df, selected_test_pred, baseline_for_comparison, figures_dir, reference_name)

    print("\n[5/5] Phase 3 artifacts saved")
    print(f"Reports: {reports_dir}")
    print(f"Figures: {figures_dir}")
    print(f"Models:  {models_dir}")
    print("Completed without using Test for tuning or model selection.")


if __name__ == "__main__":
    main()
