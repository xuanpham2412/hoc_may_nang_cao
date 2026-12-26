"""ShoeGuard ML training pipeline with Optuna tuning, leakage prevention, and verification.

Run: .venv\\Scripts\\python.exe train_model.py
Generates synthetic datasets, trains and compares 6 candidate models using only
MODEL_FEATURES (strictly excluding METADATA_COLS and TARGET_COL), selects the
champion and F1-optimal threshold on Validation only, freezes artifacts, and
evaluates on the independent 1,000-row Final Holdout split.
"""

import hashlib
import json
import math
import platform
from pathlib import Path
from typing import Any

import catboost
import imblearn
import joblib
import lightgbm
import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
import optuna
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from core.constants import (
    METADATA_COLS,
    MODEL_CANDIDATE_ORDER,
    MODEL_FEATURES,
    NUM_COLS,
    TARGET_COL,
)
from core.data_generator import (
    DGP_SPEC,
    generate_sample_20_orders,
    generate_shoe_orders,
)
from core.models import (
    build_estimators,
    evaluate_predictions,
    make_preprocessor,
    select_val_threshold,
    tune_boosters_optuna,
)

ROOT = Path(__file__).resolve().parent


def _json_safe(obj: Any) -> Any:
    """Convert numpy/NaN/non-standard objects into strict JSON-safe primitives."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, np.ndarray):
        return [_json_safe(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    return str(obj)


def _save_sample_excel(df_sample: pd.DataFrame, xlsx_path: Path) -> None:
    """Save sample_20_orders DataFrame to a cleanly formatted Excel workbook."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sample_20_Orders"

    headers = list(df_sample.columns)
    ws.append(headers)

    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    header_font = Font(bold=True, color="FFFFFF", size=10)
    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for row in df_sample.itertuples(index=False):
        ws.append(list(row))

    price_col = headers.index("order_price") + 1
    rate_col = headers.index("customer_return_rate") + 1
    rating_col = headers.index("product_rating") + 1
    for r_idx in range(2, len(df_sample) + 2):
        ws.cell(row=r_idx, column=price_col).number_format = "#,##0"
        ws.cell(row=r_idx, column=rate_col).number_format = "0.00"
        ws.cell(row=r_idx, column=rating_col).number_format = "0.0"

    for col_idx, col_name in enumerate(headers, start=1):
        max_len = max(
            len(str(col_name)),
            *(len(str(v)) for v in df_sample[col_name].tolist()),
        )
        col_letter = openpyxl.utils.get_column_letter(col_idx)
        ws.column_dimensions[col_letter].width = min(max_len + 4, 24)

    ws.freeze_panes = "A2"
    wb.save(xlsx_path)


def verify_deterministic_retraining(
    tuned_params_map: dict[str, dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    final_X: pd.DataFrame,
    final_y: pd.Series,
    thresholds: dict[str, float],
    results: dict[str, dict[str, Any]],
    test_probs: dict[str, np.ndarray],
) -> bool:
    """Retrain all 6 candidate pipelines independently and verify predictions match within 1e-12."""
    for name, estimator in build_estimators(tuned_params=tuned_params_map, seed=42).items():
        retrain_pipe = Pipeline([("prep", make_preprocessor()), ("model", estimator)])
        retrain_pipe.fit(X_train, y_train)
        retrain_p = retrain_pipe.predict_proba(final_X)[:, 1]
        if not np.allclose(retrain_p, test_probs[name], rtol=0.0, atol=1e-12):
            return False
        retrain_eval = evaluate_predictions(final_y, retrain_p, thresholds[name])
        ref_eval = results[name]["test"]
        for key, ref_val in ref_eval.items():
            if key == "confusion_matrix":
                if retrain_eval[key] != ref_val:
                    return False
            elif not np.isclose(retrain_eval[key], ref_val, rtol=0.0, atol=1e-12):
                return False
    return True


def main() -> None:
    data_dir = ROOT / "data"
    model_dir = ROOT / "models"
    (data_dir / "raw").mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(exist_ok=True)

    # 1. Generate 3,000 primary orders and split stratified 60 / 20 / 20
    df = generate_shoe_orders(n_samples=3000, seed=42, id_prefix="DH")
    df.to_csv(data_dir / "raw" / "shoe_orders.csv", index=False)

    X = df[MODEL_FEATURES].copy()
    y = df[TARGET_COL].astype(int)
    assert list(X.columns) == MODEL_FEATURES
    assert set(METADATA_COLS).isdisjoint(X.columns)

    train_idx, hold_idx = train_test_split(
        np.arange(len(df)), test_size=0.4, random_state=42, stratify=y
    )
    val_idx, test_idx = train_test_split(
        hold_idx, test_size=0.5, random_state=42, stratify=y.iloc[hold_idx]
    )
    splits = {"train": train_idx, "validation": val_idx, "test": test_idx}
    for name, idx in splits.items():
        out_name = "exploratory_test" if name == "test" else name
        df.iloc[idx].to_csv(data_dir / f"{out_name}.csv", index=False)

    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_val, y_val = X.iloc[val_idx], y.iloc[val_idx]
    X_expl, y_expl = X.iloc[test_idx], y.iloc[test_idx]

    # 2. Tune XGBoost, LightGBM, CatBoost strictly on Train -> Validation ROC-AUC
    prep_tune = make_preprocessor()
    X_train_p = prep_tune.fit_transform(X_train)
    X_val_p = prep_tune.transform(X_val)
    optuna_tuning = tune_boosters_optuna(
        X_train_p, y_train.to_numpy(), X_val_p, y_val.to_numpy(), n_trials=15, seed=42
    )
    tuned_params_map = {
        name: info["best_params"] for name, info in optuna_tuning.items()
    }

    # 3. Fit all 6 candidate Pipelines on Train and tune threshold on Validation only
    estimators = build_estimators(tuned_params=tuned_params_map, seed=42)
    fitted: dict[str, Pipeline] = {}
    results: dict[str, dict[str, Any]] = {}
    thresholds: dict[str, float] = {}

    for name in MODEL_CANDIDATE_ORDER:
        estimator = estimators[name]
        pipe = Pipeline([("prep", make_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        val_p = pipe.predict_proba(X_val)[:, 1]
        fitted[name] = pipe
        thresholds[name] = select_val_threshold(y_val.to_numpy(), val_p)
        results[name] = {
            "threshold": thresholds[name],
            "validation": evaluate_predictions(
                y_val.to_numpy(), val_p, thresholds[name]
            ),
        }

    # 4. Select best model strictly on Validation ROC-AUC and freeze before Final Holdout
    selected_name = max(
        MODEL_CANDIDATE_ORDER,
        key=lambda name: results[name]["validation"]["roc_auc"],
    )
    selected = fitted[selected_name]

    # 5. Generate 1,000-row independent Final Holdout & 20-order sample files
    final_df = generate_shoe_orders(n_samples=1000, seed=20261210, id_prefix="FH")
    final_df.to_csv(data_dir / "test.csv", index=False)
    final_X = final_df[MODEL_FEATURES].copy()
    final_y = final_df[TARGET_COL].astype(int)

    sample_20_df = generate_sample_20_orders(seed=777)
    sample_20_df.to_csv(data_dir / "sample_20_orders.csv", index=False)
    _save_sample_excel(sample_20_df, data_dir / "sample_20_orders.xlsx")

    test_probs: dict[str, np.ndarray] = {}
    for name in MODEL_CANDIDATE_ORDER:
        pipe = fitted[name]
        expl_p = pipe.predict_proba(X_expl)[:, 1]
        results[name]["exploratory_test"] = evaluate_predictions(
            y_expl.to_numpy(), expl_p, thresholds[name]
        )
        test_probs[name] = pipe.predict_proba(final_X)[:, 1]
        results[name]["test"] = evaluate_predictions(
            final_y.to_numpy(), test_probs[name], thresholds[name]
        )

    always_negative = np.zeros(len(final_y))
    benchmark = evaluate_predictions(final_y.to_numpy(), always_negative, threshold=0.5)

    # 6. Persist models & comprehensive metrics JSON
    joblib.dump(selected, model_dir / "best_return_risk_model.joblib")
    joblib.dump(fitted, model_dir / "candidate_models.joblib")

    metrics = {
        "model": selected_name,
        **results[selected_name]["test"],
        "train_rows": int(len(train_idx)),
        "validation_rows": int(len(val_idx)),
        "test_rows": int(len(final_y)),
        "classification_threshold": thresholds[selected_name],
        "selection_criterion": (
            "Maximum Validation ROC-AUC across 6 candidates "
            "(XGBoost, LightGBM, CatBoost tuned via Optuna TPE on Train->Val; "
            "Random Forest, MLP, Logistic Regression)."
        ),
        "threshold_rule": (
            "Per-model Validation F1 maximum on 0.05..0.95 step 0.01 grid; "
            "highest threshold wins ties. Frozen before Final Holdout evaluation."
        ),
        "optuna_tuning": optuna_tuning,
        "models": results,
        "always_negative_test": benchmark,
        "dgp_spec": DGP_SPEC,
        "provenance": {
            "kind": "synthetic",
            "generator": "core.data_generator.generate_shoe_orders(n_samples=3000, seed=42)",
            "description": (
                "Synthetic Vietnamese footwear e-commerce orders generated with "
                "non-linear size mismatch, product rating hinge, repeat-model protection, "
                "and COD x return-history / Boots x discount interactions. "
                "Customer return rate is rounded to 3 decimals before computing log-odds."
            ),
            "raw_rows": int(len(df)),
            "duplicates": int(df.duplicated().sum()),
            "positive_rows": int(y.sum()),
            "positive_rate": float(y.mean()),
            "split_seed": 42,
            "split_ratio": [0.6, 0.2, 0.2],
            "split_counts": {
                ("exploratory_test" if name == "test" else name): {
                    "rows": int(len(idx)),
                    "positives": int(y.iloc[idx].sum()),
                }
                for name, idx in splits.items()
            },
            "final_evaluation": {
                "seed": 20261210,
                "id_prefix": "FH",
                "rows": int(len(final_y)),
                "positives": int(final_y.sum()),
                "positive_rate": float(final_y.mean()),
                "csv_sha256": hashlib.sha256(
                    (data_dir / "test.csv").read_bytes()
                ).hexdigest(),
            },
            "csv_sha256": hashlib.sha256(
                (data_dir / "raw" / "shoe_orders.csv").read_bytes()
            ).hexdigest(),
            "feature_semantics": (
                "Only pre-order and customer-history attributes in MODEL_FEATURES (13 cols) "
                "are passed to models. Post-order/leakage metadata columns "
                "(order_id, order_month, return_reason) and target (returned) are strictly excluded."
            ),
            "caveats": [
                "Synthetic order simulation; probabilities reflect DGP assumptions rather than real shop telemetry.",
                "order_id, order_month, and return_reason are metadata columns excluded from model training.",
                "return_reason is generated conditionally after returned label realization and never enters features.",
                "is_new_customer=(customer_past_orders<=2) and size_diff=|ordered_size-usual_size| must stay synchronized in UI/CSV.",
            ],
        },
        "candidate_parameters": _json_safe(
            {name: est.get_params() for name, est in estimators.items()}
        ),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__,
            "catboost": catboost.__version__,
            "optuna": optuna.__version__,
            "shap": shap.__version__,
            "imbalanced_learn": imblearn.__version__,
        },
        "feature_columns": list(MODEL_FEATURES),
        "excluded_metadata_columns": list(METADATA_COLS),
    }

    (model_dir / "model_metrics.json").write_text(
        json.dumps(_json_safe(metrics), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )

    # 7. Strict leakage, serialization, determinism, and schema verification
    restored = joblib.load(model_dir / "best_return_risk_model.joblib")
    np.testing.assert_allclose(
        restored.predict_proba(final_X)[:, 1], test_probs[selected_name]
    )
    restored_candidates = joblib.load(model_dir / "candidate_models.joblib")
    metadata_excluded_ok = True
    for name in MODEL_CANDIDATE_ORDER:
        cand = restored_candidates[name]
        np.testing.assert_allclose(
            cand.predict_proba(final_X)[:, 1], test_probs[name]
        )
        feats_in = list(cand.feature_names_in_)
        if feats_in != MODEL_FEATURES or not set(METADATA_COLS).isdisjoint(feats_in):
            metadata_excluded_ok = False
    assert metadata_excluded_ok

    deterministic_ok = verify_deterministic_retraining(
        tuned_params_map,
        X_train,
        y_train,
        final_X,
        final_y,
        thresholds,
        results,
        test_probs,
    )
    assert deterministic_ok

    indices = [set(v.tolist()) for v in splits.values()]
    assert (
        not indices[0] & indices[1]
        and not indices[0] & indices[2]
        and not indices[1] & indices[2]
    )
    assert sum(len(v) for v in indices) == len(df)

    scaler = selected.named_steps["prep"].named_transformers_["num"]
    np.testing.assert_allclose(scaler.mean_, X_train[NUM_COLS].mean().to_numpy())
    assert set(map(tuple, final_X.to_numpy())).isdisjoint(set(map(tuple, X.to_numpy())))

    probe = final_X.iloc[:1].copy()
    probe.loc[:, "shoe_type"] = "Unknown"
    assert np.isfinite(restored.predict_proba(probe)).all()

    evidence = {
        "split_index_overlap": False,
        "all_rows_partitioned": True,
        "metadata_excluded_from_features": bool(metadata_excluded_ok),
        "train_only_scaler_verified": True,
        "serialization_predictions_equal": True,
        "unknown_category_prediction_finite": True,
        "independent_final_features_disjoint": True,
        "selected_model": selected_name,
        "test_metrics": _json_safe(results[selected_name]["test"]),
        "deterministic_retraining_metrics_equal_within_1e_minus12": bool(
            deterministic_ok
        ),
    }
    (model_dir / "verification.json").write_text(
        json.dumps(evidence, indent=2), encoding="utf-8"
    )

    # 8. Diagnostic plots
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import (
            ConfusionMatrixDisplay,
            PrecisionRecallDisplay,
            RocCurveDisplay,
        )

        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_predictions(
            final_y,
            test_probs[selected_name] >= thresholds[selected_name],
            ax=ax,
            colorbar=False,
        )
        ax.set_title(f"{selected_name} (Final Holdout, n={len(final_y)})")
        fig.tight_layout()
        fig.savefig(model_dir / "confusion_matrix.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for name in MODEL_CANDIDATE_ORDER:
            p = test_probs[name]
            RocCurveDisplay.from_predictions(final_y, p, name=name, ax=axes[0])
            PrecisionRecallDisplay.from_predictions(final_y, p, name=name, ax=axes[1])
        axes[0].set_title("ROC Curves (Final Holdout)")
        axes[1].set_title("Precision-Recall Curves (Final Holdout)")
        fig.tight_layout()
        fig.savefig(model_dir / "roc_pr.png", dpi=150)
        plt.close(fig)
    except ImportError:
        pass

    summary = {
        "selected_model": selected_name,
        "optuna_best_val_auc": {
            k: round(v["best_val_auc"], 4) for k, v in optuna_tuning.items()
        },
        "models_summary": {
            name: {
                "threshold": results[name]["threshold"],
                "val_roc_auc": round(results[name]["validation"]["roc_auc"], 4),
                "test_roc_auc": round(results[name]["test"]["roc_auc"], 4),
                "test_f1": round(results[name]["test"]["f1"], 4),
            }
            for name in MODEL_CANDIDATE_ORDER
        },
        "verification": evidence,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
