"""Run post-hoc revision experiments, EDA, imbalance ablation, SHAP, curves & stability.

Reads frozen CSV splits, `models/model_metrics.json`, and `models/candidate_models.joblib`
without modifying primary models or CSV datasets, and writes all experimental evidence to
`models/revision_results.json`.
"""

import copy
import json
import os
import platform
import time
import warnings
from pathlib import Path
from typing import Any

import catboost
import imblearn
import joblib
import lightgbm
import numpy as np
import optuna
import pandas as pd
import shap
import sklearn
import xgboost
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from core.constants import (
    MODEL_CANDIDATE_ORDER,
    MODEL_FEATURES,
    MONTH_LABELS,
    NUM_COLS,
    PAYMENT_OPTIONS,
    RETURN_REASONS,
    SHOE_OPTIONS,
    TARGET_COL,
)
from core.data_generator import compute_oracle_probs, generate_shoe_orders
from core.models import (
    build_estimators,
    evaluate_predictions,
    get_transformed_feature_names,
    make_preprocessor,
    run_imbalance_experiments,
    select_val_threshold,
    train_numpy_mlp_sandbox,
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_PATH = MODEL_DIR / "revision_results.json"


def eval_decision_model(
    y_true: np.ndarray, scores: np.ndarray, threshold: float
) -> dict[str, Any]:
    """Evaluate a non-probabilistic decision-function model (Perceptron)."""
    pred = scores >= threshold
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "brier_score": None,
        "log_loss": None,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }


def fast_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based ROC-AUC matching sklearn.metrics.roc_auc_score with tie handling."""
    y_arr = np.asarray(y_true, dtype=int)
    n_pos = int(np.sum(y_arr))
    n_neg = len(y_arr) - n_pos
    ranks = rankdata(scores)
    return float(
        (np.sum(ranks[y_arr == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    )


def fast_logloss(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Binary log-loss matching sklearn.metrics.log_loss for binary labels."""
    y_arr = np.asarray(y_true, dtype=float)
    p_clip = np.clip(probs, 1e-15, 1.0 - 1e-15)
    return float(
        -np.mean(y_arr * np.log(p_clip) + (1.0 - y_arr) * np.log(1.0 - p_clip))
    )


def downsample_curve(
    x_vals: np.ndarray, y_vals: np.ndarray, max_points: int = 250
) -> tuple[list[float], list[float]]:
    """Uniformly subsample curve coordinates while preserving exact endpoints."""
    x_arr = np.asarray(x_vals, dtype=float)
    y_arr = np.asarray(y_vals, dtype=float)
    if len(x_arr) <= max_points:
        return x_arr.tolist(), y_arr.tolist()
    idx = np.unique(np.round(np.linspace(0, len(x_arr) - 1, max_points)).astype(int))
    return x_arr[idx].tolist(), y_arr[idx].tolist()


def _group_rate_records(
    df: pd.DataFrame, col: str, order: list[Any] | None = None, sort_by_rate: bool = False
) -> list[dict[str, Any]]:
    grp = (
        df.groupby(col, sort=True, observed=False)[TARGET_COL]
        .agg(count="count", positives="sum", return_rate="mean")
        .reset_index()
    )
    records = []
    for _, row in grp.iterrows():
        raw_cat = row[col]
        cat_val = int(raw_cat) if isinstance(raw_cat, (int, np.integer)) else str(raw_cat)
        records.append(
            {
                "category": cat_val,
                "count": int(row["count"]),
                "positives": int(row["positives"]),
                "return_rate": float(row["return_rate"]),
            }
        )
    if order is not None:
        rank = {val: i for i, val in enumerate(order)}
        records.sort(key=lambda r: rank.get(r["category"], 999))
    elif sort_by_rate:
        records.sort(key=lambda r: r["return_rate"], reverse=True)
    return records


def run_eda(raw_df: pd.DataFrame, train_df: pd.DataFrame) -> dict[str, Any]:
    """Compute EDA statistics on raw_df (n=3000) and OOD bounds on train_df (n=1800)."""
    numeric_summary = []
    for col in NUM_COLS:
        s = raw_df[col].astype(float)
        numeric_summary.append(
            {
                "feature": col,
                "mean": float(s.mean()),
                "std": float(s.std(ddof=1)),
                "min": float(s.min()),
                "q25": float(s.quantile(0.25)),
                "median": float(s.median()),
                "q75": float(s.quantile(0.75)),
                "max": float(s.max()),
                "pearson_r_with_returned": float(s.corr(raw_df[TARGET_COL].astype(float))),
            }
        )

    corr_cols = NUM_COLS + [TARGET_COL]
    corr_df = raw_df[corr_cols].astype(float).corr()

    eda_df = raw_df.copy()
    eda_df["size_diff_bucket"] = np.where(
        eda_df["size_diff"] == 0,
        "0 (Đúng size)",
        np.where(eda_df["size_diff"] == 1, "1 (Lệch 1 size)", "2+ (Lệch ≥2 size)"),
    )
    eda_df["product_rating_bin"] = pd.cut(
        eda_df["product_rating"],
        bins=[0.0, 3.49, 3.99, 4.49, 5.1],
        labels=["< 3.5", "3.5–4.0", "4.0–4.5", "4.5–5.0"],
    ).astype(str)

    cat_rates = {
        "shoe_type": _group_rate_records(eda_df, "shoe_type", sort_by_rate=True),
        "payment_method": _group_rate_records(eda_df, "payment_method", sort_by_rate=True),
        "is_new_customer": _group_rate_records(eda_df, "is_new_customer", order=[0, 1]),
        "bought_same_model": _group_rate_records(eda_df, "bought_same_model", order=[0, 1]),
        "size_diff": _group_rate_records(
            eda_df,
            "size_diff_bucket",
            order=["0 (Đúng size)", "1 (Lệch 1 size)", "2+ (Lệch ≥2 size)"],
        ),
        "product_rating_bin": _group_rate_records(
            eda_df,
            "product_rating_bin",
            order=["< 3.5", "3.5–4.0", "4.0–4.5", "4.5–5.0"],
        ),
        "order_month": _group_rate_records(eda_df, "order_month", order=MONTH_LABELS),
    }

    # Monthly stats T1..T6
    total_orders = max(1, len(raw_df))
    monthly_stats = []
    for m in MONTH_LABELS:
        sub = raw_df[raw_df["order_month"] == m]
        pos = int(sub[TARGET_COL].sum())
        cnt = int(len(sub))
        monthly_stats.append(
            {
                "order_month": m,
                "count": cnt,
                "positives": pos,
                "return_rate": float(pos / max(1, cnt)),
                "pct_of_orders": float(cnt / total_orders),
            }
        )

    # Return reasons (among returned == 1)
    ret_df = raw_df[raw_df[TARGET_COL] == 1].copy()
    n_ret = max(1, len(ret_df))
    overall_reasons = []
    for reason in RETURN_REASONS:
        sub_r = ret_df[ret_df["return_reason"] == reason]
        cnt = int(len(sub_r))
        overall_reasons.append(
            {
                "reason": reason,
                "count": cnt,
                "pct_of_returns": float(cnt / n_ret),
                "avg_size_diff": float(sub_r["size_diff"].mean()) if cnt > 0 else 0.0,
                "pct_with_size_mismatch": (
                    float((sub_r["size_diff"] >= 1).mean()) if cnt > 0 else 0.0
                ),
            }
        )
    overall_reasons.sort(key=lambda r: r["count"], reverse=True)

    by_size_diff_reasons = {}
    for bucket_label, mask in [
        ("size_diff == 0", ret_df["size_diff"] == 0),
        ("size_diff == 1", ret_df["size_diff"] == 1),
        ("size_diff >= 2", ret_df["size_diff"] >= 2),
    ]:
        sub_b = ret_df[mask]
        b_cnt = max(1, len(sub_b))
        by_size_diff_reasons[bucket_label] = {
            "total": int(len(sub_b)),
            "breakdown": [
                {
                    "reason": r,
                    "count": int((sub_b["return_reason"] == r).sum()),
                    "pct": float((sub_b["return_reason"] == r).sum() / b_cnt),
                }
                for r in RETURN_REASONS
            ],
        }

    bin_edges = np.round(np.linspace(0.0, 1.0, 21), 4)
    c0, _ = np.histogram(
        raw_df.loc[raw_df[TARGET_COL] == 0, "customer_return_rate"], bins=bin_edges
    )
    c1, _ = np.histogram(
        raw_df.loc[raw_df[TARGET_COL] == 1, "customer_return_rate"], bins=bin_edges
    )

    def extract_bounds(df_sub: pd.DataFrame) -> dict[str, Any]:
        bounds: dict[str, Any] = {
            "categorical_values": {
                "shoe_type": sorted(df_sub["shoe_type"].unique().tolist()),
                "payment_method": sorted(df_sub["payment_method"].unique().tolist()),
                "discount_pct": sorted(
                    int(v) for v in df_sub["discount_pct"].unique().tolist()
                ),
                "ordered_size": sorted(
                    int(v) for v in df_sub["ordered_size"].unique().tolist()
                ),
                "usual_size": sorted(
                    int(v) for v in df_sub["usual_size"].unique().tolist()
                ),
            },
            "numeric": {},
        }
        for col in NUM_COLS:
            s = df_sub[col].astype(float)
            bounds["numeric"][col] = {
                "min": float(s.min()),
                "p01": float(s.quantile(0.01)),
                "p05": float(s.quantile(0.05)),
                "median": float(s.median()),
                "p95": float(s.quantile(0.95)),
                "p99": float(s.quantile(0.99)),
                "max": float(s.max()),
            }
        return bounds

    return {
        "source": "data/raw/shoe_orders.csv",
        "n_rows": int(len(raw_df)),
        "duplicates": int(raw_df.duplicated().sum()),
        "total_missing": int(raw_df.isna().sum().sum()),
        "missing_values": {col: int(raw_df[col].isna().sum()) for col in raw_df.columns},
        "positive_rows": int(raw_df[TARGET_COL].sum()),
        "negative_rows": int((1 - raw_df[TARGET_COL]).sum()),
        "positive_rate": float(raw_df[TARGET_COL].mean()),
        "monthly_stats": monthly_stats,
        "return_reasons": {
            "total_returned": int(len(ret_df)),
            "overall": overall_reasons,
            "by_size_diff": by_size_diff_reasons,
        },
        "numeric_summary": numeric_summary,
        "correlation_matrix": {
            "columns": corr_cols,
            "matrix": corr_df.to_numpy().tolist(),
        },
        "categorical_return_rates": cat_rates,
        "return_rate_histogram": {
            "bin_edges": bin_edges.tolist(),
            "bin_centers": np.round((bin_edges[:-1] + bin_edges[1:]) / 2, 4).tolist(),
            "returned_0_counts": c0.tolist(),
            "returned_1_counts": c1.tolist(),
        },
        "train_bounds": extract_bounds(train_df),
        "raw_bounds": extract_bounds(raw_df),
    }


def run_perceptron(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_expl: pd.DataFrame,
    y_expl: pd.Series,
    X_final: pd.DataFrame,
    y_final: pd.Series,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Train Perceptron and evaluate at both z >= 0 and validation-F1-tuned tau."""
    pipe = Pipeline(
        [
            ("prep", make_preprocessor()),
            ("model", Perceptron(max_iter=1000, tol=1e-3, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)
    z_val = pipe.decision_function(X_val)
    z_expl = pipe.decision_function(X_expl)
    z_final = pipe.decision_function(X_final)

    unique_z = np.unique(z_val)
    tau = float(
        max(
            unique_z,
            key=lambda t: (f1_score(y_val, z_val >= t, zero_division=0), float(t)),
        )
    )

    result = {
        "params": {"max_iter": 1000, "tol": 1e-3, "random_state": 42},
        "decision_function_validation_stats": {
            "min": float(z_val.min()),
            "median": float(np.median(z_val)),
            "max": float(z_val.max()),
            "mean": float(z_val.mean()),
        },
        "default_threshold": 0.0,
        "tuned_threshold": tau,
        "threshold_rule": (
            "Maximize F1 over unique validation decision_function values; "
            "ties pick highest tau."
        ),
        "z_ge_0": {
            "threshold": 0.0,
            "validation": eval_decision_model(y_val.to_numpy(), z_val, 0.0),
            "exploratory_test": eval_decision_model(y_expl.to_numpy(), z_expl, 0.0),
            "test": eval_decision_model(y_final.to_numpy(), z_final, 0.0),
        },
        "tuned_tau": {
            "threshold": tau,
            "validation": eval_decision_model(y_val.to_numpy(), z_val, tau),
            "exploratory_test": eval_decision_model(y_expl.to_numpy(), z_expl, tau),
            "test": eval_decision_model(y_final.to_numpy(), z_final, tau),
        },
    }
    return result, z_val, z_final


def run_baselines_and_oracle(
    train_df: pd.DataFrame, val_df: pd.DataFrame, final_df: pd.DataFrame
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Evaluate Always-Negative, Constant Train Base-Rate, and exact Oracle p_oracle."""
    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    y_val = val_df[TARGET_COL].to_numpy(dtype=int)
    y_final = final_df[TARGET_COL].to_numpy(dtype=int)

    p_oracle_val = compute_oracle_probs(val_df)
    p_oracle_final = compute_oracle_probs(final_df)

    def prob_only_metrics(y_true: np.ndarray, p: np.ndarray) -> dict[str, float]:
        return {
            "roc_auc": float(roc_auc_score(y_true, p)),
            "average_precision": float(average_precision_score(y_true, p)),
            "brier_score": float(brier_score_loss(y_true, p)),
            "log_loss": float(log_loss(y_true, p)),
        }

    base_rate = float(np.mean(y_train))
    p_const_val = np.full(len(y_val), base_rate)
    p_const_final = np.full(len(y_final), base_rate)

    result = {
        "always_negative": {
            "p": 0.0,
            "validation": evaluate_predictions(y_val, np.zeros(len(y_val)), threshold=0.5),
            "test": evaluate_predictions(y_final, np.zeros(len(y_final)), threshold=0.5),
        },
        "constant_base_rate": {
            "p": round(base_rate, 4),
            "validation": prob_only_metrics(y_val, p_const_val),
            "test": prob_only_metrics(y_final, p_const_final),
        },
        "uniform_random_0_5_logloss": float(np.log(2.0)),
        "oracle": {
            "description": (
                "Exact true DGP probability p_oracle clipped to [0.02, 0.94] "
                "evaluated directly from pre-order features and rounded return history."
            ),
            "validation": prob_only_metrics(y_val, p_oracle_val),
            "test": prob_only_metrics(y_final, p_oracle_final),
        },
    }
    return result, p_oracle_val, p_oracle_final


def fit_mlp_variant(
    X_tr_p: np.ndarray,
    y_train_arr: np.ndarray,
    X_va_p: np.ndarray,
    y_val_arr: np.ndarray,
    X_fi_p: np.ndarray,
    y_final_arr: np.ndarray,
    **overrides: Any,
) -> dict[str, Any]:
    """Fit an sklearn MLP variant on pre-transformed features and return curves & metrics."""
    params = dict(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=0.01,
        learning_rate_init=0.001,
        batch_size=64,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=42,
    )
    params.update(overrides)
    mlp = MLPClassifier(**params)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        mlp.fit(X_tr_p, y_train_arr)
    val_p = mlp.predict_proba(X_va_p)[:, 1]
    final_p = mlp.predict_proba(X_fi_p)[:, 1]
    val_t = select_val_threshold(y_val_arr, val_p)
    n_params = int(sum(w.size for w in mlp.coefs_) + sum(b.size for b in mlp.intercepts_))
    record: dict[str, Any] = {
        "params": {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in params.items()
        },
        "n_params": n_params,
        "n_iter_": int(mlp.n_iter_),
        "train_loss": float(mlp.loss_),
        "val_threshold": val_t,
        "validation": evaluate_predictions(y_val_arr, val_p, val_t),
        "final_test": evaluate_predictions(y_final_arr, final_p, val_t),
        "loss_curve": [float(v) for v in mlp.loss_curve_],
    }
    if params["early_stopping"] and hasattr(mlp, "validation_scores_"):
        record["validation_scores"] = [float(v) for v in mlp.validation_scores_]
        record["best_validation_score"] = float(mlp.best_validation_score_)
        record["best_validation_epoch"] = int(np.argmax(mlp.validation_scores_) + 1)
    return record


def _run_partial_fit_trajectory(
    X_tr_p: np.ndarray,
    y_tr_arr: np.ndarray,
    X_va_p: np.ndarray,
    y_va_arr: np.ndarray,
) -> tuple[list[int], list[float], list[float], list[float]]:
    """Run 500 incremental partial_fit epochs with persistent RandomState(42)."""
    pf_mlp = MLPClassifier(
        hidden_layer_sizes=(32, 16),
        activation="relu",
        solver="adam",
        alpha=0.01,
        learning_rate_init=0.001,
        batch_size=64,
        max_iter=1,
        random_state=np.random.RandomState(42),
    )
    classes = np.array([0, 1])
    pf_epochs = list(range(1, 501))
    pf_train_loss: list[float] = []
    pf_val_logloss: list[float] = []
    pf_val_auc: list[float] = []
    for _ in pf_epochs:
        pf_mlp.partial_fit(X_tr_p, y_tr_arr, classes=classes)
        pf_train_loss.append(float(pf_mlp.loss_))
        va_p = pf_mlp.predict_proba(X_va_p)[:, 1]
        pf_val_logloss.append(fast_logloss(y_va_arr, va_p))
        pf_val_auc.append(fast_auc(y_va_arr, va_p))
    return pf_epochs, pf_train_loss, pf_val_logloss, pf_val_auc


def run_mlp_ablations(
    X_tr_p: np.ndarray,
    y_tr_arr: np.ndarray,
    X_va_p: np.ndarray,
    y_va_arr: np.ndarray,
    X_fi_p: np.ndarray,
    y_fi_arr: np.ndarray,
    parallel: Parallel | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Run MLP activation, architecture, and early-stopping/partial_fit experiments."""
    variant_specs = [
        ("relu_es", {}),
        ("tanh_es", {"activation": "tanh"}),
        ("log_es", {"activation": "logistic"}),
        (
            "log_es_false_nic10",
            {"activation": "logistic", "early_stopping": False, "n_iter_no_change": 10},
        ),
        (
            "log_es_false_500",
            {"activation": "logistic", "early_stopping": False, "n_iter_no_change": 25},
        ),
        ("arch_16", {"hidden_layer_sizes": (16,)}),
        ("arch_64_32", {"hidden_layer_sizes": (64, 32)}),
        ("es_false_500", {"early_stopping": False, "n_iter_no_change": 25}),
    ]

    if parallel is not None:
        tasks = [
            delayed(fit_mlp_variant)(
                X_tr_p, y_tr_arr, X_va_p, y_va_arr, X_fi_p, y_fi_arr, **kw
            )
            for _, kw in variant_specs
        ]
        tasks.append(
            delayed(_run_partial_fit_trajectory)(X_tr_p, y_tr_arr, X_va_p, y_va_arr)
        )
        outputs = parallel(tasks)
        variant_results = {
            name: outputs[i] for i, (name, _) in enumerate(variant_specs)
        }
        pf_epochs, pf_train_loss, pf_val_logloss, pf_val_auc = outputs[-1]
    else:
        variant_results = {
            name: fit_mlp_variant(
                X_tr_p, y_tr_arr, X_va_p, y_va_arr, X_fi_p, y_fi_arr, **kw
            )
            for name, kw in variant_specs
        }
        pf_epochs, pf_train_loss, pf_val_logloss, pf_val_auc = _run_partial_fit_trajectory(
            X_tr_p, y_tr_arr, X_va_p, y_va_arr
        )

    relu_es = variant_results["relu_es"]
    mlp_activations = {
        "ReLU (ES=True)": relu_es,
        "Tanh (ES=True)": variant_results["tanh_es"],
        "Logistic (ES=True)": variant_results["log_es"],
        "Logistic (ES=False, nic=10)": variant_results["log_es_false_nic10"],
        "Logistic (ES=False, nic=25, 500 ep)": variant_results["log_es_false_500"],
    }
    mlp_architectures = {
        "(16,)": variant_results["arch_16"],
        "(32, 16)": relu_es,
        "(64, 32)": variant_results["arch_64_32"],
    }
    es_false_500 = variant_results["es_false_500"]

    best_ll_idx = int(np.argmin(pf_val_logloss))
    es_best_ep = relu_es["best_validation_epoch"]
    es_stop_ep = relu_es["n_iter_"]
    early_stopping_overfitting = {
        "fit_comparison": {
            "es_true": relu_es,
            "es_false_500": es_false_500,
        },
        "partial_fit_trajectory": {
            "config_note": (
                "500 incremental partial_fit epochs on 1,800-row transformed Train set "
                "using persistent np.random.RandomState(42), hidden_layer_sizes=(32, 16), "
                "activation='relu', alpha=0.01, batch_size=64."
            ),
            "epochs": pf_epochs,
            "train_loss": pf_train_loss,
            "val_logloss": pf_val_logloss,
            "val_auc": pf_val_auc,
            "milestones": {
                "epoch_1_train_loss": pf_train_loss[0],
                "best_val_logloss_epoch": pf_epochs[best_ll_idx],
                "best_val_logloss": pf_val_logloss[best_ll_idx],
                "es_best_weight_epoch": es_best_ep,
                "es_best_weight_val_logloss": pf_val_logloss[es_best_ep - 1],
                "es_best_validation_score": relu_es["best_validation_score"],
                "es_stop_epoch": es_stop_ep,
                "es_stop_val_logloss": pf_val_logloss[es_stop_ep - 1],
                "epoch_500_train_loss": pf_train_loss[-1],
                "epoch_500_val_logloss": pf_val_logloss[-1],
            },
        },
    }
    return mlp_activations, mlp_architectures, early_stopping_overfitting


def run_bootstrap_ci(
    y_final: np.ndarray,
    scores_dict: dict[str, np.ndarray],
    selected_name: str,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired bootstrap resampling B=2000 on Final Holdout (n=1000) across all models."""
    y = np.asarray(y_final, dtype=int)
    n = len(y)
    rng = np.random.default_rng(seed)
    boot_aucs = {k: np.empty(n_bootstrap, dtype=float) for k in scores_dict}
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        for k, s in scores_dict.items():
            boot_aucs[k][b] = fast_auc(yb, s[idx])

    models_out = {}
    for k, s in scores_dict.items():
        arr = boot_aucs[k]
        models_out[k] = {
            "point_estimate": float(roc_auc_score(y, s)),
            "se": float(arr.std(ddof=1)),
            "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)),
        }

    candidate_pairs = [
        (f"{selected_name} - Logistic Regression", selected_name, "Logistic Regression"),
        (f"{selected_name} - Random Forest", selected_name, "Random Forest"),
        (f"{selected_name} - MLP", selected_name, "MLP"),
        ("XGBoost - Logistic Regression", "XGBoost", "Logistic Regression"),
        ("RF - LR", "Random Forest", "Logistic Regression"),
        (f"Oracle - {selected_name}", "Oracle", selected_name),
    ]
    seen_labels: set[str] = set()
    diffs_out = {}
    for label, a, b in candidate_pairs:
        if a == b or label in seen_labels or a not in scores_dict or b not in scores_dict:
            continue
        seen_labels.add(label)
        pt = float(roc_auc_score(y, scores_dict[a]) - roc_auc_score(y, scores_dict[b]))
        diff_arr = boot_aucs[a] - boot_aucs[b]
        p_val = float(2.0 * min(np.mean(diff_arr <= 0.0), np.mean(diff_arr >= 0.0)))
        diffs_out[label] = {
            "point_estimate": pt,
            "se": float(diff_arr.std(ddof=1)),
            "ci_low": float(np.quantile(diff_arr, 0.025)),
            "ci_high": float(np.quantile(diff_arr, 0.975)),
            "p_value": p_val,
        }

    return {
        "B": n_bootstrap,
        "seed": seed,
        "dataset": f"final_holdout (n={n})",
        "method": (
            f"Paired bootstrap resampling with np.random.default_rng({seed}); "
            "two-sided p = 2 * min(P(diff<=0), P(diff>=0))"
        ),
        "models": models_out,
        "paired_differences": diffs_out,
    }


def _map_transformed_to_raw(feature_name: str) -> str:
    if feature_name.startswith("shoe_type_"):
        return "shoe_type"
    if feature_name.startswith("payment_method_"):
        return "payment_method"
    return feature_name


def _compute_perm_imp(
    pipe: Pipeline, X_val: pd.DataFrame, y_val: pd.Series
) -> list[dict[str, Any]]:
    """Compute validation ROC-AUC permutation importance for a single pipeline."""
    est = copy.deepcopy(pipe)
    model_step = est.named_steps["model"]
    if hasattr(model_step, "n_jobs"):
        model_step.n_jobs = 1
    perm = permutation_importance(
        est,
        X_val,
        y_val,
        scoring="roc_auc",
        n_repeats=20,
        random_state=42,
    )
    rows = [
        {
            "feature": col,
            "importance_mean": float(perm.importances_mean[idx]),
            "importance_std": float(perm.importances_std[idx]),
        }
        for idx, col in enumerate(X_val.columns)
    ]
    rows.sort(key=lambda r: r["importance_mean"], reverse=True)
    return rows


def run_feature_importance(
    candidates: dict[str, Pipeline],
    X_val: pd.DataFrame,
    y_val: pd.Series,
    parallel: Parallel | None = None,
) -> dict[str, Any]:
    """Extract RF Gini MDI, LR coefficients, and Validation Permutation Importance for all 6 models."""
    rf_pipe = candidates["Random Forest"]
    lr_pipe = candidates["Logistic Regression"]
    transformed_names = get_transformed_feature_names(rf_pipe.named_steps["prep"])

    rf_imp = rf_pipe.named_steps["model"].feature_importances_
    rf_transformed = sorted(
        [
            {"feature": n, "importance": float(v)}
            for n, v in zip(transformed_names, rf_imp)
        ],
        key=lambda r: r["importance"],
        reverse=True,
    )

    rf_grouped_map: dict[str, float] = {}
    for name, val in zip(transformed_names, rf_imp):
        raw_feat = _map_transformed_to_raw(name)
        rf_grouped_map[raw_feat] = rf_grouped_map.get(raw_feat, 0.0) + float(val)
    rf_grouped_13 = sorted(
        [{"feature": k, "importance": v} for k, v in rf_grouped_map.items()],
        key=lambda r: r["importance"],
        reverse=True,
    )

    lr_model = lr_pipe.named_steps["model"]
    lr_coefs = lr_model.coef_[0]
    lr_transformed = sorted(
        [
            {"feature": n, "coef": float(w), "abs_coef": float(abs(w))}
            for n, w in zip(transformed_names, lr_coefs)
        ],
        key=lambda r: r["abs_coef"],
        reverse=True,
    )

    lr_grouped_map: dict[str, float] = {}
    for name, w in zip(transformed_names, lr_coefs):
        raw_feat = _map_transformed_to_raw(name)
        lr_grouped_map[raw_feat] = max(lr_grouped_map.get(raw_feat, 0.0), float(abs(w)))
    lr_grouped_13 = sorted(
        [{"feature": k, "max_abs_coef": v} for k, v in lr_grouped_map.items()],
        key=lambda r: r["max_abs_coef"],
        reverse=True,
    )

    if parallel is not None:
        perm_list = parallel(
            delayed(_compute_perm_imp)(candidates[n], X_val, y_val)
            for n in MODEL_CANDIDATE_ORDER
        )
        perm_models = dict(zip(MODEL_CANDIDATE_ORDER, perm_list))
    else:
        perm_models = {
            n: _compute_perm_imp(candidates[n], X_val, y_val)
            for n in MODEL_CANDIDATE_ORDER
        }

    return {
        "rf_gini_mdi": {
            "transformed_19": rf_transformed,
            "grouped_13": rf_grouped_13,
        },
        "lr_coefficients": {
            "intercept": float(lr_model.intercept_[0]),
            "transformed_19": lr_transformed,
            "grouped_13": lr_grouped_13,
        },
        "validation_permutation_importance": {
            "dataset": f"validation.csv (n={len(X_val)})",
            "scoring": "roc_auc",
            "n_repeats": 20,
            "random_state": 42,
            "models": perm_models,
        },
    }


def run_shap_global(
    candidates: dict[str, Pipeline],
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    n_samples: int = 250,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact SHAP values on n=250 stratified Validation rows across 5 models."""
    X_sub, _, _, _ = train_test_split(
        X_val,
        y_val,
        train_size=n_samples,
        stratify=y_val,
        random_state=seed,
    )
    X_sub = X_sub.reset_index(drop=True)

    shap_model_names = [
        "XGBoost",
        "LightGBM",
        "CatBoost",
        "Random Forest",
        "Logistic Regression",
    ]

    # Precompute raw and normalized [0, 1] feature values for beeswarm coloring
    raw_values: dict[str, list[Any]] = {}
    norm_values: dict[str, list[float]] = {}
    shoe_rank = {v: i / max(1, len(SHOE_OPTIONS) - 1) for i, v in enumerate(SHOE_OPTIONS)}
    pay_rank = {v: i / max(1, len(PAYMENT_OPTIONS) - 1) for i, v in enumerate(PAYMENT_OPTIONS)}
    for feat in MODEL_FEATURES:
        if feat == "shoe_type":
            vals = X_sub[feat].astype(str).tolist()
            raw_values[feat] = vals
            norm_values[feat] = [round(shoe_rank.get(v, 0.5), 4) for v in vals]
        elif feat == "payment_method":
            vals = X_sub[feat].astype(str).tolist()
            raw_values[feat] = vals
            norm_values[feat] = [round(pay_rank.get(v, 0.5), 4) for v in vals]
        else:
            arr = X_sub[feat].to_numpy(dtype=float)
            raw_values[feat] = [
                int(v) if float(v).is_integer() else round(float(v), 3)
                for v in arr
            ]
            lo, hi = float(arr.min()), float(arr.max())
            span = hi - lo if hi > lo else 1.0
            norm_values[feat] = [round(float((v - lo) / span), 4) for v in arr]

    models_out: dict[str, Any] = {}
    for name in shap_model_names:
        pipe = candidates[name]
        prep = pipe.named_steps["prep"]
        model = pipe.named_steps["model"]
        transformed_names = get_transformed_feature_names(prep)
        X_sub_p = prep.transform(X_sub)
        pred_p = model.predict_proba(X_sub_p)[:, 1]

        if name == "Logistic Regression":
            X_tr_p = prep.transform(X_train)
            explainer = shap.LinearExplainer(model, X_tr_p)
            sv = np.asarray(explainer.shap_values(X_sub_p), dtype=float)
            ev = float(np.asarray(explainer.expected_value).ravel()[0])
            space = "log_odds"
            recon_p = expit(ev + sv.sum(axis=1))
        else:
            explainer = shap.TreeExplainer(model)
            sv_raw = explainer.shap_values(X_sub_p)
            ev_raw = explainer.expected_value
            if isinstance(sv_raw, list):
                sv = np.asarray(sv_raw[1], dtype=float)
                ev = float(np.asarray(ev_raw).ravel()[1])
            elif np.ndim(sv_raw) == 3:
                sv = np.asarray(sv_raw[:, :, 1], dtype=float)
                ev = float(np.asarray(ev_raw).ravel()[1])
            else:
                sv = np.asarray(sv_raw, dtype=float)
                ev = float(np.asarray(ev_raw).ravel()[0])

            if name == "Random Forest":
                space = "probability"
                recon_p = ev + sv.sum(axis=1)
            else:
                space = "log_odds"
                recon_p = expit(ev + sv.sum(axis=1))

        max_additivity_error = float(np.max(np.abs(recon_p - pred_p)))

        # Group transformed SHAP columns back to the 13 raw MODEL_FEATURES
        grouped_sv: dict[str, np.ndarray] = {
            feat: np.zeros(len(X_sub), dtype=float) for feat in MODEL_FEATURES
        }
        for col_idx, t_name in enumerate(transformed_names):
            raw_feat = _map_transformed_to_raw(t_name)
            grouped_sv[raw_feat] += sv[:, col_idx]

        mean_abs_list = sorted(
            [
                {
                    "feature": feat,
                    "mean_abs_shap": float(np.mean(np.abs(grouped_sv[feat]))),
                }
                for feat in MODEL_FEATURES
            ],
            key=lambda r: r["mean_abs_shap"],
            reverse=True,
        )

        models_out[name] = {
            "space": space,
            "expected_value": float(ev),
            "max_additivity_error": max_additivity_error,
            "mean_abs_shap": mean_abs_list,
            "shap_by_feature": {
                feat: [round(float(v), 5) for v in grouped_sv[feat]]
                for feat in MODEL_FEATURES
            },
        }

    return {
        "n_samples": int(len(X_sub)),
        "seed": int(seed),
        "dataset": f"validation.csv (stratified n={len(X_sub)})",
        "features": list(MODEL_FEATURES),
        "raw_values": raw_values,
        "norm_values": norm_values,
        "models": models_out,
    }


def run_curves(
    y_val: np.ndarray,
    val_scores: dict[str, np.ndarray],
    y_final: np.ndarray,
    final_scores: dict[str, np.ndarray],
) -> dict[str, Any]:
    """Compute ROC/PR curve coordinates on Val & Final Holdout plus Val Calibration."""
    def split_curves(y_true: np.ndarray, scores_map: dict[str, np.ndarray]) -> dict[str, Any]:
        roc_out = {}
        pr_out = {}
        for name, s in scores_map.items():
            fpr, tpr, _ = roc_curve(y_true, s)
            fpr_ds, tpr_ds = downsample_curve(fpr, tpr, max_points=250)
            roc_out[name] = {
                "fpr": fpr_ds,
                "tpr": tpr_ds,
                "auc": float(roc_auc_score(y_true, s)),
            }
            prec, rec, _ = precision_recall_curve(y_true, s)
            rec_ds, prec_ds = downsample_curve(rec, prec, max_points=250)
            pr_out[name] = {
                "recall": rec_ds,
                "precision": prec_ds,
                "ap": float(average_precision_score(y_true, s)),
            }
        return {
            "positive_rate": float(np.mean(y_true)),
            "roc": roc_out,
            "pr": pr_out,
        }

    cal_models = {}
    bins = np.linspace(0.0, 1.0, 11)
    for name in MODEL_CANDIDATE_ORDER:
        p = val_scores[name]
        prob_true, prob_pred = calibration_curve(y_val, p, n_bins=10, strategy="uniform")
        bin_idx = np.clip(np.digitize(p, bins[1:-1], right=True), 0, 9)
        counts_all = np.bincount(bin_idx, minlength=10)
        non_empty_counts = counts_all[counts_all > 0]
        ece = float(
            np.sum(np.abs(prob_true - prob_pred) * non_empty_counts) / len(y_val)
        )
        cal_models[name] = {
            "prob_true": prob_true.tolist(),
            "prob_pred": prob_pred.tolist(),
            "bin_counts": non_empty_counts.tolist(),
            "brier_score": float(brier_score_loss(y_val, p)),
            "ece": ece,
        }

    return {
        "validation": split_curves(y_val, val_scores),
        "final_holdout": split_curves(y_final, final_scores),
        "calibration_validation": {
            "dataset": f"validation.csv (n={len(y_val)})",
            "n_bins": 10,
            "strategy": "uniform",
            "models": cal_models,
        },
    }


def _run_single_seed(
    seed: int,
    best_xgb_params: dict[str, Any],
    best_lgbm_params: dict[str, Any],
) -> dict[str, Any]:
    """Run one independent simulation seed comparing LR, RF, XGBoost, LightGBM, MLP-ReLU."""
    df_s = generate_shoe_orders(n_samples=3000, seed=seed, id_prefix="S")
    X_s = df_s[MODEL_FEATURES]
    y_s = df_s[TARGET_COL].astype(int)
    tr_idx, _ = train_test_split(
        np.arange(len(df_s)), test_size=0.4, random_state=seed, stratify=y_s
    )
    test_seed = seed + 10000
    test_df = generate_shoe_orders(n_samples=1000, seed=test_seed, id_prefix="ST")
    X_te = test_df[MODEL_FEATURES]
    y_te = test_df[TARGET_COL].to_numpy(dtype=int)

    prep = make_preprocessor()
    X_tr_p = prep.fit_transform(X_s.iloc[tr_idx])
    y_tr_arr = y_s.iloc[tr_idx].to_numpy(dtype=int)
    X_te_p = prep.transform(X_te)

    estimators = {
        "LR": LogisticRegression(max_iter=1000, random_state=seed),
        "RF": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=8,
            random_state=seed,
            n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            **{
                "n_estimators": 180,
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.85,
                "colsample_bytree": 0.85,
                "min_child_weight": 5,
                "reg_lambda": 1.5,
                **best_xgb_params,
                "random_state": seed,
                "eval_metric": "logloss",
                "n_jobs": 1,
            }
        ),
        "LightGBM": LGBMClassifier(
            **{
                "n_estimators": 180,
                "max_depth": 4,
                "num_leaves": 15,
                "learning_rate": 0.05,
                "subsample": 0.85,
                "subsample_freq": 1,
                "colsample_bytree": 0.85,
                "min_child_samples": 20,
                "reg_lambda": 1.5,
                **best_lgbm_params,
                "random_state": seed,
                "verbosity": -1,
                "n_jobs": 1,
            }
        ),
        "MLP-ReLU": MLPClassifier(
            hidden_layer_sizes=(32, 16),
            activation="relu",
            solver="adam",
            alpha=0.01,
            learning_rate_init=0.001,
            batch_size=64,
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=25,
            random_state=seed,
        ),
    }
    row_aucs = {}
    for mname, est in estimators.items():
        est.fit(X_tr_p, y_tr_arr)
        row_aucs[mname] = fast_auc(y_te, est.predict_proba(X_te_p)[:, 1])
    return {"seed": seed, "test_seed": test_seed, "roc_auc": row_aucs}


def run_multi_seed_stability(
    best_xgb_params: dict[str, Any],
    best_lgbm_params: dict[str, Any],
    seeds: range = range(100, 110),
    parallel: Parallel | None = None,
) -> dict[str, Any]:
    """Run appendix stability experiment across 10 independent simulation seeds."""
    seed_list = list(seeds)
    if parallel is not None:
        per_seed = parallel(
            delayed(_run_single_seed)(s, best_xgb_params, best_lgbm_params)
            for s in seed_list
        )
    else:
        per_seed = [
            _run_single_seed(s, best_xgb_params, best_lgbm_params) for s in seed_list
        ]

    model_keys = ["LR", "RF", "XGBoost", "LightGBM", "MLP-ReLU"]
    collected = {k: [] for k in model_keys}
    for item in per_seed:
        for mname, auc in item["roc_auc"].items():
            collected[mname].append(auc)

    summary = {}
    for mname, vals in collected.items():
        arr = np.asarray(vals, dtype=float)
        summary[mname] = {
            "mean": float(arr.mean()),
            "std": float(arr.std(ddof=1)),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    return {
        "note": (
            "Appendix multi-seed stability experiment across 10 independent seeds "
            "(100..109; each generating 3,000 rows with 60% Train=1,800 and an independent "
            "1,000-row test set at seed+10000). Primary frozen protocol (seed 42/20261210) untouched."
        ),
        "seeds": seed_list,
        "per_seed": per_seed,
        "summary": summary,
    }


def load_or_fit_candidates(
    X_train: pd.DataFrame, y_train: pd.Series, tuned_params: dict[str, Any]
) -> dict[str, Pipeline]:
    """Load frozen candidate_models.joblib if present, otherwise fit cleanly in memory."""
    cand_path = MODEL_DIR / "candidate_models.joblib"
    if cand_path.exists():
        return joblib.load(cand_path)
    fitted = {}
    for name, est in build_estimators(tuned_params=tuned_params, seed=42).items():
        pipe = Pipeline([("prep", make_preprocessor()), ("model", est)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
    return fitted


def main() -> None:
    t0 = time.perf_counter()

    raw_df = pd.read_csv(DATA_DIR / "raw" / "shoe_orders.csv", keep_default_na=False)
    train_df = pd.read_csv(DATA_DIR / "train.csv", keep_default_na=False)
    val_df = pd.read_csv(DATA_DIR / "validation.csv", keep_default_na=False)
    expl_df = pd.read_csv(DATA_DIR / "exploratory_test.csv", keep_default_na=False)
    final_df = pd.read_csv(DATA_DIR / "test.csv", keep_default_na=False)

    metrics_path = MODEL_DIR / "model_metrics.json"
    metrics_json = (
        json.loads(metrics_path.read_text(encoding="utf-8"))
        if metrics_path.exists()
        else {}
    )
    selected_name = metrics_json.get("model", MODEL_CANDIDATE_ORDER[0])
    optuna_tuning = metrics_json.get("optuna_tuning", {})
    tuned_params = {
        name: info.get("best_params", {}) for name, info in optuna_tuning.items()
    }
    best_xgb_params = tuned_params.get("XGBoost", {})
    best_lgbm_params = tuned_params.get("LightGBM", {})

    X_train, y_train = train_df[MODEL_FEATURES].copy(), train_df[TARGET_COL].astype(int)
    X_val, y_val = val_df[MODEL_FEATURES].copy(), val_df[TARGET_COL].astype(int)
    X_expl, y_expl = expl_df[MODEL_FEATURES].copy(), expl_df[TARGET_COL].astype(int)
    X_final, y_final = final_df[MODEL_FEATURES].copy(), final_df[TARGET_COL].astype(int)

    candidates = load_or_fit_candidates(X_train, y_train, tuned_params)

    # Pre-transform strictly on Train for ablations & NumPy sandbox
    prep = make_preprocessor()
    X_train_p = prep.fit_transform(X_train)
    X_val_p = prep.transform(X_val)
    X_final_p = prep.transform(X_final)
    y_train_arr = y_train.to_numpy(dtype=int)
    y_val_arr = y_val.to_numpy(dtype=int)
    y_final_arr = y_final.to_numpy(dtype=int)

    eda_res = run_eda(raw_df, train_df)
    perc_res, z_val_perc, z_final_perc = run_perceptron(
        X_train, y_train, X_val, y_val, X_expl, y_expl, X_final, y_final
    )
    base_oracle_res, p_oracle_val, p_oracle_final = run_baselines_and_oracle(
        train_df, val_df, final_df
    )
    imbalance_res = run_imbalance_experiments(
        X_train_p,
        y_train_arr,
        X_val_p,
        y_val_arr,
        X_final_p,
        y_final_arr,
        best_xgb_params,
        seed=42,
        best_lgbm_params=best_lgbm_params,
    )
    numpy_sandbox_res = train_numpy_mlp_sandbox(
        X_train_p,
        y_train_arr,
        X_val_p,
        y_val_arr,
        X_final_p,
        y_final_arr,
        lr=0.02,
        epochs=150,
        batch_size=32,
        l2=0.005,
        patience=25,
        seed=42,
    )
    shap_res = run_shap_global(
        candidates, X_train, X_val, y_val, n_samples=250, seed=42
    )

    with Parallel(n_jobs=min(8, os.cpu_count() or 4)) as parallel:
        mlp_act, mlp_arch, es_overfit = run_mlp_ablations(
            X_train_p,
            y_train_arr,
            X_val_p,
            y_val_arr,
            X_final_p,
            y_final_arr,
            parallel=parallel,
        )
        fi_res = run_feature_importance(candidates, X_val, y_val, parallel=parallel)
        multi_seed_res = run_multi_seed_stability(
            best_xgb_params=best_xgb_params,
            best_lgbm_params=best_lgbm_params,
            seeds=range(100, 110),
            parallel=parallel,
        )

    val_scores = {
        name: candidates[name].predict_proba(X_val)[:, 1]
        for name in MODEL_CANDIDATE_ORDER
    }
    val_scores["Perceptron"] = z_val_perc
    val_scores["Oracle"] = p_oracle_val

    final_scores = {
        name: candidates[name].predict_proba(X_final)[:, 1]
        for name in MODEL_CANDIDATE_ORDER
    }
    final_scores["Perceptron"] = z_final_perc

    bootstrap_scores = {
        "Oracle": p_oracle_final,
        **final_scores,
    }
    bootstrap_res = run_bootstrap_ci(
        y_final_arr,
        bootstrap_scores,
        selected_name=selected_name,
        n_bootstrap=2000,
        seed=42,
    )

    final_scores_with_oracle = {**final_scores, "Oracle": p_oracle_final}
    curves_res = run_curves(
        y_val_arr, val_scores, y_final_arr, final_scores_with_oracle
    )

    elapsed = float(time.perf_counter() - t0)
    payload = {
        "metadata": {
            "generated_by": "run_revision_experiments.py",
            "note": (
                "Post-hoc revision experiments, EDA, imbalance ablation, pure-NumPy sandbox, "
                "global SHAP (n=250), interpretability & multi-seed stability. "
                "Frozen best_return_risk_model.joblib, model_metrics.json, verification.json, "
                "and CSV datasets were NOT modified."
            ),
            "runtime_seconds": round(elapsed, 3),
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
        },
        "eda": eda_res,
        "perceptron": perc_res,
        "baselines_and_oracle": base_oracle_res,
        "imbalance_ablation": imbalance_res,
        "mlp_activations": mlp_act,
        "mlp_architectures": mlp_arch,
        "early_stopping_overfitting": es_overfit,
        "numpy_mlp_sandbox": numpy_sandbox_res,
        "bootstrap_ci": bootstrap_res,
        "feature_importance": fi_res,
        "shap_global": shap_res,
        "curves": curves_res,
        "multi_seed_stability": multi_seed_res,
    }

    OUTPUT_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(
        f"Saved {OUTPUT_PATH} in {elapsed:.2f}s ({OUTPUT_PATH.stat().st_size} bytes)"
    )


if __name__ == "__main__":
    main()
