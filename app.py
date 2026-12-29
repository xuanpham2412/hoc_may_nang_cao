"""Backend Web Demo (Flask) — Hệ thống Dự đoán Rủi ro Hoàn trả Đơn hàng Giày (ShoeGuard).

Chạy bằng lệnh: python app.py  ->  Mở trình duyệt tại http://127.0.0.1:8502
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
from typing import Any

from flask import Flask, jsonify, render_template, request, send_file
import joblib
import numpy as np
import pandas as pd

from core.business import (
    detect_ood,
    detect_ood_batch,
    export_batch_excel,
    extract_order_warnings,
    format_vn_int,
    format_vnd,
    prepare_uploaded_orders,
    read_orders_file,
    risk_level_and_action,
    simulate_business_roi,
    validate_orders_with_notes,
)
from core.constants import (
    DEFAULT_TRAIN_BOUNDS,
    FEATURE_LABELS,
    MODEL_CANDIDATE_ORDER,
    MODEL_FEATURES,
    PAYMENT_SHORT,
    PRESET_CONFIGS,
)
from core.explainability import explain_shap_local
from core.models import make_preprocessor, train_numpy_mlp_sandbox

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

BEST_MODEL_PATH = MODELS_DIR / "best_return_risk_model.joblib"
CANDIDATE_MODELS_PATH = MODELS_DIR / "candidate_models.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
REVISION_PATH = MODELS_DIR / "revision_results.json"
VERIFICATION_PATH = MODELS_DIR / "verification.json"

SAMPLE_CSV_PATH = DATA_DIR / "sample_20_orders.csv"
SAMPLE_XLSX_PATH = DATA_DIR / "sample_20_orders.xlsx"
LEGACY_SAMPLE_PATH = BASE_DIR / "data_test" / "10_don_shoe_return_risk_20.csv"
LEGACY_METRICS_PATH = BASE_DIR.parent / "shoe-return-risk" / "models" / "model_metrics.json"
TRAIN_CSV_PATH = DATA_DIR / "train.csv"
VAL_CSV_PATH = DATA_DIR / "validation.csv"
TEST_CSV_PATH = DATA_DIR / "test.csv"
RAW_CSV_PATH = DATA_DIR / "raw" / "shoe_orders.csv"

app = Flask(__name__)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


# Nạp sẵn mô hình & dữ liệu một lần khi khởi động server
CANDIDATE_MODELS: dict[str, Any] = joblib.load(CANDIDATE_MODELS_PATH)
MODEL_METRICS: dict[str, Any] = _load_json(METRICS_PATH)
REVISION_RESULTS: dict[str, Any] = _load_json(REVISION_PATH)
VERIFICATION: dict[str, Any] = _load_json(VERIFICATION_PATH)

PRIMARY_MODEL_NAME: str = str(MODEL_METRICS.get("model", "CatBoost"))
# Giữ lại Random Forest + 2 mô hình hiệu quả nhất cho bài toán trên Demo (CatBoost & XGBoost)
DEMO_MODEL_ORDER: list[str] = ["CatBoost", "XGBoost", "Random Forest"]
TRAIN_BOUNDS: dict[str, Any] = REVISION_RESULTS.get("eda", {}).get("train_bounds", DEFAULT_TRAIN_BOUNDS)

_TRAIN_DF = pd.read_csv(TRAIN_CSV_PATH)
_VAL_DF = pd.read_csv(VAL_CSV_PATH)
_TEST_DF = pd.read_csv(TEST_CSV_PATH)
_RAW_DF = pd.read_csv(RAW_CSV_PATH) if RAW_CSV_PATH.exists() else pd.concat([_TRAIN_DF, _VAL_DF], ignore_index=True)
_ALL_DF = pd.concat([_RAW_DF, _TEST_DF], ignore_index=True)
_VIZ_DATASETS: dict[str, pd.DataFrame] = {
    "raw": _RAW_DF,
    "train": _TRAIN_DF,
    "val": _VAL_DF,
    "test": _TEST_DF,
    "all": _ALL_DF,
}
_SHAP_BG_DF = _TRAIN_DF.loc[:, MODEL_FEATURES].sample(n=min(150, len(_TRAIN_DF)), random_state=42)

# Tiền xử lý sẵn cho Sandbox Huấn luyện lại MLP NumPy (< 0.3s mỗi lần retrain)
_SANDBOX_PREP = make_preprocessor()
_X_TR_P = _SANDBOX_PREP.fit_transform(_TRAIN_DF.loc[:, MODEL_FEATURES])
_X_VA_P = _SANDBOX_PREP.transform(_VAL_DF.loc[:, MODEL_FEATURES])
_X_TE_P = _SANDBOX_PREP.transform(_TEST_DF.loc[:, MODEL_FEATURES])
_Y_TR = _TRAIN_DF["returned"].to_numpy(dtype=int)
_Y_VA = _VAL_DF["returned"].to_numpy(dtype=int)
_Y_TE = _TEST_DF["returned"].to_numpy(dtype=int)


def _model_threshold(model_name: str) -> float:
    models_dict = MODEL_METRICS.get("models", {})
    if model_name in models_dict and "threshold" in models_dict[model_name]:
        return float(models_dict[model_name]["threshold"])
    return float(MODEL_METRICS.get("classification_threshold", 0.21))


def _precompute_eval_bundle() -> dict[str, Any]:
    """Tính sẵn xác suất dự đoán trên Final Holdout & Validation để thanh trượt ngưỡng θ phản hồi tức thời."""
    splits = {
        "final": (_TEST_DF.loc[:, MODEL_FEATURES], _Y_TE.tolist()),
        "val": (_VAL_DF.loc[:, MODEL_FEATURES], _Y_VA.tolist()),
    }
    out: dict[str, Any] = {}
    for split_key, (x_df, y_list) in splits.items():
        probs_map: dict[str, list[float]] = {}
        for m_name in DEMO_MODEL_ORDER:
            if m_name in CANDIDATE_MODELS:
                p = CANDIDATE_MODELS[m_name].predict_proba(x_df)[:, 1]
                probs_map[m_name] = [round(float(v), 5) for v in p]
        out[split_key] = {"y_true": y_list, "probs": probs_map}
    return out


EVAL_BUNDLE = _precompute_eval_bundle()


def _build_default_orders() -> list[dict[str, Any]]:
    """Kết hợp 4 kịch bản mẫu nổi bật + 20 đơn hàng từ sample_20_orders.csv."""
    orders: list[dict[str, Any]] = []
    preset_order = [
        ("PRESET-LOW", "Kịch bản: Rủi ro Thấp", PRESET_CONFIGS["low"]),
        ("PRESET-NEAR", "Kịch bản: Đơn Cận ngưỡng", PRESET_CONFIGS["near_threshold"]),
        ("PRESET-HIGH", "Kịch bản: Rủi ro Cao", PRESET_CONFIGS["high"]),
        ("PRESET-OOD", "Kịch bản: Thử nghiệm OOD", PRESET_CONFIGS["ood"]),
    ]
    for code, title, cfg in preset_order:
        past = int(cfg["customer_past_orders"])
        ord_sz = int(cfg["ordered_size"])
        usu_sz = int(cfg["usual_size"])
        orders.append(
            {
                "order_id": code,
                "title": f"{cfg['label']} ({cfg['shoe_type']} Size {ord_sz}/{usu_sz}, {PAYMENT_SHORT.get(cfg['payment_method'], cfg['payment_method'])})",
                "features": {
                    "shoe_type": cfg["shoe_type"],
                    "payment_method": cfg["payment_method"],
                    "ordered_size": ord_sz,
                    "usual_size": usu_sz,
                    "size_diff": abs(ord_sz - usu_sz),
                    "customer_return_rate": round(float(cfg["customer_return_rate_pct"]) / 100.0, 4),
                    "customer_past_orders": past,
                    "order_price": int(cfg["order_price"]),
                    "shipping_km": float(cfg["shipping_km"]),
                    "discount_pct": int(cfg["discount_pct"]),
                    "is_new_customer": 1 if past <= 2 else 0,
                    "product_rating": float(cfg["product_rating"]),
                    "bought_same_model": int(cfg["bought_same_model"]),
                },
            }
        )

    if SAMPLE_CSV_PATH.exists():
        df_s = pd.read_csv(SAMPLE_CSV_PATH)
        for idx, row in df_s.iterrows():
            oid = str(row.get("order_id", f"DH{idx + 1:03d}"))
            ord_sz = int(row["ordered_size"])
            usu_sz = int(row["usual_size"])
            past = int(row["customer_past_orders"])
            ret_pct = round(float(row["customer_return_rate"]) * 100)
            orders.append(
                {
                    "order_id": oid,
                    "title": f"{oid} — {row['shoe_type']} (Size {ord_sz}/{usu_sz}, {PAYMENT_SHORT.get(str(row['payment_method']), row['payment_method'])}, hoàn {ret_pct}%)",
                    "features": {
                        "shoe_type": str(row["shoe_type"]),
                        "payment_method": str(row["payment_method"]),
                        "ordered_size": ord_sz,
                        "usual_size": usu_sz,
                        "size_diff": abs(ord_sz - usu_sz),
                        "customer_return_rate": float(row["customer_return_rate"]),
                        "customer_past_orders": past,
                        "order_price": int(row["order_price"]),
                        "shipping_km": float(row["shipping_km"]),
                        "discount_pct": int(row["discount_pct"]),
                        "is_new_customer": 1 if past <= 2 else 0,
                        "product_rating": float(row["product_rating"]),
                        "bought_same_model": int(row["bought_same_model"]),
                    },
                }
            )
    return orders


DEFAULT_ORDERS = _build_default_orders()


def _normalize_single_features(raw: dict[str, Any]) -> dict[str, Any]:
    ordered_size = int(round(float(raw.get("ordered_size", raw.get("size", 40)))))
    usual_size = int(round(float(raw.get("usual_size", ordered_size))))
    past_orders = max(0, int(round(float(raw.get("customer_past_orders", 3)))))
    rate = float(raw.get("customer_return_rate", 0.2))
    if rate > 1.0:
        rate = rate / 100.0
    rate = max(0.0, min(1.0, rate))
    return {
        "shoe_type": str(raw.get("shoe_type", "Sneaker")),
        "payment_method": str(raw.get("payment_method", "COD")),
        "ordered_size": ordered_size,
        "usual_size": usual_size,
        "size_diff": abs(ordered_size - usual_size),
        "customer_return_rate": rate,
        "customer_past_orders": past_orders,
        "order_price": float(raw.get("order_price", 850_000)),
        "shipping_km": float(raw.get("shipping_km", 15.0)),
        "discount_pct": float(raw.get("discount_pct", 10)),
        "is_new_customer": 1 if past_orders <= 2 else 0,
        "product_rating": float(raw.get("product_rating", 4.2)),
        "bought_same_model": 1 if int(round(float(raw.get("bought_same_model", 0)))) == 1 else 0,
    }


def _build_model_rows(ordered_names: list[str]) -> list[dict[str, Any]]:
    """Tạo bảng chỉ số đánh giá trên Final Holdout (n=1.000) theo danh sách mô hình."""
    rows: list[dict[str, Any]] = []
    models_dict = MODEL_METRICS.get("models", {})
    for name in ordered_names:
        if name not in models_dict:
            continue
        info = models_dict[name]
        m = info["test"]
        cm = m["confusion_matrix"]
        is_best = name == PRIMARY_MODEL_NAME
        rows.append(
            {
                "name": f"{name} (Đề xuất · Val-Selected)" if is_best else name,
                "model_key": name,
                "threshold": round(float(info["threshold"]), 2),
                "accuracy": round(float(m["accuracy"]) * 100, 1),
                "precision": round(float(m["precision"]) * 100, 1),
                "recall": round(float(m["recall"]) * 100, 1),
                "f1": round(float(m["f1"]) * 100, 1),
                "roc_auc": round(float(m["roc_auc"]), 4),
                "pr_auc": round(float(m["average_precision"]), 4),
                "fn": int(cm[1][0]),
                "highlight": is_best,
            }
        )
    return rows


def _build_model_comparison_rows() -> list[dict[str, Any]]:
    """Tạo bảng đối chiếu trên Final Holdout (n=1.000) cho 3 mô hình giữ lại: Random Forest, XGBoost & CatBoost."""
    return _build_model_rows(["Random Forest", "XGBoost", "CatBoost"])


def _load_legacy_baseline() -> dict[str, Any] | None:
    """Đọc chỉ số bản demo gốc shoe-return-risk (9 đặc trưng, Logistic Regression) nếu có."""
    if not LEGACY_METRICS_PATH.exists():
        return None
    legacy = _load_json(LEGACY_METRICS_PATH)
    if not legacy:
        return None
    cm = legacy.get("confusion_matrix") or [[0, 0], [0, 0]]
    total = max(1, sum(sum(r) for r in cm))
    acc = (cm[0][0] + cm[1][1]) / total
    return {
        "name": f"Bản gốc shoe-return-risk ({legacy.get('model', 'Logistic Regression')}, 9 cột)",
        "threshold": round(float(legacy.get("classification_threshold", 0.5)), 2),
        "accuracy": round(acc * 100, 1),
        "precision": round(float(legacy.get("precision", 0.0)) * 100, 1),
        "recall": round(float(legacy.get("recall", 0.0)) * 100, 1),
        "f1": round(float(legacy.get("f1", 0.0)) * 100, 1),
        "roc_auc": round(float(legacy.get("roc_auc", 0.0)), 4),
        "fn": int(cm[1][0]),
        "train_rows": int(legacy.get("train_rows", 2400)),
        "test_rows": int(legacy.get("test_rows", 600)),
    }


def _build_initial_summary() -> dict[str, Any]:
    prov = MODEL_METRICS.get("provenance", {})
    splits = prov.get("split_counts", {})
    final_eval = prov.get("final_evaluation", {})
    eda = REVISION_RESULTS.get("eda", {})
    sandbox = REVISION_RESULTS.get("numpy_mlp_sandbox", {})
    checks = [
        ("split_index_overlap", False),
        ("all_rows_partitioned", True),
        ("metadata_excluded_from_features", True),
        ("train_only_scaler_verified", True),
        ("serialization_predictions_equal", True),
        ("unknown_category_prediction_finite", True),
        ("independent_final_features_disjoint", True),
        ("deterministic_retraining_metrics_equal_within_1e_minus12", True),
    ]
    passed_checks = sum(1 for k, exp in checks if VERIFICATION.get(k) is exp)

    best_val_auc = float(
        MODEL_METRICS.get("models", {}).get(PRIMARY_MODEL_NAME, {}).get("validation", {}).get("roc_auc", 0.0)
    )
    shap_primary = REVISION_RESULTS.get("shap_global", {}).get("models", {}).get(PRIMARY_MODEL_NAME, {})
    global_shap = [
        {
            "feature": FEATURE_LABELS.get(item["feature"], item["feature"]),
            "mean_abs_shap": item["mean_abs_shap"],
        }
        for item in shap_primary.get("mean_abs_shap", [])[:8]
    ]

    # Tính chỉ số tổng quan cho Tab 3 (Dashboard)
    n_raw = int(eda.get("n_rows", 3000))
    n_final = int(final_eval.get("rows", 1000))
    pos_raw = int(eda.get("positive_rows", 608))
    pos_final = int(final_eval.get("positives", 206))
    cm_primary = MODEL_METRICS.get("confusion_matrix", [[0, 0], [0, 0]])
    flagged_final = int(cm_primary[0][1]) + int(cm_primary[1][1])

    return {
        "primary_model": PRIMARY_MODEL_NAME,
        "primary_threshold": _model_threshold(PRIMARY_MODEL_NAME),
        "best_val_auc": round(best_val_auc, 4),
        "n_train": int(splits.get("train", {}).get("rows", 1800)),
        "n_val": int(splits.get("validation", {}).get("rows", 600)),
        "n_expl": int(splits.get("exploratory_test", {}).get("rows", 600)),
        "n_final": n_final,
        "n_total_all": n_raw + n_final,
        "pos_total_all": pos_raw + pos_final,
        "pos_rate_all": round((pos_raw + pos_final) / max(1, n_raw + n_final) * 100, 1),
        "flagged_final": flagged_final,
        "checks_passed": passed_checks,
        "checks_total": len(checks),
        "comparison_rows": _build_model_comparison_rows(),
        "all_model_rows": _build_model_rows(MODEL_CANDIDATE_ORDER),
        "legacy_baseline": _load_legacy_baseline(),
        "viz_default": _compute_viz_payload("raw", "all", "all"),
        "models_available": [m for m in DEMO_MODEL_ORDER if m in CANDIDATE_MODELS],
        "model_thresholds": {m: _model_threshold(m) for m in DEMO_MODEL_ORDER if m in CANDIDATE_MODELS},
        "eval_bundle": EVAL_BUNDLE,
        "sandbox": {
            "lr": sandbox.get("lr", 0.02),
            "epochs": sandbox.get("epochs", 150),
            "best_epoch": sandbox.get("best_epoch", 37),
            "epochs_ran": sandbox.get("epochs_ran", 62),
            "train_losses": sandbox.get("train_losses", []),
            "val_losses": sandbox.get("val_losses", []),
            "grad_check": {
                "max_error": f"{float(sandbox.get('grad_check', {}).get('max_error', 1.82e-08)):.2e}",
                "passed": bool(sandbox.get("grad_check", {}).get("passed", True)),
            },
            "architecture": sandbox.get("architecture", "[19 → 24 → 12 → 1]"),
        },
        "dashboard": {
            "n_raw": n_raw,
            "pos_raw": pos_raw,
            "pos_rate_raw": round(pos_raw / max(1, n_raw) * 100, 1),
            "monthly_stats": eda.get("monthly_stats", []),
            "return_reasons": eda.get("return_reasons", {}).get("overall", []),
            "total_returned_raw": int(eda.get("return_reasons", {}).get("total_returned", pos_raw)),
            "categorical_return_rates": eda.get("categorical_return_rates", {}),
            "global_shap": global_shap,
            "optuna": {
                k: {
                    "best_val_auc": round(float(v.get("best_val_auc", 0.0)), 4),
                    "best_params": v.get("best_params", {}),
                }
                for k, v in MODEL_METRICS.get("optuna_tuning", {}).items()
                if k in DEMO_MODEL_ORDER
            },
        },
    }


_VIZ_NUM_COLS = [
    "size_diff",
    "customer_return_rate",
    "bought_same_model",
    "product_rating",
    "shipping_km",
    "discount_pct",
    "is_new_customer",
    "customer_past_orders",
    "usual_size",
    "ordered_size",
    "order_price",
]

_VIZ_SHORT_LABELS = {
    "size_diff": "Lệch size",
    "customer_return_rate": "TL hoàn cũ",
    "bought_same_model": "Mua lại mẫu",
    "product_rating": "Đánh giá ★",
    "shipping_km": "Khoảng cách",
    "discount_pct": "Giảm giá %",
    "is_new_customer": "Khách mới",
    "customer_past_orders": "Số đơn cũ",
    "usual_size": "Size chuẩn",
    "ordered_size": "Size đặt",
    "order_price": "Giá đơn",
    "returned": "Hoàn đơn",
}


def _group_return_stats(df: pd.DataFrame, group_series: pd.Series, order: list[str] | None = None) -> list[dict[str, Any]]:
    if df.empty:
        return []
    tmp = pd.DataFrame({"group": group_series.astype(str), "returned": df["returned"].astype(int)})
    agg = (
        tmp.groupby("group", sort=False)["returned"]
        .agg(count="count", positives="sum", return_rate="mean")
        .reset_index()
    )
    if order:
        rank = {k: i for i, k in enumerate(order)}
        agg["_rank"] = agg["group"].map(lambda x: rank.get(x, 999))
        agg = agg.sort_values(["_rank", "return_rate"], ascending=[True, False]).drop(columns=["_rank"])
    else:
        agg = agg.sort_values("return_rate", ascending=False)
    return [
        {
            "label": str(r["group"]),
            "count": int(r["count"]),
            "positives": int(r["positives"]),
            "return_rate_pct": round(float(r["return_rate"]) * 100.0, 1),
        }
        for _, r in agg.iterrows()
    ]


def _compute_viz_payload(dataset_key: str = "raw", shoe_type: str = "all", payment_method: str = "all") -> dict[str, Any]:
    df = _VIZ_DATASETS.get(dataset_key, _RAW_DF)
    if shoe_type and shoe_type != "all":
        df = df[df["shoe_type"] == shoe_type]
    if payment_method and payment_method != "all":
        df = df[df["payment_method"] == payment_method]

    n_rows = int(len(df))
    if n_rows == 0:
        return {
            "dataset": dataset_key,
            "shoe_type": shoe_type,
            "payment_method": payment_method,
            "kpis": {
                "total": 0,
                "returned_count": 0,
                "return_rate_pct": 0.0,
                "size_mismatch_pct": 0.0,
                "cod_pct": 0.0,
                "avg_price_vnd": 0,
            },
            "shoe_type_stats": [],
            "groups": {},
            "return_rate_hist": {"labels": [], "not_returned": [], "returned": [], "return_rate_pct": []},
            "pearson_with_returned": [],
            "correlation_matrix": {"keys": [], "labels": [], "matrix": []},
            "numeric_summary": [],
        }

    ret_sum = int(df["returned"].sum())
    ret_rate = float(df["returned"].mean()) * 100.0
    mismatch_pct = float((df["size_diff"] >= 1).mean()) * 100.0
    cod_pct = float((df["payment_method"] == "COD").mean()) * 100.0
    avg_price = int(round(float(df["order_price"].mean())))

    shoe_stats = _group_return_stats(df, df["shoe_type"])
    size_diff_bucket = np.where(
        df["size_diff"] == 0,
        "0 (Đúng size)",
        np.where(df["size_diff"] == 1, "1 (Lệch 1 size)", "2+ (Lệch ≥2 size)"),
    )
    pay_display = df["payment_method"].map(lambda x: PAYMENT_SHORT.get(str(x), str(x)))
    rating_bucket = pd.cut(
        df["product_rating"].astype(float),
        bins=[0.0, 3.5, 4.0, 4.5, 5.1],
        labels=["< 3.5 ★", "3.5–4.0 ★", "4.0–4.5 ★", "4.5–5.0 ★"],
        right=False,
    ).astype(str)
    is_new_lbl = np.where(df["is_new_customer"] == 1, "Khách mới (≤2 đơn)", "Khách quen (>2 đơn)")
    same_lbl = np.where(df["bought_same_model"] == 1, "Đã từng mua mẫu này", "Chưa từng mua mẫu này")
    disc_lbl = df["discount_pct"].astype(int).astype(str) + "%"
    disc_order = [f"{v}%" for v in sorted(df["discount_pct"].astype(int).unique().tolist())]

    groups = {
        "size_diff": _group_return_stats(df, pd.Series(size_diff_bucket, index=df.index), ["0 (Đúng size)", "1 (Lệch 1 size)", "2+ (Lệch ≥2 size)"]),
        "payment_method": _group_return_stats(df, pay_display),
        "product_rating": _group_return_stats(df, rating_bucket, ["< 3.5 ★", "3.5–4.0 ★", "4.0–4.5 ★", "4.5–5.0 ★"]),
        "is_new_customer": _group_return_stats(df, pd.Series(is_new_lbl, index=df.index), ["Khách quen (>2 đơn)", "Khách mới (≤2 đơn)"]),
        "bought_same_model": _group_return_stats(df, pd.Series(same_lbl, index=df.index), ["Chưa từng mua mẫu này", "Đã từng mua mẫu này"]),
        "discount_pct": _group_return_stats(df, disc_lbl, disc_order),
        "order_month": _group_return_stats(df, df["order_month"], ["T1", "T2", "T3", "T4", "T5", "T6"]),
    }

    # Histogram 10 khoảng tỷ lệ hoàn lịch sử [0..100%] tách Hoàn vs Không hoàn
    edges = np.linspace(0.0, 1.0, 11)
    r_vals = df["customer_return_rate"].to_numpy(dtype=float)
    y_vals = df["returned"].to_numpy(dtype=int)
    c0, _ = np.histogram(r_vals[y_vals == 0], bins=edges)
    c1, _ = np.histogram(r_vals[y_vals == 1], bins=edges)
    hist_labels = [f"{int(edges[i] * 100)}–{int(edges[i + 1] * 100)}%" for i in range(10)]
    hist_rates = [
        round(float(c1[i]) / max(1, int(c0[i] + c1[i])) * 100.0, 1) if (c0[i] + c1[i]) > 0 else 0.0
        for i in range(10)
    ]

    # Tương quan Pearson với biến mục tiêu & ma trận tương quan
    corr_cols = [c for c in _VIZ_NUM_COLS if c in df.columns] + ["returned"]
    corr_df = df[corr_cols].astype(float).corr().fillna(0.0)
    pearson_rows = []
    num_summary = []
    for col in _VIZ_NUM_COLS:
        if col not in df.columns:
            continue
        s = df[col].astype(float)
        r_val = float(corr_df.loc[col, "returned"]) if "returned" in corr_df.columns else 0.0
        if not np.isfinite(r_val):
            r_val = 0.0
        pearson_rows.append(
            {
                "key": col,
                "label": FEATURE_LABELS.get(col, col),
                "r": round(r_val, 3),
            }
        )
        num_summary.append(
            {
                "key": col,
                "label": FEATURE_LABELS.get(col, col),
                "mean": round(float(s.mean()), 3),
                "std": round(float(s.std(ddof=1)) if n_rows > 1 else 0.0, 3),
                "min": round(float(s.min()), 3),
                "q25": round(float(s.quantile(0.25)), 3),
                "median": round(float(s.median()), 3),
                "q75": round(float(s.quantile(0.75)), 3),
                "max": round(float(s.max()), 3),
                "r": round(r_val, 3),
            }
        )
    pearson_rows.sort(key=lambda item: abs(item["r"]), reverse=True)

    return {
        "dataset": dataset_key,
        "shoe_type": shoe_type,
        "payment_method": payment_method,
        "kpis": {
            "total": n_rows,
            "returned_count": ret_sum,
            "return_rate_pct": round(ret_rate, 1),
            "size_mismatch_pct": round(mismatch_pct, 1),
            "cod_pct": round(cod_pct, 1),
            "avg_price_vnd": avg_price,
        },
        "shoe_type_stats": shoe_stats,
        "groups": groups,
        "return_rate_hist": {
            "labels": hist_labels,
            "not_returned": [int(x) for x in c0],
            "returned": [int(x) for x in c1],
            "return_rate_pct": hist_rates,
        },
        "pearson_with_returned": pearson_rows,
        "correlation_matrix": {
            "keys": corr_cols,
            "labels": [_VIZ_SHORT_LABELS.get(c, c) for c in corr_cols],
            "matrix": [[round(float(v), 2) for v in row] for row in corr_df.to_numpy()],
        },
        "numeric_summary": num_summary,
    }


@app.route("/")
def index():
    return render_template("index.html", orders=DEFAULT_ORDERS, summary=_build_initial_summary())


@app.route("/download_sample")
def download_sample():
    fmt = (request.args.get("fmt") or "csv").strip().lower()
    if fmt == "xlsx" and SAMPLE_XLSX_PATH.exists():
        return send_file(SAMPLE_XLSX_PATH, as_attachment=True, download_name="sample_20_orders.xlsx")
    return send_file(SAMPLE_CSV_PATH, as_attachment=True, download_name="sample_20_orders.csv")


@app.route("/api/predict", methods=["POST"])
def api_predict():
    payload = request.get_json(force=True)
    model_name = str(payload.get("model_name") or PRIMARY_MODEL_NAME)
    if model_name not in CANDIDATE_MODELS:
        model_name = PRIMARY_MODEL_NAME

    if payload.get("threshold") is not None and not payload.get("use_model_threshold", False):
        threshold = float(payload["threshold"])
    else:
        threshold = _model_threshold(model_name)

    feat = _normalize_single_features(payload.get("features", {}))
    row_df = pd.DataFrame([feat], columns=MODEL_FEATURES)

    pipe = CANDIDATE_MODELS[model_name]
    prob = float(pipe.predict_proba(row_df)[0, 1])
    label = 1 if prob >= threshold else 0

    tier, tier_color, tier_bg, action = risk_level_and_action(prob, feat)
    warnings_dict = extract_order_warnings(feat)
    ood_info = detect_ood(feat, train_bounds=TRAIN_BOUNDS)

    # Giải thích SHAP cục bộ
    shap_res = explain_shap_local(pipe, model_name=model_name, row=row_df, background_df=_SHAP_BG_DF)
    df_s = shap_res["df"].head(7)
    is_prob_space = shap_res["unit"] != "log-odds"
    shap_factors = [
        {
            "label": str(r["Đặc trưng"]),
            "value": str(r["Giá trị đầu vào"]),
            "shap": round(float(r["SHAP"]) * (100.0 if is_prob_space else 1.0), 3),
            "display": str(r["Hiển thị"]),
            "direction": "up" if float(r["SHAP"]) > 0 else ("down" if float(r["SHAP"]) < 0 else "flat"),
        }
        for _, r in df_s.iterrows()
    ]

    # So sánh nhanh 3 mô hình giữ lại (CatBoost, XGBoost, Random Forest)
    model_compare = []
    for m_name in DEMO_MODEL_ORDER:
        if m_name not in CANDIDATE_MODELS:
            continue
        m_prob = float(CANDIDATE_MODELS[m_name].predict_proba(row_df)[0, 1])
        m_thr = _model_threshold(m_name)
        model_compare.append(
            {
                "name": m_name,
                "prob_pct": round(m_prob * 100.0, 1),
                "threshold": round(m_thr, 2),
                "label": 1 if m_prob >= m_thr else 0,
                "active": m_name == model_name,
            }
        )

    conclusion = (
        f"CÓ NGUY CƠ HOÀN ĐƠN (Ưu tiên: {tier})"
        if label == 1
        else f"AN TOÀN / XỬ LÝ BÌNH THƯỜNG (Ưu tiên: {tier})"
    )

    return jsonify(
        {
            "model_name": model_name,
            "probability": round(prob, 4),
            "probability_pct": round(prob * 100.0, 1),
            "threshold": round(threshold, 2),
            "label": label,
            "tier": tier,
            "tier_color": tier_color,
            "tier_bg": tier_bg,
            "conclusion": conclusion,
            "action": action,
            "risk_factors": warnings_dict["risk_factors"],
            "protective_factors": warnings_dict["protective_factors"],
            "ood": ood_info,
            "shap": {
                "method": shap_res["method"],
                "unit": shap_res["unit"],
                "abs_error": f"{shap_res['abs_error']:.2e}",
                "factors": shap_factors,
            },
            "model_compare": model_compare,
        }
    )


@app.route("/api/predict_batch", methods=["POST"])
@app.route("/api/predict_csv", methods=["POST"])
def api_predict_csv():
    model_name = str(request.form.get("model_name") or PRIMARY_MODEL_NAME)
    if model_name not in CANDIDATE_MODELS:
        model_name = PRIMARY_MODEL_NAME

    thr_raw = request.form.get("threshold")
    threshold = float(thr_raw) if thr_raw not in (None, "", "auto") else _model_threshold(model_name)
    quick_source = str(request.form.get("quick_source") or "sample_20")
    uploaded = request.files.get("file")

    try:
        if uploaded and uploaded.filename:
            raw_df = read_orders_file(uploaded)
            source_label = f"File tải lên: {uploaded.filename}"
        elif quick_source == "final_1000" and TEST_CSV_PATH.exists():
            raw_df = pd.read_csv(TEST_CSV_PATH)
            source_label = "1.000 đơn Final Holdout (test.csv)"
        elif quick_source == "legacy_20" and LEGACY_SAMPLE_PATH.exists():
            raw_df = pd.read_csv(LEGACY_SAMPLE_PATH)
            source_label = "20 đơn mẫu 9 cột (shoe-return-risk)"
        else:
            raw_df = pd.read_csv(SAMPLE_CSV_PATH)
            source_label = "20 đơn mẫu (sample_20_orders.csv)"

        df_in = prepare_uploaded_orders(raw_df)
        features, auto_notes = validate_orders_with_notes(df_in)

        pipe = CANDIDATE_MODELS[model_name]
        probs = pipe.predict_proba(features)[:, 1]
        is_ood_mask, ood_labels = detect_ood_batch(features, train_bounds=TRAIN_BOUNDS)

        results: list[dict[str, Any]] = []
        for idx in range(len(features)):
            row_f = features.iloc[idx].to_dict()
            p_val = float(probs[idx])
            lbl = 1 if p_val >= threshold else 0
            tier, _, _, action = risk_level_and_action(p_val, row_f)
            oid = (
                str(df_in.iloc[idx]["order_id"])
                if "order_id" in df_in.columns and pd.notna(df_in.iloc[idx]["order_id"])
                else f"DH{idx + 1:03d}"
            )
            results.append(
                {
                    "order_id": oid,
                    "shoe_type": str(row_f["shoe_type"]),
                    "ordered_size": int(row_f["ordered_size"]),
                    "usual_size": int(row_f["usual_size"]),
                    "size_diff": int(row_f["size_diff"]),
                    "payment_method": str(row_f["payment_method"]),
                    "payment_short": PAYMENT_SHORT.get(str(row_f["payment_method"]), str(row_f["payment_method"])),
                    "order_price": int(round(float(row_f["order_price"]))),
                    "order_price_fmt": format_vnd(float(row_f["order_price"])),
                    "probability_pct": round(p_val * 100.0, 1),
                    "label": lbl,
                    "tier": tier,
                    "is_ood": bool(is_ood_mask[idx]),
                    "ood_label": str(ood_labels[idx]),
                    "action": action,
                    "features": {k: (int(v) if isinstance(v, (np.integer, int)) else float(v) if isinstance(v, (np.floating, float)) else str(v)) for k, v in row_f.items()},
                }
            )

        results.sort(key=lambda r: r["probability_pct"], reverse=True)
        n_high = sum(1 for r in results if r["label"] == 1)
        n_ood = sum(1 for r in results if r["is_ood"])
        tier_counts = {"Cao": 0, "Trung bình": 0, "Thấp": 0}
        for r in results:
            tier_counts[r["tier"]] = tier_counts.get(r["tier"], 0) + 1

        return jsonify(
            {
                "ok": True,
                "source_label": source_label,
                "model_name": model_name,
                "threshold": round(threshold, 2),
                "total": len(results),
                "high_risk_count": n_high,
                "safe_count": len(results) - n_high,
                "ood_count": n_ood,
                "tier_counts": tier_counts,
                "notes": auto_notes,
                "results": results,
            }
        )
    except Exception as exc:
        return jsonify({"ok": False, "error": f"Dữ liệu đầu vào không hợp lệ: {exc}"}), 400


@app.route("/api/export_batch", methods=["POST"])
def api_export_batch():
    payload = request.get_json(force=True)
    fmt = str(payload.get("fmt") or "csv").lower()
    rows = payload.get("rows") or []
    if not rows:
        return jsonify({"ok": False, "error": "Không có dữ liệu để xuất."}), 400

    export_records = []
    for r in rows:
        f = r.get("features", {})
        export_records.append(
            {
                "Mã đơn": r.get("order_id", ""),
                "Loại giày": r.get("shoe_type", ""),
                "Size đặt": r.get("ordered_size", ""),
                "Size chuẩn": r.get("usual_size", ""),
                "Chênh lệch size": r.get("size_diff", ""),
                "Thanh toán": r.get("payment_short", ""),
                "Giá trị (VNĐ)": r.get("order_price", ""),
                "Tỷ lệ hoàn lịch sử": f.get("customer_return_rate", ""),
                "Xác suất hoàn (%)": r.get("probability_pct", ""),
                "Dự đoán (0/1)": r.get("label", ""),
                "Mức rủi ro": r.get("tier", ""),
                "Kiểm tra OOD": r.get("ood_label", ""),
                "Đề xuất xử lý": r.get("action", ""),
            }
        )
    df_out = pd.DataFrame(export_records)

    if fmt == "xlsx":
        xlsx_bytes = export_batch_excel(df_out)
        return send_file(
            io.BytesIO(xlsx_bytes),
            as_attachment=True,
            download_name="shoeguard_ket_qua_du_doan.xlsx",
            mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )

    csv_bytes = df_out.to_csv(index=False).encode("utf-8-sig")
    return send_file(
        io.BytesIO(csv_bytes),
        as_attachment=True,
        download_name="shoeguard_ket_qua_du_doan.csv",
        mimetype="text/csv",
    )


@app.route("/api/retrain", methods=["POST"])
def api_retrain():
    payload = request.get_json(force=True)
    lr = max(0.002, min(0.2, float(payload.get("lr", 0.02))))
    epochs = max(20, min(250, int(payload.get("epochs", 150))))
    l2 = max(0.0, min(0.05, float(payload.get("l2", 0.005))))

    res = train_numpy_mlp_sandbox(
        _X_TR_P,
        _Y_TR,
        _X_VA_P,
        _Y_VA,
        _X_TE_P,
        _Y_TE,
        lr=lr,
        epochs=epochs,
        batch_size=32,
        l2=l2,
        patience=25,
        seed=42,
    )
    return jsonify(
        {
            "ok": True,
            "lr": res["lr"],
            "epochs": res["epochs"],
            "best_epoch": res["best_epoch"],
            "epochs_ran": res["epochs_ran"],
            "train_losses": res["train_losses"],
            "val_losses": res["val_losses"],
            "grad_check": {
                "max_error": f"{float(res['grad_check']['max_error']):.2e}",
                "passed": bool(res["grad_check"]["passed"]),
            },
            "final_auc": round(float(res["final_test"]["roc_auc"]), 4),
            "final_f1": round(float(res["final_test"]["f1"]) * 100, 1),
        }
    )


@app.route("/api/simulate_roi", methods=["POST"])
def api_simulate_roi():
    payload = request.get_json(force=True)
    roi = simulate_business_roi(
        monthly_orders=float(payload.get("monthly_orders", 6000)),
        base_return_rate_pct=float(payload.get("base_return_rate_pct", 15.0)),
        assumed_reduction_pct=float(payload.get("assumed_reduction_pct", 46.0)),
        cost_per_return_vnd=float(payload.get("cost_per_return_vnd", 50000)),
        intervention_cost_per_alert_vnd=float(payload.get("intervention_cost_per_alert_vnd", 0.0)),
        alert_share_pct=float(payload.get("alert_share_pct", 28.6)),
    )
    roi["before_cost_fmt"] = format_vnd(roi["before_cost"])
    roi["after_cost_fmt"] = format_vnd(roi["after_cost"])
    roi["net_monthly_fmt"] = format_vnd(roi["net_monthly_savings"])
    roi["net_annual_fmt"] = format_vnd(roi["net_annual_savings"])
    roi["before_returns_fmt"] = format_vn_int(roi["before_returns"])
    roi["after_returns_fmt"] = format_vn_int(roi["after_returns"])
    return jsonify(roi)


@app.route("/api/viz_data")
def api_viz_data():
    dataset = (request.args.get("dataset") or "raw").strip().lower()
    shoe_type = (request.args.get("shoe_type") or "all").strip()
    payment_method = (request.args.get("payment_method") or "all").strip()
    return jsonify(_compute_viz_payload(dataset, shoe_type, payment_method))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8502))
    print(f"Đang khởi chạy Web Demo ShoeGuard (Flask) tại: http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
