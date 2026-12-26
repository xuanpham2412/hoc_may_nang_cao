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
TRAIN_CSV_PATH = DATA_DIR / "train.csv"
VAL_CSV_PATH = DATA_DIR / "validation.csv"
TEST_CSV_PATH = DATA_DIR / "test.csv"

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


def _build_model_comparison_rows() -> list[dict[str, Any]]:
    """Tạo bảng đối chiếu trên Final Holdout (n=1.000) cho 3 mô hình giữ lại: Random Forest, XGBoost & CatBoost."""
    rows: list[dict[str, Any]] = []
    models_dict = MODEL_METRICS.get("models", {})
    ordered_names = ["Random Forest", "XGBoost", "CatBoost"]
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
            "monthly_stats": eda.get("monthly_stats", []),
            "return_reasons": eda.get("return_reasons", {}).get("overall", []),
            "total_returned_raw": int(eda.get("return_reasons", {}).get("total_returned", pos_raw)),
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


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8502))
    print(f"Đang khởi chạy Web Demo ShoeGuard (Flask) tại: http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)
