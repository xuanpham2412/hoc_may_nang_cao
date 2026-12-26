"""Explainable AI (XAI) helpers: real SHAP (Tree/Linear/Kernel), RF Saabas (float32), and LR Log-Odds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit, logit
import shap

from core.business import format_feature_value, row_to_dict
from core.constants import FEATURE_LABELS, MODEL_FEATURES

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_CSV = ROOT_DIR / "data" / "train.csv"

_TRAIN_BG_CACHE: dict[str, Any] = {"mtime_ns": None, "df": None}


def _extract_pipeline_parts(pipe: Any) -> tuple[Any, Any]:
    """Extract (preprocessor, classifier) from an sklearn-compatible Pipeline."""
    if not hasattr(pipe, "named_steps"):
        return None, pipe
    steps = pipe.named_steps
    preprocessor = steps.get("prep") or steps.get("preprocessor")
    classifier = steps.get("model") or steps.get("classifier")
    if classifier is None and len(steps) >= 1:
        classifier = list(steps.values())[-1]
    if preprocessor is None and len(steps) >= 2:
        preprocessor = list(steps.values())[0]
    return preprocessor, classifier


def _raw_feature_key(transformed_name: str) -> str:
    """Map ColumnTransformer output feature names back to original feature keys."""
    raw_name = str(transformed_name).split("__", 1)[-1]
    if raw_name.startswith("shoe_type_"):
        return "shoe_type"
    if raw_name.startswith("payment_method_"):
        return "payment_method"
    return raw_name


def _to_row_dataframe(
    row: pd.DataFrame | pd.Series | Mapping[str, Any],
    preprocessor: Any,
) -> pd.DataFrame:
    """Normalize a single order row into a 1-row DataFrame ordered for the pipeline."""
    if isinstance(row, pd.DataFrame):
        row_df = row.iloc[[0]].copy()
    else:
        row_df = pd.DataFrame([row_to_dict(row)])
    expected_cols = list(getattr(preprocessor, "feature_names_in_", []))
    if expected_cols and all(col in row_df.columns for col in expected_cols):
        return row_df.loc[:, expected_cols]
    return row_df


def _target_feature_order(preprocessor: Any, row_dict: Mapping[str, Any]) -> list[str]:
    """Determine feature grouping order, preferring 13 MODEL_FEATURES when present."""
    if all(col in row_dict for col in MODEL_FEATURES):
        return list(MODEL_FEATURES)
    in_cols = list(getattr(preprocessor, "feature_names_in_", []))
    if in_cols:
        return [col for col in in_cols if col in row_dict] or in_cols
    return list(row_dict.keys())


def _load_default_train_df() -> pd.DataFrame | None:
    """Load and cache `data/train.csv` if available on disk."""
    if not DEFAULT_TRAIN_CSV.exists():
        return None
    mtime_ns = DEFAULT_TRAIN_CSV.stat().st_mtime_ns
    if _TRAIN_BG_CACHE["mtime_ns"] != mtime_ns or _TRAIN_BG_CACHE["df"] is None:
        _TRAIN_BG_CACHE["df"] = pd.read_csv(DEFAULT_TRAIN_CSV)
        _TRAIN_BG_CACHE["mtime_ns"] = mtime_ns
    return _TRAIN_BG_CACHE["df"]


def _synthetic_transformed_background(
    preprocessor: Any,
    X_row: np.ndarray,
    n_samples: int = 60,
    random_state: int = 42,
) -> np.ndarray:
    """Create a deterministic fallback background matrix matching preprocessor shape."""
    rng = np.random.default_rng(random_state)
    feature_names = list(preprocessor.get_feature_names_out())
    n_cols = len(feature_names)
    bg = np.zeros((n_samples, n_cols), dtype=float)

    cat_groups: dict[str, list[int]] = {}
    num_indices: list[int] = []
    for idx, name in enumerate(feature_names):
        if name.startswith("cat__") or "__shoe_type_" in name or "__payment_method_" in name:
            parent = _raw_feature_key(name)
            cat_groups.setdefault(parent, []).append(idx)
        else:
            num_indices.append(idx)

    for indices in cat_groups.values():
        chosen = rng.choice(indices, size=n_samples)
        bg[np.arange(n_samples), chosen] = 1.0

    if num_indices:
        bg[:, num_indices] = rng.normal(loc=0.0, scale=0.75, size=(n_samples, len(num_indices)))

    if X_row.shape[1] == n_cols:
        bg[0] = X_row[0]
    return bg


def _get_background_transformed(
    preprocessor: Any,
    background_df: pd.DataFrame | None,
    X_row: np.ndarray,
    max_samples: int = 200,
    random_state: int = 42,
) -> np.ndarray:
    """Transform a background DataFrame (or `data/train.csv` / fallback) for SHAP explainers."""
    expected_cols = list(getattr(preprocessor, "feature_names_in_", MODEL_FEATURES))
    source_df = background_df if (background_df is not None and not background_df.empty) else _load_default_train_df()

    if source_df is not None and all(col in source_df.columns for col in expected_cols):
        bg_subset = source_df.loc[:, expected_cols]
        if len(bg_subset) > max_samples:
            bg_subset = bg_subset.sample(n=max_samples, random_state=random_state)
        transformed = preprocessor.transform(bg_subset)
        if hasattr(transformed, "toarray"):
            transformed = transformed.toarray()
        return np.asarray(transformed, dtype=float)

    return _synthetic_transformed_background(
        preprocessor,
        X_row,
        n_samples=min(60, max_samples),
        random_state=random_state,
    )


def _summarize_background(X_bg: np.ndarray, k: int = 20) -> Any:
    """Create compact k-means background summary cleanly even on small or low-rank arrays."""
    unique_rows = np.unique(X_bg, axis=0)
    effective_k = min(k, len(unique_rows))
    if effective_k <= 1:
        return X_bg[:1]
    if len(unique_rows) <= k:
        return unique_rows
    try:
        return shap.kmeans(X_bg, effective_k)
    except Exception:
        return unique_rows[:effective_k]


def _unwrap_shap_outputs(
    shap_values: Any,
    expected_value: Any,
    class_idx: int = 1,
) -> tuple[np.ndarray, float]:
    """Extract 2D `(n_samples, n_features)` SHAP array and scalar base value for class 1."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[class_idx if len(shap_values) > class_idx else 0], dtype=float)
    else:
        arr = np.asarray(shap_values, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, class_idx if arr.shape[2] > class_idx else 0]
        elif arr.ndim == 1:
            arr = arr.reshape(1, -1)

    ev_arr = np.ravel(np.asarray(expected_value, dtype=float))
    base_val = float(ev_arr[class_idx] if len(ev_arr) > class_idx else ev_arr[0])
    return arr, base_val


def _is_tree_model(classifier: Any, model_name: str) -> bool:
    cls_name = type(classifier).__name__.lower()
    cls_mod = type(classifier).__module__.lower()
    name_low = (model_name or "").lower()
    return (
        any(tok in cls_mod for tok in ("xgboost", "lightgbm", "catboost"))
        or any(tok in cls_name for tok in ("forest", "tree", "xgb", "lgbm", "catboost"))
        or any(tok in name_low for tok in ("xgboost", "lightgbm", "catboost", "random forest"))
        or hasattr(classifier, "estimators_")
        or hasattr(classifier, "get_booster")
    )


def _is_linear_model(classifier: Any, model_name: str) -> bool:
    cls_name = type(classifier).__name__.lower()
    name_low = (model_name or "").lower()
    return (
        "logistic" in cls_name
        or "logistic" in name_low
        or (hasattr(classifier, "coef_") and not hasattr(classifier, "estimators_"))
    )


def _is_mlp_model(classifier: Any, model_name: str) -> bool:
    cls_name = type(classifier).__name__.lower()
    name_low = (model_name or "").lower()
    return "mlp" in cls_name or "mlp" in name_low or hasattr(classifier, "coefs_")


def _raw_margin_output(classifier: Any, X_row: np.ndarray, pred_prob: float) -> float:
    """Compute true raw log-odds margin for additive verification when available."""
    cls_mod = type(classifier).__module__.lower()
    try:
        if "xgboost" in cls_mod:
            return float(np.ravel(classifier.predict(X_row, output_margin=True))[0])
        if "lightgbm" in cls_mod:
            return float(np.ravel(classifier.predict(X_row, raw_score=True))[0])
        if "catboost" in cls_mod:
            return float(np.ravel(classifier.predict(X_row, prediction_type="RawFormulaVal"))[0])
        if hasattr(classifier, "decision_function"):
            return float(np.ravel(classifier.decision_function(X_row))[0])
    except Exception:
        pass
    clipped = float(np.clip(pred_prob, 1e-15, 1.0 - 1e-15))
    return float(logit(clipped))


def _patch_xgb_booster_for_shap(classifier: Any) -> Any | None:
    """Attempt to fix bracketed `base_score` in XGBoost JSON config on a cloned booster."""
    if not hasattr(classifier, "get_booster"):
        return None
    try:
        import xgboost as xgb

        booster = classifier.get_booster()
        raw_json = booster.save_raw(raw_format="json")
        cfg = json.loads(raw_json.decode("utf-8"))
        learner_param = cfg.get("learner", {}).get("learner_model_param", {})
        base_score = learner_param.get("base_score")
        if isinstance(base_score, str) and base_score.startswith("[") and base_score.endswith("]"):
            learner_param["base_score"] = base_score.strip("[]").split(",")[0].strip()
            patched_bytes = json.dumps(cfg).encode("utf-8")
            return xgb.Booster(model_file=bytearray(patched_bytes))
    except Exception:
        return None
    return None


def _run_tree_shap(
    classifier: Any,
    X_eval: np.ndarray,
    X_bg_provider: Any,
    pred_prob_first: float,
) -> tuple[np.ndarray, float, str, str, float]:
    """Run TreeExplainer with XGBoost 3.x / LightGBM / CatBoost / RF compatibility fallbacks."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="LightGBM binary classifier with TreeExplainer shap values output has changed*",
            category=UserWarning,
        )
        explainer = None
        last_exc: Exception | None = None
        try:
            explainer = shap.TreeExplainer(classifier)
            raw_sv = explainer.shap_values(X_eval)
            ev = explainer.expected_value
        except Exception as exc:
            last_exc = exc
            explainer = None
            if hasattr(classifier, "get_booster"):
                for candidate_booster in (
                    lambda: classifier.get_booster(),
                    lambda: _patch_xgb_booster_for_shap(classifier),
                ):
                    try:
                        b = candidate_booster()
                        if b is not None:
                            explainer = shap.TreeExplainer(b)
                            raw_sv = explainer.shap_values(X_eval)
                            ev = explainer.expected_value
                            last_exc = None
                            break
                    except Exception as inner_exc:
                        last_exc = inner_exc

        if last_exc is None and explainer is not None:
            sv_2d, base_val = _unwrap_shap_outputs(raw_sv, ev, class_idx=1)
            row_sum = float(base_val + np.sum(sv_2d[0]))
            err_prob = abs(row_sum - pred_prob_first)
            err_logit = abs(float(expit(np.clip(row_sum, -50.0, 50.0))) - pred_prob_first)
            is_prob_space = (
                (isinstance(raw_sv, list) or np.asarray(raw_sv).ndim == 3)
                and err_prob <= err_logit
                and err_prob < 1e-2
            )
            if is_prob_space:
                return sv_2d, base_val, "SHAP TreeExplainer", "xác suất (điểm %)", pred_prob_first
            expected_margin = _raw_margin_output(classifier, X_eval[:1], pred_prob_first)
            return sv_2d, base_val, "SHAP TreeExplainer", "log-odds", expected_margin

    # Safe probability-space fallback if TreeExplainer fails on an exotic wrapper
    X_bg = X_bg_provider()
    bg_summary = _summarize_background(X_bg, k=20)
    bg_array = np.asarray(getattr(bg_summary, "data", bg_summary), dtype=float)
    masker = shap.maskers.Independent(bg_array)
    fn = lambda arr: classifier.predict_proba(np.asarray(arr, dtype=float))[:, 1]
    exp_ind = shap.Explainer(fn, masker)
    explanation = exp_ind(X_eval)
    sv_2d = np.asarray(explanation.values, dtype=float)
    base_val = float(np.ravel(explanation.base_values)[0])
    return sv_2d, base_val, "SHAP Independent Explainer", "xác suất (điểm %)", pred_prob_first


def _group_shap_matrix(
    sv_2d: np.ndarray,
    feature_names: list[str],
    target_features: list[str],
) -> tuple[np.ndarray, list[str]]:
    """Sum one-hot SHAP columns per sample back to original feature groups."""
    col_map = {col: idx for idx, col in enumerate(target_features)}
    ordered_keys = list(target_features)
    for feat_name in feature_names:
        raw_key = _raw_feature_key(feat_name)
        if raw_key not in col_map:
            col_map[raw_key] = len(ordered_keys)
            ordered_keys.append(raw_key)

    grouped = np.zeros((sv_2d.shape[0], len(ordered_keys)), dtype=float)
    for j, feat_name in enumerate(feature_names):
        raw_key = _raw_feature_key(feat_name)
        grouped[:, col_map[raw_key]] += sv_2d[:, j]
    return grouped, ordered_keys


def explain_shap_local(
    pipe: Any,
    model_name: str,
    row: pd.DataFrame | pd.Series | Mapping[str, Any],
    background_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Compute real local SHAP attributions grouped over the 13 MODEL_FEATURES."""
    preprocessor, classifier = _extract_pipeline_parts(pipe)
    if preprocessor is None or classifier is None:
        raise ValueError("Pipeline cần có bước tiền xử lý ('prep') và mô hình ('model').")

    row_df = _to_row_dataframe(row, preprocessor)
    row_dict = row_to_dict(row_df)
    pred_prob = float(pipe.predict_proba(row_df)[0, 1])

    transformed = preprocessor.transform(row_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    X_row = np.asarray(transformed, dtype=float)
    feature_names = list(preprocessor.get_feature_names_out())
    target_features = _target_feature_order(preprocessor, row_dict)

    bg_holder: list[np.ndarray] = []

    def _get_bg() -> np.ndarray:
        if not bg_holder:
            bg_holder.append(
                _get_background_transformed(preprocessor, background_df, X_row, max_samples=200)
            )
        return bg_holder[0]

    if _is_linear_model(classifier, model_name):
        X_bg = _get_bg()
        method = "SHAP LinearExplainer"
        unit = "log-odds"
        expected_output = _raw_margin_output(classifier, X_row, pred_prob)
        try:
            explainer = shap.LinearExplainer(classifier, X_bg)
            raw_sv = explainer.shap_values(X_row)
            sv_2d, base_val = _unwrap_shap_outputs(raw_sv, explainer.expected_value, class_idx=1)
        except Exception:
            coef = np.asarray(classifier.coef_[0], dtype=float)
            mean_bg = np.mean(X_bg, axis=0)
            sv_2d = ((X_row[0] - mean_bg) * coef).reshape(1, -1)
            base_val = float(classifier.intercept_[0] + np.dot(coef, mean_bg))
    elif _is_tree_model(classifier, model_name):
        sv_2d, base_val, method, unit, expected_output = _run_tree_shap(
            classifier, X_row, _get_bg, pred_prob
        )
    else:
        X_bg = _get_bg()
        bg_summary = _summarize_background(X_bg, k=20)
        method = "SHAP KernelExplainer"
        unit = "xác suất (điểm %)"
        expected_output = pred_prob
        explainer = shap.KernelExplainer(
            lambda arr: classifier.predict_proba(np.asarray(arr, dtype=float))[:, 1],
            bg_summary,
        )
        raw_sv = explainer.shap_values(X_row, nsamples=100, silent=True)
        sv_2d, base_val = _unwrap_shap_outputs(raw_sv, explainer.expected_value, class_idx=1)

    grouped_matrix, ordered_keys = _group_shap_matrix(sv_2d, feature_names, target_features)
    grouped_vals = grouped_matrix[0]

    records: list[dict[str, Any]] = []
    for key, val in zip(ordered_keys, grouped_vals):
        val_f = float(val)
        if unit == "log-odds":
            display_val = f"{val_f:+.4f}"
        else:
            display_val = f"{val_f * 100.0:+.2f} điểm %"
        direction = (
            "Tăng rủi ro"
            if val_f > 1e-6
            else ("Giảm rủi ro" if val_f < -1e-6 else "Trung tính")
        )
        records.append(
            {
                "feature_key": key,
                "Đặc trưng": FEATURE_LABELS.get(key, key),
                "Giá trị đầu vào": format_feature_value(key, row_dict.get(key)),
                "SHAP": val_f,
                "Hiển thị": display_val,
                "Hướng tác động": direction,
            }
        )

    records.sort(key=lambda item: abs(item["SHAP"]), reverse=True)
    df_grouped = pd.DataFrame(records)
    sum_shap = float(df_grouped["SHAP"].sum()) if not df_grouped.empty else 0.0
    abs_error = float(abs((base_val + sum_shap) - expected_output))

    return {
        "model_name": model_name,
        "method": method,
        "unit": unit,
        "base_value": float(base_val),
        "output_value": float(expected_output),
        "pred_prob": pred_prob,
        "sum_shap": sum_shap,
        "abs_error": abs_error,
        "df": df_grouped,
    }


def explain_shap_global(
    pipe: Any,
    model_name: str,
    background_df: pd.DataFrame | None = None,
    max_samples: int = 200,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute global mean(|SHAP|) feature importance grouped over MODEL_FEATURES."""
    preprocessor, classifier = _extract_pipeline_parts(pipe)
    if preprocessor is None or classifier is None:
        raise ValueError("Pipeline cần có bước tiền xử lý ('prep') và mô hình ('model').")

    expected_cols = list(getattr(preprocessor, "feature_names_in_", MODEL_FEATURES))
    source_df = background_df if (background_df is not None and not background_df.empty) else _load_default_train_df()
    if source_df is None or not all(col in source_df.columns for col in expected_cols):
        raise ValueError("Cần `background_df` (hoặc `data/train.csv`) đủ cột để tính Global SHAP.")

    eval_limit = min(50, max_samples) if _is_mlp_model(classifier, model_name) else max_samples
    sample_df = source_df.loc[:, expected_cols]
    if len(sample_df) > eval_limit:
        sample_df = sample_df.sample(n=eval_limit, random_state=random_state)

    transformed = preprocessor.transform(sample_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    X_eval = np.asarray(transformed, dtype=float)
    feature_names = list(preprocessor.get_feature_names_out())
    target_features = (
        list(MODEL_FEATURES)
        if all(col in expected_cols for col in MODEL_FEATURES)
        else expected_cols
    )

    if _is_linear_model(classifier, model_name):
        X_bg = _get_background_transformed(preprocessor, source_df, X_eval[:1], max_samples=200)
        explainer = shap.LinearExplainer(classifier, X_bg)
        raw_sv = explainer.shap_values(X_eval)
        sv_2d, _ = _unwrap_shap_outputs(raw_sv, explainer.expected_value, class_idx=1)
        method = "SHAP LinearExplainer"
        unit = "log-odds"
    elif _is_tree_model(classifier, model_name):
        p_first = float(classifier.predict_proba(X_eval[:1])[0, 1])
        sv_2d, _, method, unit, _ = _run_tree_shap(
            classifier,
            X_eval,
            lambda: _get_background_transformed(preprocessor, source_df, X_eval[:1], max_samples=200),
            p_first,
        )
    else:
        X_bg = _get_background_transformed(preprocessor, source_df, X_eval[:1], max_samples=200)
        bg_summary = _summarize_background(X_bg, k=15)
        explainer = shap.KernelExplainer(
            lambda arr: classifier.predict_proba(np.asarray(arr, dtype=float))[:, 1],
            bg_summary,
        )
        raw_sv = explainer.shap_values(X_eval, nsamples=60, silent=True)
        sv_2d, _ = _unwrap_shap_outputs(raw_sv, explainer.expected_value, class_idx=1)
        method = "SHAP KernelExplainer"
        unit = "xác suất (điểm %)"

    grouped_matrix, ordered_keys = _group_shap_matrix(sv_2d, feature_names, target_features)
    mean_abs = np.mean(np.abs(grouped_matrix), axis=0)
    total_importance = float(np.sum(mean_abs))

    records = []
    for key, val in zip(ordered_keys, mean_abs):
        share = (float(val) / total_importance * 100.0) if total_importance > 0 else 0.0
        records.append(
            {
                "feature_key": key,
                "Đặc trưng": FEATURE_LABELS.get(key, key),
                "Mean |SHAP|": float(val),
                "Tỷ trọng (%)": round(share, 2),
            }
        )
    records.sort(key=lambda item: item["Mean |SHAP|"], reverse=True)

    return {
        "model_name": model_name,
        "method": method,
        "unit": unit,
        "n_samples": int(len(sample_df)),
        "df": pd.DataFrame(records),
    }


def explain_rf_saabas(
    model: Any,
    row: pd.DataFrame | pd.Series | Mapping[str, Any],
) -> dict[str, Any] | None:
    """Decompose Random Forest probability via Saabas Tree-Path Decomposition using float32 precision."""
    preprocessor, classifier = _extract_pipeline_parts(model)
    if classifier is None or preprocessor is None or not hasattr(classifier, "estimators_"):
        return None

    row_df = _to_row_dataframe(row, preprocessor)
    transformed = preprocessor.transform(row_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    # Match scikit-learn's internal float32 split-threshold comparisons exactly.
    x_vec = np.asarray(transformed[0], dtype=np.float32)
    feature_names = list(preprocessor.get_feature_names_out())

    n_trees = len(classifier.estimators_)
    p_root_sum = 0.0
    contrib_transformed = np.zeros(len(feature_names), dtype=float)

    for est in classifier.estimators_:
        tree = est.tree_
        node = 0
        root_vals = tree.value[0, 0]
        p_cur = float(root_vals[1] / root_vals.sum())
        p_root_sum += p_cur

        while tree.children_left[node] != -1:
            feat_idx = int(tree.feature[node])
            if x_vec[feat_idx] <= tree.threshold[node]:
                next_node = int(tree.children_left[node])
            else:
                next_node = int(tree.children_right[node])
            next_vals = tree.value[next_node, 0]
            p_next = float(next_vals[1] / next_vals.sum())
            contrib_transformed[feat_idx] += p_next - p_cur
            p_cur = p_next
            node = next_node

    p_root = p_root_sum / n_trees
    contrib_transformed /= n_trees

    row_dict = row_to_dict(row_df)
    target_features = _target_feature_order(preprocessor, row_dict)
    grouped = {col: 0.0 for col in target_features}
    for feat_name, c_val in zip(feature_names, contrib_transformed):
        raw_key = _raw_feature_key(feat_name)
        grouped[raw_key] = grouped.get(raw_key, 0.0) + float(c_val)

    records = []
    for key, val in grouped.items():
        records.append(
            {
                "feature_key": key,
                "Đặc trưng": FEATURE_LABELS.get(key, key),
                "Giá trị đầu vào": format_feature_value(key, row_dict.get(key)),
                "Đóng góp": float(val),
                "Đóng góp (điểm %)": round(float(val) * 100.0, 2),
                "Hướng tác động": (
                    "Tăng rủi ro"
                    if val > 1e-6
                    else ("Giảm rủi ro" if val < -1e-6 else "Trung tính")
                ),
            }
        )

    records.sort(key=lambda item: abs(item["Đóng góp"]), reverse=True)
    df_grouped = pd.DataFrame(records)
    pred_prob = float(model.predict_proba(row_df)[0, 1])
    sum_contrib = float(df_grouped["Đóng góp"].sum())
    abs_err = float(abs((p_root + sum_contrib) - pred_prob))

    return {
        "p_root": float(p_root),
        "p_pred": pred_prob,
        "sum_contrib": sum_contrib,
        "abs_error": abs_err,
        "df": df_grouped,
    }


def explain_lr_log_odds(
    lr_model: Any,
    row: pd.DataFrame | pd.Series | Mapping[str, Any],
) -> dict[str, Any] | None:
    """Compute exact linear log-odds contributions `w_j * x'_j` grouped over raw features."""
    preprocessor, classifier = _extract_pipeline_parts(lr_model)
    if classifier is None or preprocessor is None or not hasattr(classifier, "coef_"):
        return None

    row_df = _to_row_dataframe(row, preprocessor)
    transformed = preprocessor.transform(row_df)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    x_vec = np.asarray(transformed[0], dtype=float)
    contributions = x_vec * np.asarray(classifier.coef_[0], dtype=float)
    names = list(preprocessor.get_feature_names_out())

    row_dict = row_to_dict(row_df)
    target_features = _target_feature_order(preprocessor, row_dict)
    grouped = {col: 0.0 for col in target_features}
    for name, c_val in zip(names, contributions):
        raw_key = _raw_feature_key(name)
        grouped[raw_key] = grouped.get(raw_key, 0.0) + float(c_val)

    records = []
    for key, val in grouped.items():
        records.append(
            {
                "feature_key": key,
                "Đặc trưng": FEATURE_LABELS.get(key, key),
                "Giá trị đầu vào": format_feature_value(key, row_dict.get(key)),
                "Đóng góp Log-Odds": round(float(val), 4),
                "Hướng tác động": (
                    "Tăng log-odds"
                    if val > 1e-5
                    else ("Giảm log-odds" if val < -1e-5 else "Trung tính")
                ),
            }
        )
    records.sort(key=lambda item: abs(item["Đóng góp Log-Odds"]), reverse=True)
    intercept = float(classifier.intercept_[0])
    logit_z = float(intercept + contributions.sum())
    prob = float(lr_model.predict_proba(row_df)[0, 1])

    return {
        "intercept": intercept,
        "logit_z": logit_z,
        "prob": prob,
        "df": pd.DataFrame(records),
    }


def explain_prediction(
    model: Any,
    row: pd.DataFrame | pd.Series | Mapping[str, Any],
    model_name: str = "Model",
    background_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return concise local SHAP explanation table for any supported ShoeGuard pipeline."""
    res = explain_shap_local(model, model_name=model_name, row=row, background_df=background_df)
    df = res["df"]
    if df.empty:
        return df
    return df.loc[:, ["Đặc trưng", "Giá trị đầu vào", "Hướng tác động", "Hiển thị"]].head(13)
