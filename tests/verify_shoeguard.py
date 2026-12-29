"""Comprehensive end-to-end verification suite for ShoeGuard v2.

Run from the `demo/` directory:
    .\\.venv\\Scripts\\python.exe tests\\verify_shoeguard.py
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import py_compile
import re
import sys
import unittest
import warnings

import joblib
import numpy as np
import openpyxl
import pandas as pd
from scipy.special import expit

DEMO_ROOT = Path(__file__).resolve().parent.parent
if str(DEMO_ROOT) not in sys.path:
    sys.path.insert(0, str(DEMO_ROOT))

from core.business import (  # noqa: E402
    detect_ood,
    detect_ood_batch,
    export_batch_excel,
    prepare_uploaded_orders,
    read_orders_file,
    simulate_business_roi,
    validate_orders_with_notes,
)
from core.constants import (  # noqa: E402
    METADATA_COLS,
    MODEL_CANDIDATE_ORDER,
    MODEL_FEATURES,
    NUM_COLS,
    PRESET_CONFIGS,
    TARGET_COL,
)
from core.explainability import (  # noqa: E402
    explain_lr_log_odds,
    explain_rf_saabas,
    explain_shap_global,
    explain_shap_local,
)
from core.models import evaluate_predictions  # noqa: E402


DATA_DIR = DEMO_ROOT / "data"
MODELS_DIR = DEMO_ROOT / "models"


class TestStaticAndDeploymentChecks(unittest.TestCase):
    """1. Syntax, static cleanliness, and deployment artifact verification."""

    def test_py_compile_all_sources(self) -> None:
        targets = [
            DEMO_ROOT / "app.py",
            DEMO_ROOT / "train_model.py",
            DEMO_ROOT / "run_revision_experiments.py",
            *sorted((DEMO_ROOT / "core").glob("*.py")),
        ]
        self.assertGreaterEqual(len(targets), 9)
        for path in targets:
            self.assertTrue(path.exists(), f"Missing source file: {path}")
            py_compile.compile(str(path), doraise=True)

    def test_zero_external_cdn_in_web_assets(self) -> None:
        web_files = [
            DEMO_ROOT / "app.py",
            DEMO_ROOT / "templates" / "index.html",
            DEMO_ROOT / "static" / "style.css",
            DEMO_ROOT / "static" / "main.js",
        ]
        url_pattern = re.compile(r"https?://(?!127\.0\.0\.1|localhost)", re.IGNORECASE)
        for path in web_files:
            self.assertTrue(path.exists(), f"Missing web file: {path}")
            content = path.read_text(encoding="utf-8")
            self.assertIsNone(
                url_pattern.search(content),
                f"External http(s) URL / CDN reference found in {path}",
            )

    def test_run_demo_bat_requirements_and_readme(self) -> None:
        bat_path = DEMO_ROOT / "run_demo.bat"
        req_path = DEMO_ROOT / "requirements.txt"
        readme_path = DEMO_ROOT / "README.md"

        self.assertTrue(bat_path.exists())
        self.assertTrue(req_path.exists())
        self.assertTrue(readme_path.exists())

        bat_text = bat_path.read_text(encoding="utf-8")
        self.assertIn(r".venv\Scripts\python.exe", bat_text)
        self.assertIn("app.py", bat_text)
        self.assertIn("8502", bat_text)

        required_artifacts = [
            "best_return_risk_model.joblib",
            "candidate_models.joblib",
            "model_metrics.json",
            "verification.json",
            "revision_results.json",
        ]
        for artifact_name in required_artifacts:
            self.assertIn(artifact_name, bat_text)
            self.assertTrue((MODELS_DIR / artifact_name).exists(), f"Missing {artifact_name}")

        pkg_to_module = {
            "flask": "flask",
            "pandas": "pandas",
            "numpy": "numpy",
            "scikit-learn": "sklearn",
            "scipy": "scipy",
            "joblib": "joblib",
            "threadpoolctl": "threadpoolctl",
            "matplotlib": "matplotlib",
            "xgboost": "xgboost",
            "lightgbm": "lightgbm",
            "catboost": "catboost",
            "shap": "shap",
            "openpyxl": "openpyxl",
            "optuna": "optuna",
            "imbalanced-learn": "imblearn",
            "python-docx": "docx",
        }
        req_lines = [
            line.strip()
            for line in req_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        self.assertEqual(len(req_lines), len(pkg_to_module))
        for line in req_lines:
            pkg_name = line.split("==", 1)[0].strip()
            self.assertIn(pkg_name, pkg_to_module, f"Unexpected package in requirements.txt: {line}")
            __import__(pkg_to_module[pkg_name])

        readme_text = readme_path.read_text(encoding="utf-8")
        for ref in ("run_demo.bat", "requirements.txt", "train_model.py", "run_revision_experiments.py", "app.py"):
            self.assertIn(ref, readme_text)

    def test_import_app_module_cleanly(self) -> None:
        import importlib

        app_mod = importlib.import_module("app")
        self.assertTrue(hasattr(app_mod, "app"))
        self.assertTrue(hasattr(app_mod.app, "test_client"))


class TestArtifactsAndAntiLeakage(unittest.TestCase):
    """2. Saved models, metrics, splits, scaler provenance, and anti-leakage checks."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.verification = json.loads((MODELS_DIR / "verification.json").read_text(encoding="utf-8"))
        cls.metrics = json.loads((MODELS_DIR / "model_metrics.json").read_text(encoding="utf-8"))
        cls.revision = json.loads((MODELS_DIR / "revision_results.json").read_text(encoding="utf-8"))
        cls.best_model = joblib.load(MODELS_DIR / "best_return_risk_model.joblib")
        cls.candidates = joblib.load(MODELS_DIR / "candidate_models.joblib")
        cls.raw_df = pd.read_csv(DATA_DIR / "raw" / "shoe_orders.csv")
        cls.train_df = pd.read_csv(DATA_DIR / "train.csv")
        cls.val_df = pd.read_csv(DATA_DIR / "validation.csv")
        cls.expl_df = pd.read_csv(DATA_DIR / "exploratory_test.csv")
        cls.test_df = pd.read_csv(DATA_DIR / "test.csv")

    def test_verification_json_passes_all_8_checks(self) -> None:
        expected = {
            "split_index_overlap": False,
            "all_rows_partitioned": True,
            "metadata_excluded_from_features": True,
            "train_only_scaler_verified": True,
            "serialization_predictions_equal": True,
            "unknown_category_prediction_finite": True,
            "independent_final_features_disjoint": True,
            "deterministic_retraining_metrics_equal_within_1e_minus12": True,
        }
        for key, exp_val in expected.items():
            self.assertIs(self.verification.get(key), exp_val, f"Check {key} failed: {self.verification.get(key)}")

    def test_selected_model_matches_best_joblib_and_metrics(self) -> None:
        selected_name = self.metrics["model"]
        self.assertEqual(selected_name, self.verification["selected_model"])
        self.assertEqual(set(self.candidates.keys()), set(MODEL_CANDIDATE_ORDER))
        self.assertEqual(set(self.metrics["models"].keys()), set(MODEL_CANDIDATE_ORDER))

        best_by_val_auc = max(
            MODEL_CANDIDATE_ORDER,
            key=lambda m: self.metrics["models"][m]["validation"]["roc_auc"],
        )
        self.assertEqual(selected_name, best_by_val_auc)

        X_test = self.test_df[MODEL_FEATURES]
        y_test = self.test_df[TARGET_COL].to_numpy(dtype=int)
        p_best = self.best_model.predict_proba(X_test)[:, 1]
        p_cand = self.candidates[selected_name].predict_proba(X_test)[:, 1]
        np.testing.assert_allclose(p_best, p_cand, rtol=0.0, atol=1e-12)

        thr = float(self.metrics["classification_threshold"])
        self.assertEqual(thr, float(self.metrics["models"][selected_name]["threshold"]))
        ev = evaluate_predictions(y_test, p_best, threshold=thr)
        self.assertEqual(ev["confusion_matrix"], self.verification["test_metrics"]["confusion_matrix"])
        self.assertAlmostEqual(ev["roc_auc"], self.metrics["roc_auc"], places=12)
        self.assertAlmostEqual(ev["average_precision"], self.metrics["average_precision"], places=12)
        self.assertAlmostEqual(ev["f1"], self.metrics["f1"], places=12)

    def test_no_leakage_columns_in_features_or_pipelines(self) -> None:
        forbidden = {"order_id", "order_month", "return_reason", "returned"}
        self.assertEqual(self.metrics["feature_columns"], MODEL_FEATURES)
        self.assertEqual(len(MODEL_FEATURES), 13)
        self.assertTrue(forbidden.isdisjoint(self.metrics["feature_columns"]))
        self.assertEqual(set(self.metrics["excluded_metadata_columns"]), set(METADATA_COLS))

        all_pipes = [("best_return_risk_model", self.best_model), *self.candidates.items()]
        for name, pipe in all_pipes:
            feats_in = list(pipe.feature_names_in_)
            self.assertEqual(feats_in, MODEL_FEATURES, f"{name} feature_names_in_ mismatch")
            self.assertTrue(
                forbidden.isdisjoint(feats_in),
                f"Leakage column found in {name}.feature_names_in_: {set(feats_in) & forbidden}",
            )
            prep = pipe.named_steps["prep"]
            self.assertEqual(list(prep.feature_names_in_), MODEL_FEATURES)
            out_names = [str(n) for n in prep.get_feature_names_out()]
            for bad in forbidden:
                self.assertFalse(
                    any(bad in out_name for out_name in out_names),
                    f"Leakage column `{bad}` leaked into transformed features of {name}: {out_names}",
                )

    def test_splits_disjoint_train_only_scaler_and_unknown_category(self) -> None:
        self.assertEqual(len(self.raw_df), 3000)
        self.assertEqual(len(self.train_df), 1800)
        self.assertEqual(len(self.val_df), 600)
        self.assertEqual(len(self.expl_df), 600)
        self.assertEqual(len(self.test_df), 1000)

        tr_ids = set(self.train_df["order_id"])
        va_ids = set(self.val_df["order_id"])
        ex_ids = set(self.expl_df["order_id"])
        raw_ids = set(self.raw_df["order_id"])
        te_ids = set(self.test_df["order_id"])

        self.assertTrue(tr_ids.isdisjoint(va_ids))
        self.assertTrue(tr_ids.isdisjoint(ex_ids))
        self.assertTrue(va_ids.isdisjoint(ex_ids))
        self.assertEqual(tr_ids | va_ids | ex_ids, raw_ids)
        self.assertTrue(te_ids.isdisjoint(raw_ids))

        raw_tuples = set(map(tuple, self.raw_df[MODEL_FEATURES].to_numpy()))
        test_tuples = set(map(tuple, self.test_df[MODEL_FEATURES].to_numpy()))
        self.assertTrue(test_tuples.isdisjoint(raw_tuples))

        train_means = self.train_df[NUM_COLS].mean().to_numpy()
        for name, pipe in [("best_return_risk_model", self.best_model), *self.candidates.items()]:
            scaler = pipe.named_steps["prep"].named_transformers_["num"]
            np.testing.assert_allclose(
                scaler.mean_,
                train_means,
                rtol=0.0,
                atol=1e-12,
                err_msg=f"{name} StandardScaler was not fit exclusively on train.csv",
            )

        probe = self.test_df[MODEL_FEATURES].iloc[:2].copy()
        probe.loc[:, "shoe_type"] = "UnknownSneakerBrand"
        probe.loc[:, "payment_method"] = "Crypto"
        for name, pipe in self.candidates.items():
            probs = pipe.predict_proba(probe)[:, 1]
            self.assertTrue(np.all(np.isfinite(probs)), f"{name} returned non-finite for unknown category")
            self.assertTrue(np.all((probs >= 0.0) & (probs <= 1.0)), f"{name} probability out of [0, 1]")

    def test_revision_results_integrity(self) -> None:
        required_keys = {
            "eda",
            "baselines_and_oracle",
            "perceptron",
            "imbalance_ablation",
            "mlp_activations",
            "mlp_architectures",
            "early_stopping_overfitting",
            "numpy_mlp_sandbox",
            "bootstrap_ci",
            "feature_importance",
            "shap_global",
            "curves",
            "multi_seed_stability",
        }
        self.assertTrue(required_keys.issubset(self.revision.keys()))
        self.assertTrue(self.revision["numpy_mlp_sandbox"]["grad_check"]["passed"])
        self.assertEqual(len(self.revision["imbalance_ablation"]["records"]), 12)
        self.assertEqual(len(self.revision["multi_seed_stability"]["per_seed"]), 10)


class TestExplainability(unittest.TestCase):
    """3. SHAP local additivity (all 6 models), RF Saabas float32, and LR Log-Odds."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.candidates = joblib.load(MODELS_DIR / "candidate_models.joblib")
        cls.test_df = pd.read_csv(DATA_DIR / "test.csv")

    def test_explain_shap_local_all_6_models(self) -> None:
        probe_rows = [self.test_df[MODEL_FEATURES].iloc[[0]], self.test_df[MODEL_FEATURES].iloc[[2]]]
        all_6 = ["XGBoost", "LightGBM", "CatBoost", "Random Forest", "Logistic Regression", "MLP"]

        for model_name in all_6:
            pipe = self.candidates[model_name]
            tol = 1e-3 if model_name == "MLP" else 1e-4
            for row_df in probe_rows:
                res = explain_shap_local(pipe, model_name=model_name, row=row_df)
                df_s = res["df"]

                self.assertEqual(len(df_s), 13, f"{model_name} expected 13 grouped features")
                self.assertEqual(set(df_s["feature_key"]), set(MODEL_FEATURES))

                numeric_fields = [
                    res["base_value"],
                    res["output_value"],
                    res["pred_prob"],
                    res["sum_shap"],
                    res["abs_error"],
                    *df_s["SHAP"].tolist(),
                ]
                self.assertTrue(
                    np.all(np.isfinite(np.asarray(numeric_fields, dtype=float))),
                    f"{model_name} SHAP output contains non-finite numbers",
                )
                expected_prob = float(pipe.predict_proba(row_df)[0, 1])
                self.assertAlmostEqual(res["pred_prob"], expected_prob, places=12)
                self.assertLess(
                    res["abs_error"],
                    tol,
                    f"{model_name} SHAP additivity error {res['abs_error']} >= {tol}",
                )

    def test_explain_rf_saabas_float32_exact_on_25_rows(self) -> None:
        rf_pipe = self.candidates["Random Forest"]
        max_err = 0.0
        for idx in range(25):
            row_df = self.test_df[MODEL_FEATURES].iloc[[idx]]
            res = explain_rf_saabas(rf_pipe, row_df)
            self.assertIsNotNone(res)
            assert res is not None
            df_sb = res["df"]
            self.assertEqual(len(df_sb), 13)
            self.assertEqual(set(df_sb["feature_key"]), set(MODEL_FEATURES))
            self.assertTrue(np.all(np.isfinite(df_sb["Đóng góp"].to_numpy(dtype=float))))
            self.assertLessEqual(
                res["abs_error"],
                1e-12,
                f"RF Saabas row {idx} abs_error={res['abs_error']} > 1e-12",
            )
            reconstructed = abs((res["p_root"] + res["sum_contrib"]) - res["p_pred"])
            self.assertLessEqual(reconstructed, 1e-12)
            max_err = max(max_err, res["abs_error"])
        self.assertLessEqual(max_err, 1e-12)

    def test_explain_lr_log_odds_exactness_25_rows(self) -> None:
        lr_pipe = self.candidates["Logistic Regression"]
        for idx in range(25):
            row_df = self.test_df[MODEL_FEATURES].iloc[[idx]]
            res = explain_lr_log_odds(lr_pipe, row_df)
            self.assertIsNotNone(res)
            assert res is not None
            df_lr = res["df"]
            self.assertEqual(len(df_lr), 13)
            self.assertEqual(set(df_lr["feature_key"]), set(MODEL_FEATURES))
            self.assertTrue(np.all(np.isfinite(df_lr["Đóng góp Log-Odds"].to_numpy(dtype=float))))

            sig_z = float(expit(res["logit_z"]))
            self.assertLessEqual(
                abs(sig_z - res["prob"]),
                1e-12,
                f"LR Log-Odds row {idx}: |sigmoid(z) - prob| = {abs(sig_z - res['prob'])}",
            )
            pipe_prob = float(lr_pipe.predict_proba(row_df)[0, 1])
            self.assertLessEqual(abs(res["prob"] - pipe_prob), 1e-12)

    def test_explain_shap_global_tree_linear_and_mlp(self) -> None:
        val_df = pd.read_csv(DATA_DIR / "validation.csv")
        for model_name in ("CatBoost", "Logistic Regression", "MLP"):
            res = explain_shap_global(
                self.candidates[model_name],
                model_name=model_name,
                background_df=val_df,
                max_samples=15,
                random_state=42,
            )
            df_g = res["df"]
            self.assertEqual(len(df_g), 13)
            self.assertEqual(set(df_g["feature_key"]), set(MODEL_FEATURES))
            self.assertTrue(np.all(np.isfinite(df_g["Mean |SHAP|"].to_numpy(dtype=float))))
            self.assertAlmostEqual(float(df_g["Tỷ trọng (%)"].sum()), 100.0, delta=0.2)


class TestOODBatchAndROI(unittest.TestCase):
    """4. OOD guardrails, batch CSV/XLSX schemas, Excel round-trip, and ROI math."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.best_model = joblib.load(MODELS_DIR / "best_return_risk_model.joblib")
        cls.revision = json.loads((MODELS_DIR / "revision_results.json").read_text(encoding="utf-8"))
        cls.train_bounds = cls.revision["eda"]["train_bounds"]

    @staticmethod
    def _base_in_domain_order() -> dict[str, object]:
        return {
            "shoe_type": "Sneaker",
            "payment_method": "COD",
            "ordered_size": 39,
            "usual_size": 39,
            "size_diff": 0,
            "customer_return_rate": 0.0,
            "customer_past_orders": 0,
            "order_price": 850_000.0,
            "shipping_km": 15.0,
            "discount_pct": 10,
            "is_new_customer": 1,
            "product_rating": 4.2,
            "bought_same_model": 0,
        }

    def test_detect_ood_valid_and_contradictory_and_range_cases(self) -> None:
        # (a) Valid first-time customer -> NOT OOD
        valid_first = self._base_in_domain_order()
        res_a = detect_ood(valid_first, train_bounds=self.train_bounds)
        self.assertFalse(res_a["is_ood"], f"Expected in-domain, got warnings: {res_a['warnings']}")
        self.assertEqual(res_a["warnings"], [])

        # (b) Contradictory: 0 past orders but return_rate = 0.5 -> OOD
        bad_ret = {**valid_first, "customer_return_rate": 0.5}
        res_b = detect_ood(bad_ret, train_bounds=self.train_bounds)
        self.assertTrue(res_b["is_ood"])
        self.assertTrue(any("0" in w and "tỷ lệ hoàn" in w for w in res_b["warnings"]))

        # (c) Contradictory: 0 past orders but bought_same_model = 1 -> OOD
        bad_same = {**valid_first, "bought_same_model": 1}
        res_c = detect_ood(bad_same, train_bounds=self.train_bounds)
        self.assertTrue(res_c["is_ood"])
        self.assertTrue(any("0" in w and "cùng mẫu" in w for w in res_c["warnings"]))

        # (d) Out-of-range price / km / discount -> OOD
        for overrides in (
            {"order_price": 5_500_000.0},
            {"order_price": 120_000.0},
            {"shipping_km": 250.0},
            {"discount_pct": 50},
            {"ordered_size": 44, "usual_size": 39, "size_diff": 5},
            {"product_rating": 2.1},
        ):
            ood_row = {**valid_first, **overrides}
            res_d = detect_ood(ood_row, train_bounds=self.train_bounds)
            self.assertTrue(res_d["is_ood"], f"Expected OOD for {overrides}")

        # Vectorized detect_ood_batch agreement check
        batch_df = pd.DataFrame(
            [
                valid_first,
                bad_ret,
                bad_same,
                {**valid_first, "order_price": 5_500_000.0},
                {**valid_first, "shipping_km": 250.0},
                {**valid_first, "discount_pct": 50},
            ]
        )
        mask, labels = detect_ood_batch(batch_df, train_bounds=self.train_bounds)
        self.assertEqual(mask.tolist(), [False, True, True, True, True, True])
        self.assertEqual(labels[0], "Trong miền")

    def test_batch_sample_20_csv_and_xlsx(self) -> None:
        for path in (DATA_DIR / "sample_20_orders.csv", DATA_DIR / "sample_20_orders.xlsx"):
            raw = read_orders_file(path)
            prep = prepare_uploaded_orders(raw)
            feats, notes = validate_orders_with_notes(prep)
            self.assertEqual(len(feats), 20)
            self.assertEqual(list(feats.columns), MODEL_FEATURES)
            self.assertEqual(notes, [])
            probs = self.best_model.predict_proba(feats)[:, 1]
            self.assertTrue(np.all(np.isfinite(probs)))

    def test_batch_test_csv_1000_rows(self) -> None:
        raw = read_orders_file(DATA_DIR / "test.csv")
        prep = prepare_uploaded_orders(raw)
        feats, notes = validate_orders_with_notes(prep)
        self.assertEqual(len(feats), 1000)
        self.assertEqual(list(feats.columns), MODEL_FEATURES)
        self.assertEqual(notes, [])
        self.assertIn(TARGET_COL, prep.columns)
        probs = self.best_model.predict_proba(feats)[:, 1]
        self.assertTrue(np.all(np.isfinite(probs)))

    def test_batch_legacy_9_column_csv(self) -> None:
        legacy_csv = (
            "shoe_type,size,payment_method,customer_return_rate,customer_past_orders,"
            "order_price,shipping_km,discount_pct,is_new_customer\n"
            "Sneaker,40,COD,0.22,1,850000,15.0,10,1\n"
            "Sandals,38,EWallet,0.05,12,520000,6.0,0,0\n"
        ).encode("utf-8")
        buf = io.BytesIO(legacy_csv)
        buf.name = "legacy_9_cols.csv"

        raw = read_orders_file(buf)
        prep = prepare_uploaded_orders(raw)
        feats, notes = validate_orders_with_notes(prep)

        self.assertEqual(len(feats), 2)
        self.assertEqual(list(feats.columns), MODEL_FEATURES)
        self.assertTrue((feats["usual_size"] == feats["ordered_size"]).all())
        self.assertTrue((feats["size_diff"] == 0).all())
        self.assertTrue((feats["product_rating"] == 4.2).all())
        self.assertTrue((feats["bought_same_model"] == 0).all())
        self.assertGreaterEqual(len(notes), 3)
        joined_notes = " | ".join(notes)
        self.assertIn("usual_size", joined_notes)
        self.assertIn("product_rating", joined_notes)
        self.assertIn("bought_same_model", joined_notes)
        probs = self.best_model.predict_proba(feats)[:, 1]
        self.assertTrue(np.all(np.isfinite(probs)))

    def test_batch_vietnamese_headers_csv_and_xlsx(self) -> None:
        vn_rows = [
            {
                "Loại sản phẩm": "Giày thể thao",
                "Giá sản phẩm (VNĐ)": 950000,
                "Size giày đặt mua": 41,
                "Size thường sử dụng": 39,
                "Phương thức thanh toán": "Thanh toán khi nhận hàng (COD)",
                "Tỷ lệ từng hoàn trả (%)": 35,
                "Số đơn đã mua trước đây": 2,
                "Khoảng cách giao (km)": 24.5,
                "Mức giảm giá (%)": 15,
                "Đánh giá sản phẩm": 3.7,
                "Đã mua cùng mẫu giày": "Chưa mua",
            },
            {
                "Loại sản phẩm": "Dép / Sandal",
                "Giá sản phẩm (VNĐ)": 480000,
                "Size giày đặt mua": 38,
                "Size thường sử dụng": 38,
                "Phương thức thanh toán": "Ví điện tử",
                "Tỷ lệ từng hoàn trả (%)": 5,
                "Số đơn đã mua trước đây": 14,
                "Khoảng cách giao (km)": 5.0,
                "Mức giảm giá (%)": 0,
                "Đánh giá sản phẩm": 4.8,
                "Đã mua cùng mẫu giày": "Đã mua",
            },
        ]
        vn_df = pd.DataFrame(vn_rows)

        # CSV upload
        csv_buf = io.BytesIO(vn_df.to_csv(index=False).encode("utf-8-sig"))
        csv_buf.name = "vn_orders.csv"

        # XLSX upload
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(list(vn_df.columns))
        for r in vn_df.itertuples(index=False, name=None):
            ws.append(list(r))
        xlsx_buf = io.BytesIO()
        wb.save(xlsx_buf)
        xlsx_buf.seek(0)
        xlsx_buf.name = "vn_orders.xlsx"

        for upload_buf in (csv_buf, xlsx_buf):
            raw = read_orders_file(upload_buf)
            prep = prepare_uploaded_orders(raw)
            feats, notes = validate_orders_with_notes(prep)

            self.assertEqual(len(feats), 2)
            self.assertEqual(list(feats.columns), MODEL_FEATURES)
            self.assertEqual(feats["shoe_type"].tolist(), ["Sneaker", "Sandals"])
            self.assertEqual(feats["payment_method"].tolist(), ["COD", "EWallet"])
            self.assertEqual(feats["size_diff"].tolist(), [2, 0])
            self.assertEqual(feats["is_new_customer"].tolist(), [1, 0])
            self.assertEqual(feats["bought_same_model"].tolist(), [0, 1])
            np.testing.assert_allclose(feats["customer_return_rate"].to_numpy(), [0.35, 0.05])
            self.assertTrue(any("size_diff" in n for n in notes))
            self.assertTrue(any("is_new_customer" in n for n in notes))
            probs = self.best_model.predict_proba(feats)[:, 1]
            self.assertTrue(np.all(np.isfinite(probs)))

    def test_export_batch_excel_roundtrip_with_nans_in_return_reason(self) -> None:
        test_df = pd.read_csv(DATA_DIR / "test.csv")
        self.assertGreater(int(test_df["return_reason"].isna().sum()), 0)

        # Direct call on raw test.csv containing NaNs in `return_reason`
        raw_xlsx_bytes = export_batch_excel(test_df)
        self.assertTrue(raw_xlsx_bytes.startswith(b"PK\x03\x04"))

        buf = io.BytesIO(raw_xlsx_bytes)
        buf.name = "roundtrip_test.xlsx"
        reloaded = read_orders_file(buf)
        self.assertEqual(len(reloaded), 1000)
        self.assertEqual(list(reloaded.columns), list(test_df.columns))

        prep = prepare_uploaded_orders(reloaded)
        feats, _ = validate_orders_with_notes(prep)
        self.assertEqual(len(feats), 1000)
        self.assertEqual(list(feats.columns), MODEL_FEATURES)
        np.testing.assert_allclose(
            self.best_model.predict_proba(feats)[:, 1],
            self.best_model.predict_proba(test_df[MODEL_FEATURES])[:, 1],
            rtol=0.0,
            atol=1e-12,
        )

    def test_simulate_business_roi_math(self) -> None:
        roi = simulate_business_roi(
            monthly_orders=6000,
            base_return_rate_pct=20.0,
            assumed_reduction_pct=46.0,
            cost_per_return_vnd=50_000,
            intervention_cost_per_alert_vnd=3_000,
            alert_share_pct=28.0,
        )
        self.assertAlmostEqual(roi["before_returns"], 1200.0)
        self.assertAlmostEqual(roi["prevented_returns"], 552.0)
        self.assertAlmostEqual(roi["after_returns"], 648.0)
        self.assertAlmostEqual(roi["after_return_rate_pct"], 10.8)
        self.assertAlmostEqual(roi["before_cost"], 60_000_000.0)
        self.assertAlmostEqual(roi["after_cost"], 32_400_000.0)
        self.assertAlmostEqual(roi["gross_monthly_savings"], 27_600_000.0)
        self.assertAlmostEqual(roi["alerted_orders"], 1680.0)
        self.assertAlmostEqual(roi["intervention_monthly_cost"], 5_040_000.0)
        self.assertAlmostEqual(roi["net_monthly_savings"], 22_560_000.0)
        self.assertAlmostEqual(roi["net_annual_savings"], 270_720_000.0)
        self.assertAlmostEqual(roi["roi_ratio"], 22_560_000.0 / 5_040_000.0)
        self.assertTrue(len(roi["disclaimer"]) > 20)

        roi_zero_cost = simulate_business_roi(
            monthly_orders=1000,
            base_return_rate_pct=20.0,
            assumed_reduction_pct=50.0,
            cost_per_return_vnd=40_000,
            intervention_cost_per_alert_vnd=0.0,
            alert_share_pct=20.0,
        )
        self.assertIsNone(roi_zero_cost["roi_ratio"])
        self.assertAlmostEqual(roi_zero_cost["net_monthly_savings"], 4_000_000.0)

    def test_batch_validation_rejects_invalid_and_duplicate_inputs(self) -> None:
        base_row = {
            "shoe_type": "Sneaker",
            "payment_method": "COD",
            "ordered_size": 40,
            "usual_size": 39,
            "size_diff": 1,
            "customer_return_rate": 0.2,
            "customer_past_orders": 1,
            "order_price": 850_000,
            "shipping_km": 15.0,
            "discount_pct": 10,
            "is_new_customer": 1,
            "product_rating": 4.1,
            "bought_same_model": 0,
        }

        # Missing required column
        df_missing = pd.DataFrame([base_row]).drop(columns=["order_price"])
        with self.assertRaises(ValueError):
            validate_orders_with_notes(prepare_uploaded_orders(df_missing))

        # Mismatched size_diff
        df_bad_diff = pd.DataFrame([{**base_row, "size_diff": 0}])
        with self.assertRaises(ValueError):
            validate_orders_with_notes(prepare_uploaded_orders(df_bad_diff))

        # Mismatched is_new_customer
        df_bad_new = pd.DataFrame([{**base_row, "customer_past_orders": 10, "is_new_customer": 1}])
        with self.assertRaises(ValueError):
            validate_orders_with_notes(prepare_uploaded_orders(df_bad_new))

        # Duplicate alias columns in CSV
        dup_csv = (
            "shoe_type,Loại sản phẩm,ordered_size,payment_method,customer_return_rate,"
            "customer_past_orders,order_price,shipping_km,discount_pct\n"
            "Sneaker,Sneaker,40,COD,0.2,1,850000,15,10\n"
        ).encode("utf-8")
        dup_buf = io.BytesIO(dup_csv)
        dup_buf.name = "dup.csv"
        with self.assertRaises(ValueError):
            read_orders_file(dup_buf)


class TestFlaskWebAndAPIs(unittest.TestCase):
    """5. End-to-end Flask routes, REST APIs, batch upload/export, and sandbox retrain checks."""

    @classmethod
    def setUpClass(cls) -> None:
        import app as app_mod

        cls.client = app_mod.app.test_client()

    def test_index_and_sample_downloads(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        for text in (
            "1. Dự đoán đơn hàng",
            "2. Đánh giá mô hình",
            "3. Tổng quan &amp; ROI",
            "4. Trực quan hóa dữ liệu",
            "CatBoost",
            "XGBoost",
            "Random Forest",
            "Thử thay đổi một yếu tố để so sánh (What-If)",
            "Phân bố mức rủi ro dự đoán",
            "Ý nghĩa các chỉ số",
            "Số đơn &amp; Tỷ lệ hoàn theo Loại giày",
            "Tỷ lệ hoàn theo Nhóm đặc trưng",
            "Ma trận Tương quan Biến số (Correlation Heatmap)",
            "Phân bố Tỷ lệ hoàn lịch sử (Hoàn vs Không hoàn)",
        ):
            self.assertIn(text, html)
        self.assertNotIn("<option value=\"LightGBM\">", html)

        for fmt in ("csv", "xlsx"):
            dl = self.client.get(f"/download_sample?fmt={fmt}")
            self.assertEqual(dl.status_code, 200)
            self.assertGreater(len(dl.data), 200)

    def test_api_predict_across_models_and_ood(self) -> None:
        high_cfg = PRESET_CONFIGS["high"]
        for model_name in MODEL_CANDIDATE_ORDER:
            res = self.client.post(
                "/api/predict",
                json={
                    "model_name": model_name,
                    "use_model_threshold": True,
                    "features": {
                        "shoe_type": high_cfg["shoe_type"],
                        "payment_method": high_cfg["payment_method"],
                        "ordered_size": high_cfg["ordered_size"],
                        "usual_size": high_cfg["usual_size"],
                        "customer_return_rate": high_cfg["customer_return_rate_pct"] / 100.0,
                        "customer_past_orders": high_cfg["customer_past_orders"],
                        "order_price": high_cfg["order_price"],
                        "shipping_km": high_cfg["shipping_km"],
                        "discount_pct": high_cfg["discount_pct"],
                        "product_rating": high_cfg["product_rating"],
                        "bought_same_model": high_cfg["bought_same_model"],
                    },
                },
            )
            self.assertEqual(res.status_code, 200)
            data = res.get_json()
            self.assertEqual(data["model_name"], model_name)
            self.assertEqual(data["label"], 1)
            self.assertTrue(data["ood"]["is_ood"])
            self.assertGreaterEqual(len(data["shap"]["factors"]), 5)
            self.assertEqual(len(data["model_compare"]), 3)
            self.assertEqual(
                {m["name"] for m in data["model_compare"]},
                {"CatBoost", "XGBoost", "Random Forest"},
            )

    def test_api_predict_batch_export_retrain_and_roi(self) -> None:
        # 1) Default 20 sample orders via both /api/predict_batch (frontend) & /api/predict_csv (compat)
        for endpoint in ("/api/predict_batch", "/api/predict_csv"):
            b20 = self.client.post(endpoint, data={"quick_source": "sample_20", "model_name": "CatBoost"})
            self.assertEqual(b20.status_code, 200)
            d20 = b20.get_json()
            self.assertTrue(d20["ok"])
            self.assertEqual(d20["total"], 20)
            self.assertEqual(sum(d20["tier_counts"].values()), 20)

        # 1b) Legacy 20-order sample from shoe-return-risk (9-col schema auto-upgraded to 13 features)
        blegacy = self.client.post("/api/predict_batch", data={"quick_source": "legacy_20", "model_name": "CatBoost"})
        self.assertEqual(blegacy.status_code, 200)
        dlegacy = blegacy.get_json()
        self.assertTrue(dlegacy["ok"])
        self.assertEqual(dlegacy["total"], 20)
        self.assertEqual(sum(dlegacy["tier_counts"].values()), 20)
        self.assertGreaterEqual(len(dlegacy["notes"]), 3)

        # 2) Uploaded XLSX file
        xlsx_bytes = (DATA_DIR / "sample_20_orders.xlsx").read_bytes()
        bx = self.client.post(
            "/api/predict_csv",
            data={
                "model_name": "XGBoost",
                "file": (io.BytesIO(xlsx_bytes), "sample_20_orders.xlsx"),
            },
            content_type="multipart/form-data",
        )
        self.assertEqual(bx.status_code, 200)
        dx = bx.get_json()
        self.assertTrue(dx["ok"])
        self.assertEqual(dx["total"], 20)

        # 2b) Vietnamese XLSX file preserves VNxxx order_id from "Mã đơn" column
        vi_path = DATA_DIR.parent / "data_test" / "03_don_tieng_viet_15.xlsx"
        if vi_path.exists():
            bvi = self.client.post(
                "/api/predict_batch",
                data={
                    "model_name": "CatBoost",
                    "file": (io.BytesIO(vi_path.read_bytes()), vi_path.name),
                },
                content_type="multipart/form-data",
            )
            self.assertEqual(bvi.status_code, 200)
            dvi = bvi.get_json()
            self.assertTrue(dvi["ok"])
            self.assertEqual(dvi["total"], 15)
            self.assertTrue(all(str(r["order_id"]).startswith("VN") for r in dvi["results"]))

        # 3) Export CSV & XLSX
        for fmt in ("csv", "xlsx"):
            exp = self.client.post("/api/export_batch", json={"fmt": fmt, "rows": dx["results"]})
            self.assertEqual(exp.status_code, 200)
            self.assertGreater(len(exp.data), 200)

        # 4) Live NumPy MLP retrain
        rt = self.client.post("/api/retrain", json={"lr": 0.02, "epochs": 60, "l2": 0.005})
        self.assertEqual(rt.status_code, 200)
        drt = rt.get_json()
        self.assertTrue(drt["ok"])
        self.assertTrue(drt["grad_check"]["passed"])
        self.assertIsInstance(drt["grad_check"]["max_error"], str)
        self.assertGreater(len(drt["train_losses"]), 0)

        # 5) ROI Simulator API
        roi = self.client.post(
            "/api/simulate_roi",
            json={
                "monthly_orders": 6000,
                "base_return_rate_pct": 15.0,
                "assumed_reduction_pct": 46.0,
                "cost_per_return_vnd": 50000,
                "intervention_cost_per_alert_vnd": 0.0,
                "alert_share_pct": 25.0,
            },
        )
        self.assertEqual(roi.status_code, 200)
        self.assertAlmostEqual(roi.get_json()["net_monthly_savings"], 20_700_000.0, places=2)

        # 6) Interactive Data Visualization API (/api/viz_data)
        vz_raw = self.client.get("/api/viz_data?dataset=raw")
        self.assertEqual(vz_raw.status_code, 200)
        dvz = vz_raw.get_json()
        self.assertEqual(dvz["kpis"]["total"], 3000)
        self.assertEqual(len(dvz["shoe_type_stats"]), 5)
        self.assertEqual(len(dvz["return_rate_hist"]["labels"]), 10)
        self.assertEqual(len(dvz["correlation_matrix"]["matrix"]), 12)

        vz_all = self.client.get("/api/viz_data?dataset=all&shoe_type=Boots&payment_method=COD")
        self.assertEqual(vz_all.status_code, 200)
        dall = vz_all.get_json()
        self.assertGreater(dall["kpis"]["total"], 0)
        self.assertEqual(dall["kpis"]["cod_pct"], 100.0)

        vz_empty = self.client.get("/api/viz_data?dataset=raw&shoe_type=NonExistentShoe")
        self.assertEqual(vz_empty.status_code, 200)
        self.assertEqual(vz_empty.get_json()["kpis"]["total"], 0)


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(sys.modules[__name__])
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
