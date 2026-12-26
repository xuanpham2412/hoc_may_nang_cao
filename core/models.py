"""Model builders, Optuna tuning, imbalance ablation, and pure-NumPy MLP sandbox."""

from typing import Any

import numpy as np
import optuna
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from core.constants import CAT_COLS, MODEL_CANDIDATE_ORDER, NUM_COLS

THRESHOLD_GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)


def make_preprocessor() -> ColumnTransformer:
    """Return an unfitted ColumnTransformer (OneHot on CAT_COLS, StandardScaler on NUM_COLS)."""
    return ColumnTransformer(
        [
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CAT_COLS,
            ),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract clean transformed feature names from a fitted preprocessor."""
    return [
        name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()
    ]


def evaluate_predictions(
    y_true: np.ndarray,
    p_pred: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute classification, ranking, calibration, and confusion-matrix metrics."""
    y_arr = np.asarray(y_true, dtype=int).ravel()
    p_arr = np.asarray(p_pred, dtype=float).ravel()
    pred = p_arr >= threshold
    return {
        "accuracy": float(accuracy_score(y_arr, pred)),
        "roc_auc": float(roc_auc_score(y_arr, p_arr)),
        "average_precision": float(average_precision_score(y_arr, p_arr)),
        "brier_score": float(brier_score_loss(y_arr, p_arr)),
        "log_loss": float(log_loss(y_arr, p_arr)),
        "f1": float(f1_score(y_arr, pred, zero_division=0)),
        "precision": float(precision_score(y_arr, pred, zero_division=0)),
        "recall": float(recall_score(y_arr, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_arr, pred, labels=[0, 1]).tolist(),
    }


def select_val_threshold(y_val: np.ndarray, val_probs: np.ndarray) -> float:
    """Select threshold in 0.05..0.95 (step 0.01) maximizing Validation F1 (highest wins ties)."""
    y_arr = np.asarray(y_val, dtype=int).ravel()
    p_arr = np.asarray(val_probs, dtype=float).ravel()
    return float(
        max(
            THRESHOLD_GRID,
            key=lambda t: (
                f1_score(y_arr, p_arr >= t, zero_division=0),
                float(t),
            ),
        )
    )


def build_estimators(
    tuned_params: dict[str, dict[str, Any]] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Build fresh candidate estimators in canonical MODEL_CANDIDATE_ORDER."""
    tuned = tuned_params or {}

    xgb_params = {
        "n_estimators": 180,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 5,
        "reg_lambda": 1.5,
        **tuned.get("XGBoost", {}),
        "random_state": seed,
        "eval_metric": "logloss",
        "n_jobs": 1,
    }
    lgbm_params = {
        "n_estimators": 180,
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "min_child_samples": 20,
        "reg_lambda": 1.5,
        **tuned.get("LightGBM", {}),
        "random_state": seed,
        "verbosity": -1,
        "n_jobs": 1,
    }
    cat_params = {
        "iterations": 250,
        "depth": 4,
        "learning_rate": 0.05,
        "l2_leaf_reg": 3.0,
        "bootstrap_type": "Bernoulli",
        "subsample": 0.85,
        **tuned.get("CatBoost", {}),
        "random_seed": seed,
        "verbose": 0,
        "allow_writing_files": False,
        "thread_count": 1,
    }

    all_estimators = {
        "XGBoost": XGBClassifier(**xgb_params),
        "LightGBM": LGBMClassifier(**lgbm_params),
        "CatBoost": CatBoostClassifier(**cat_params),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=8,
            random_state=seed,
            n_jobs=1,
        ),
        "MLP": MLPClassifier(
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
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=seed),
    }
    return {name: all_estimators[name] for name in MODEL_CANDIDATE_ORDER}


def tune_boosters_optuna(
    X_train_p: np.ndarray,
    y_train: np.ndarray,
    X_val_p: np.ndarray,
    y_val: np.ndarray,
    n_trials: int = 15,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Tune XGBoost, LightGBM, and CatBoost strictly on Train -> Validation ROC-AUC."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    y_tr = np.asarray(y_train, dtype=int).ravel()
    y_va = np.asarray(y_val, dtype=int).ravel()
    tuning_results: dict[str, dict[str, Any]] = {}

    def _run_study(name: str, objective_fn, study_seed: int) -> None:
        sampler = optuna.samplers.TPESampler(seed=study_seed)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective_fn, n_trials=n_trials, show_progress_bar=False)
        best_so_far = -1.0
        trials_history = []
        for trial in study.trials:
            val = float(trial.value)
            if val > best_so_far:
                best_so_far = val
            trials_history.append(
                {
                    "trial": int(trial.number + 1),
                    "val_roc_auc": val,
                    "best_so_far": float(best_so_far),
                    "params": {
                        k: (int(v) if isinstance(v, (np.integer, int)) else float(v))
                        for k, v in trial.params.items()
                    },
                }
            )
        best_params_clean = {
            k: (int(v) if isinstance(v, (np.integer, int)) else float(v))
            for k, v in study.best_params.items()
        }
        tuning_results[name] = {
            "best_params": best_params_clean,
            "best_val_auc": float(study.best_value),
            "n_trials": int(n_trials),
            "trials": trials_history,
        }

    def _xgb_objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=25),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.70, 1.00),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.70, 1.00),
            "min_child_weight": trial.suggest_int("min_child_weight", 2, 15),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0, log=True),
        }
        model = XGBClassifier(
            **params, random_state=seed, eval_metric="logloss", n_jobs=1
        )
        model.fit(X_train_p, y_tr)
        val_p = model.predict_proba(X_val_p)[:, 1]
        return float(roc_auc_score(y_va, val_p))

    def _lgbm_objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=25),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "num_leaves": trial.suggest_int("num_leaves", 8, 31),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.70, 1.00),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.70, 1.00),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 40),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0, log=True),
        }
        model = LGBMClassifier(
            **params,
            subsample_freq=1,
            random_state=seed,
            verbosity=-1,
            n_jobs=1,
        )
        model.fit(X_train_p, y_tr)
        val_p = model.predict_proba(X_val_p)[:, 1]
        return float(roc_auc_score(y_va, val_p))

    def _cat_objective(trial: optuna.Trial) -> float:
        params = {
            "iterations": trial.suggest_int("iterations", 150, 400, step=50),
            "depth": trial.suggest_int("depth", 3, 6),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
            "subsample": trial.suggest_float("subsample", 0.70, 1.00),
        }
        model = CatBoostClassifier(
            **params,
            bootstrap_type="Bernoulli",
            random_seed=seed,
            verbose=0,
            allow_writing_files=False,
            thread_count=1,
        )
        model.fit(X_train_p, y_tr)
        val_p = model.predict_proba(X_val_p)[:, 1]
        return float(roc_auc_score(y_va, val_p))

    _run_study("XGBoost", _xgb_objective, seed)
    _run_study("LightGBM", _lgbm_objective, seed + 1)
    _run_study("CatBoost", _cat_objective, seed + 2)
    return tuning_results


def run_imbalance_experiments(
    X_train_p: np.ndarray,
    y_train: np.ndarray,
    X_val_p: np.ndarray,
    y_val: np.ndarray,
    X_final_p: np.ndarray,
    y_final: np.ndarray,
    best_xgb_params: dict[str, Any] | None = None,
    seed: int = 42,
    best_lgbm_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare Default vs Class Weight vs SMOTE (fit on Train only) across 4 models."""
    y_tr = np.asarray(y_train, dtype=int).ravel()
    y_va = np.asarray(y_val, dtype=int).ravel()
    y_fi = np.asarray(y_final, dtype=int).ravel()

    n_pos = int(np.sum(y_tr == 1))
    n_neg = int(np.sum(y_tr == 0))
    scale_pos_weight = float(n_neg / max(1, n_pos))

    smote = SMOTE(random_state=seed)
    X_tr_smote, y_tr_smote = smote.fit_resample(X_train_p, y_tr)

    xgb_base = {
        "n_estimators": 180,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 5,
        "reg_lambda": 1.5,
        **(best_xgb_params or {}),
        "random_state": seed,
        "eval_metric": "logloss",
        "n_jobs": 1,
    }
    lgbm_base = {
        "n_estimators": 180,
        "max_depth": 4,
        "num_leaves": 15,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.85,
        "min_child_samples": 20,
        "reg_lambda": 1.5,
        **(best_lgbm_params or {}),
        "random_state": seed,
        "verbosity": -1,
        "n_jobs": 1,
    }

    def _build_model(model_name: str, strategy: str):
        balanced = strategy == "Class Weight"
        if model_name == "Logistic Regression":
            return LogisticRegression(
                max_iter=1000,
                class_weight="balanced" if balanced else None,
                random_state=seed,
            )
        if model_name == "Random Forest":
            return RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=8,
                class_weight="balanced" if balanced else None,
                random_state=seed,
                n_jobs=1,
            )
        if model_name == "XGBoost":
            return XGBClassifier(
                **xgb_base,
                scale_pos_weight=scale_pos_weight if balanced else 1.0,
            )
        if model_name == "LightGBM":
            return LGBMClassifier(
                **lgbm_base,
                class_weight="balanced" if balanced else None,
            )
        raise ValueError(f"Unsupported model for imbalance ablation: {model_name}")

    strategies = ["Default", "Class Weight", "SMOTE"]
    model_names = ["Logistic Regression", "Random Forest", "XGBoost", "LightGBM"]
    records = []

    for strategy in strategies:
        X_fit = X_tr_smote if strategy == "SMOTE" else X_train_p
        y_fit = y_tr_smote if strategy == "SMOTE" else y_tr
        for m_name in model_names:
            est = _build_model(m_name, strategy)
            est.fit(X_fit, y_fit)
            val_p = est.predict_proba(X_val_p)[:, 1]
            final_p = est.predict_proba(X_final_p)[:, 1]
            val_t = select_val_threshold(y_va, val_p)
            records.append(
                {
                    "strategy": strategy,
                    "model": m_name,
                    "train_rows": int(len(y_fit)),
                    "train_positives": int(np.sum(y_fit == 1)),
                    "val_threshold": val_t,
                    "validation": evaluate_predictions(y_va, val_p, val_t),
                    "final_test": evaluate_predictions(y_fi, final_p, val_t),
                }
            )

    return {
        "train_rows": int(len(y_tr)),
        "train_positives": n_pos,
        "train_positive_rate": float(n_pos / len(y_tr)),
        "smote_train_rows": int(len(y_tr_smote)),
        "smote_train_positives": int(np.sum(y_tr_smote == 1)),
        "scale_pos_weight": round(scale_pos_weight, 4),
        "strategies": strategies,
        "models": model_names,
        "records": records,
    }


def _relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def _relu_grad(z: np.ndarray) -> np.ndarray:
    return (z > 0.0).astype(float)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def _bce_loss(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    p = np.clip(p_pred, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p)))


def _mlp2_forward(
    X: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    W3: np.ndarray,
    b3: np.ndarray,
):
    Z1 = X @ W1.T + b1
    A1 = _relu(Z1)
    Z2 = A1 @ W2.T + b2
    A2 = _relu(Z2)
    Z3 = A2 @ W3.T + b3
    P = _sigmoid(Z3)
    return Z1, A1, Z2, A2, Z3, P


def _gradient_check(
    X_sample: np.ndarray,
    y_sample: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    W3: np.ndarray,
    b3: np.ndarray,
    eps: float = 1e-5,
) -> dict[str, Any]:
    """Compare analytical backpropagation gradients against central numerical derivatives."""
    B = len(X_sample)
    Z1, A1, Z2, A2, _, P = _mlp2_forward(X_sample, W1, b1, W2, b2, W3, b3)
    dZ3 = P - y_sample
    dW3_ana = (dZ3.T @ A2) / B
    dZ2 = (dZ3 @ W3) * _relu_grad(Z2)
    dW2_ana = (dZ2.T @ A1) / B
    dZ1 = (dZ2 @ W2) * _relu_grad(Z1)
    dW1_ana = (dZ1.T @ X_sample) / B

    max_err = 0.0
    checked_params = 0
    for W, dW_ana in [(W1, dW1_ana), (W2, dW2_ana), (W3, dW3_ana)]:
        flat = W.reshape(-1)
        flat_ana = dW_ana.reshape(-1)
        for k in range(min(12, len(flat))):
            orig = flat[k]
            flat[k] = orig + eps
            loss_plus = _bce_loss(
                y_sample, _mlp2_forward(X_sample, W1, b1, W2, b2, W3, b3)[5]
            )
            flat[k] = orig - eps
            loss_minus = _bce_loss(
                y_sample, _mlp2_forward(X_sample, W1, b1, W2, b2, W3, b3)[5]
            )
            flat[k] = orig
            num = (loss_plus - loss_minus) / (2.0 * eps)
            rel_err = abs(num - flat_ana[k]) / max(1e-8, abs(num) + abs(flat_ana[k]))
            max_err = max(max_err, float(rel_err))
            checked_params += 1

    return {
        "max_error": float(max_err),
        "max_error_sci": f"{max_err:.2e}",
        "checked_params": int(checked_params),
        "eps": eps,
        "passed": bool(max_err < 1e-4),
    }


def _train_pocket_pla(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    epochs: int = 80,
    lr: float = 0.02,
) -> dict[str, Any]:
    """Single-layer Pocket Perceptron baseline (pure NumPy)."""
    n_in = X_tr.shape[1]
    w = np.zeros(n_in, dtype=float)
    b = 0.0
    best_w, best_b, best_acc = w.copy(), b, -1.0
    y_1d = y_tr[:, 0].astype(int)
    y_pm = np.where(y_1d == 1, 1.0, -1.0)
    for _ in range(epochs):
        for xi, yi in zip(X_tr, y_pm):
            if yi * (np.dot(w, xi) + b) <= 0.0:
                w += lr * yi * xi
                b += lr * yi
        acc = float(np.mean(((X_tr @ w + b) >= 0.0).astype(int) == y_1d))
        if acc > best_acc:
            best_acc, best_w, best_b = acc, w.copy(), b

    p_va = _sigmoid(X_va @ best_w + best_b)
    p_te = _sigmoid(X_te @ best_w + best_b)
    val_t = select_val_threshold(y_va, p_va)
    return {
        "val_threshold": val_t,
        "validation": evaluate_predictions(y_va, p_va, val_t),
        "final_test": evaluate_predictions(y_te, p_te, val_t),
    }


def _train_mlp1_baseline(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    y_te: np.ndarray,
    lr: float = 0.02,
    epochs: int = 120,
    batch_size: int = 32,
    l2: float = 0.005,
    seed: int = 42,
) -> dict[str, Any]:
    """One-hidden-layer [n_in -> 12 -> 1] pure-NumPy MLP baseline."""
    rng = np.random.default_rng(seed)
    n_in = X_tr.shape[1]
    W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), (12, n_in))
    b1 = np.zeros(12)
    W2 = rng.normal(0.0, np.sqrt(1.0 / 12.0), (1, 12))
    b2 = np.zeros(1)

    for _ in range(epochs):
        perm = rng.permutation(len(X_tr))
        for i in range(0, len(X_tr), batch_size):
            Xb = X_tr[perm[i : i + batch_size]]
            yb = y_tr[perm[i : i + batch_size]]
            B = len(Xb)
            Z1 = Xb @ W1.T + b1
            A1 = _relu(Z1)
            P = _sigmoid(A1 @ W2.T + b2)
            dZ2 = P - yb
            dW2 = (dZ2.T @ A1) / B + l2 * W2
            db2 = dZ2.mean(axis=0)
            dZ1 = (dZ2 @ W2) * _relu_grad(Z1)
            dW1 = (dZ1.T @ Xb) / B + l2 * W1
            db1 = dZ1.mean(axis=0)
            W1 -= lr * dW1
            b1 -= lr * db1
            W2 -= lr * dW2
            b2 -= lr * db2

    p_va = _sigmoid(_relu(X_va @ W1.T + b1) @ W2.T + b2).ravel()
    p_te = _sigmoid(_relu(X_te @ W1.T + b1) @ W2.T + b2).ravel()
    val_t = select_val_threshold(y_va, p_va)
    return {
        "val_threshold": val_t,
        "validation": evaluate_predictions(y_va, p_va, val_t),
        "final_test": evaluate_predictions(y_te, p_te, val_t),
    }


def train_numpy_mlp_sandbox(
    X_tr_p: np.ndarray,
    y_tr: np.ndarray,
    X_va_p: np.ndarray,
    y_va: np.ndarray,
    X_te_p: np.ndarray,
    y_te: np.ndarray,
    lr: float = 0.02,
    epochs: int = 150,
    batch_size: int = 32,
    l2: float = 0.005,
    patience: int = 25,
    seed: int = 42,
) -> dict[str, Any]:
    """Train pure-NumPy [n_in -> 24 -> 12 -> 1] ReLU+Sigmoid MLP with GradCheck & Baselines."""
    X_tr_arr = np.asarray(X_tr_p, dtype=float)
    X_va_arr = np.asarray(X_va_p, dtype=float)
    X_te_arr = np.asarray(X_te_p, dtype=float)
    y_tr_2d = np.asarray(y_tr, dtype=float).reshape(-1, 1)
    y_va_2d = np.asarray(y_va, dtype=float).reshape(-1, 1)
    y_te_2d = np.asarray(y_te, dtype=float).reshape(-1, 1)

    n_in = X_tr_arr.shape[1]
    rng = np.random.default_rng(seed)

    W1 = rng.normal(0.0, np.sqrt(2.0 / n_in), (24, n_in))
    b1 = np.zeros(24)
    W2 = rng.normal(0.0, np.sqrt(2.0 / 24.0), (12, 24))
    b2 = np.zeros(12)
    W3 = rng.normal(0.0, np.sqrt(1.0 / 12.0), (1, 12))
    b3 = np.zeros(1)

    grad_check = _gradient_check(
        X_tr_arr[:16], y_tr_2d[:16], W1, b1, W2, b2, W3, b3, eps=1e-5
    )

    train_losses: list[float] = []
    val_losses: list[float] = []
    best_val = float("inf")
    best_epoch = 1
    wait = 0
    best_weights = (W1.copy(), b1.copy(), W2.copy(), b2.copy(), W3.copy(), b3.copy())

    for ep in range(1, epochs + 1):
        perm = rng.permutation(len(X_tr_arr))
        for i in range(0, len(X_tr_arr), batch_size):
            Xb = X_tr_arr[perm[i : i + batch_size]]
            yb = y_tr_2d[perm[i : i + batch_size]]
            B = len(Xb)

            Z1, _, Z2, A2, _, P = _mlp2_forward(Xb, W1, b1, W2, b2, W3, b3)
            A1 = _relu(Z1)
            dZ3 = P - yb
            dW3 = (dZ3.T @ A2) / B + l2 * W3
            db3 = dZ3.mean(axis=0)
            dZ2 = (dZ3 @ W3) * _relu_grad(Z2)
            dW2 = (dZ2.T @ A1) / B + l2 * W2
            db2 = dZ2.mean(axis=0)
            dZ1 = (dZ2 @ W2) * _relu_grad(Z1)
            dW1 = (dZ1.T @ Xb) / B + l2 * W1
            db1 = dZ1.mean(axis=0)

            W1 -= lr * dW1
            b1 -= lr * db1
            W2 -= lr * dW2
            b2 -= lr * db2
            W3 -= lr * dW3
            b3 -= lr * db3

        tr_loss = _bce_loss(
            y_tr_2d, _mlp2_forward(X_tr_arr, W1, b1, W2, b2, W3, b3)[5]
        )
        va_loss = _bce_loss(
            y_va_2d, _mlp2_forward(X_va_arr, W1, b1, W2, b2, W3, b3)[5]
        )
        train_losses.append(round(tr_loss, 5))
        val_losses.append(round(va_loss, 5))

        if va_loss < best_val - 1e-5:
            best_val = va_loss
            best_epoch = ep
            wait = 0
            best_weights = (
                W1.copy(),
                b1.copy(),
                W2.copy(),
                b2.copy(),
                W3.copy(),
                b3.copy(),
            )
        else:
            wait += 1
            if wait >= patience:
                break

    W1, b1, W2, b2, W3, b3 = best_weights
    p_val = _mlp2_forward(X_va_arr, W1, b1, W2, b2, W3, b3)[5].ravel()
    p_test = _mlp2_forward(X_te_arr, W1, b1, W2, b2, W3, b3)[5].ravel()
    val_t = select_val_threshold(y_va_2d, p_val)

    m_mlp2_val = evaluate_predictions(y_va_2d, p_val, val_t)
    m_mlp2_test = evaluate_predictions(y_te_2d, p_test, val_t)

    m_pla = _train_pocket_pla(X_tr_arr, y_tr_2d, X_va_arr, y_va_2d, X_te_arr, y_te_2d)
    m_mlp1 = _train_mlp1_baseline(
        X_tr_arr,
        y_tr_2d,
        X_va_arr,
        y_va_2d,
        X_te_arr,
        y_te_2d,
        lr=lr,
        epochs=min(120, epochs),
        batch_size=batch_size,
        l2=l2,
        seed=seed,
    )

    n_params_pla = int(n_in + 1)
    n_params_mlp1 = int(n_in * 12 + 12 + 12 + 1)
    n_params_mlp2 = int(n_in * 24 + 24 + 24 * 12 + 12 + 12 + 1)

    comparison = [
        {
            "name": "Pocket PLA (Perceptron đơn tầng)",
            "architecture": f"[{n_in} → 1]",
            "params": n_params_pla,
            "val_threshold": m_pla["val_threshold"],
            "val_roc_auc": m_pla["validation"]["roc_auc"],
            **m_pla["final_test"],
        },
        {
            "name": f"NumPy MLP 1 lớp ẩn [{n_in} → 12 → 1]",
            "architecture": f"[{n_in} → 12 → 1]",
            "params": n_params_mlp1,
            "val_threshold": m_mlp1["val_threshold"],
            "val_roc_auc": m_mlp1["validation"]["roc_auc"],
            **m_mlp1["final_test"],
        },
        {
            "name": f"NumPy MLP 2 lớp ẩn [{n_in} → 24 → 12 → 1] (Đề xuất)",
            "architecture": f"[{n_in} → 24 → 12 → 1]",
            "params": n_params_mlp2,
            "val_threshold": val_t,
            "val_roc_auc": m_mlp2_val["roc_auc"],
            **m_mlp2_test,
            "highlight": True,
        },
    ]

    return {
        "architecture": [int(n_in), 24, 12, 1],
        "n_in": int(n_in),
        "n_params": n_params_mlp2,
        "lr": float(lr),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "l2": float(l2),
        "patience": int(patience),
        "seed": int(seed),
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val),
        "epochs_ran": int(len(train_losses)),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "grad_check": grad_check,
        "val_threshold": val_t,
        "validation": m_mlp2_val,
        "final_test": m_mlp2_test,
        "comparison": comparison,
    }
