"""Synthetic Vietnamese footwear e-commerce order generator and DGP oracle."""

import numpy as np
import pandas as pd

from core.constants import (
    MODEL_FEATURES,
    MONTH_LABELS,
    PAYMENT_OPTIONS,
    RETURN_REASONS,
    SHOE_OPTIONS,
    TRAIN_SIZE_OPTIONS,
)

DGP_INTERCEPT = -3.45

DGP_SPEC = {
    "intercept": DGP_INTERCEPT,
    "prob_clip": [0.02, 0.94],
    "latex_logit": (
        r"z = -3.45 + 0.95\,\mathbb{I}(\Delta s = 1) + 2.40\,\mathbb{I}(\Delta s \ge 2)"
        r" + 2.20\,r + 0.95\,\mathbb{I}(r \ge 0.45 \land \text{COD})"
        r" + 0.55\,\mathbb{I}(\text{COD}) + 0.40\,\mathbb{I}(\text{Boots})"
        r" + 0.18\,\mathbb{I}(\text{Sneaker}) + 0.40\,n"
        r" - 0.85\,m_{\text{same}} - 0.35\,m_{\text{same}}\,\mathbb{I}(\Delta s \ge 1)"
        r" + 0.85\,\max(0,\, 4.0 - q_{\star}) + 0.65\,\mathbb{I}(q_{\star} < 3.5)"
        r" + 0.012\,d + 0.012\,q + 0.35\,\mathbb{I}(q \ge 20 \land \text{Boots})"
        r" + 0.18\,\mathbb{I}(\text{T4}) + 0.28\,\mathbb{I}(\text{T5}) - 0.12\,\mathbb{I}(\text{T1})"
    ),
    "terms": {
        "intercept": DGP_INTERCEPT,
        "size_diff_eq_1": 0.95,
        "size_diff_ge_2": 2.40,
        "customer_return_rate": 2.20,
        "high_return_cod_interaction": 0.95,
        "payment_COD": 0.55,
        "shoe_Boots": 0.40,
        "shoe_Sneaker": 0.18,
        "is_new_customer": 0.40,
        "bought_same_model": -0.85,
        "bought_same_x_size_mismatch": -0.35,
        "low_rating_hinge_4_0": 0.85,
        "very_low_rating_lt_3_5": 0.65,
        "shipping_km": 0.012,
        "discount_pct": 0.012,
        "high_discount_boots_interaction": 0.35,
        "month_T4": 0.18,
        "month_T5": 0.28,
        "month_T1": -0.12,
    },
}


def compute_logit_and_prob(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact DGP log-odds and clipped Bernoulli return probabilities."""
    if "size_diff" in df.columns:
        size_diff = df["size_diff"].to_numpy(dtype=float)
    else:
        size_diff = np.abs(
            df["ordered_size"].to_numpy(dtype=float)
            - df["usual_size"].to_numpy(dtype=float)
        )

    shoe_type = df["shoe_type"].astype(str).to_numpy()
    payment_method = df["payment_method"].astype(str).to_numpy()
    customer_return_rate = df["customer_return_rate"].to_numpy(dtype=float)
    is_new_customer = df["is_new_customer"].to_numpy(dtype=float)
    bought_same_model = df["bought_same_model"].to_numpy(dtype=float)
    product_rating = df["product_rating"].to_numpy(dtype=float)
    shipping_km = df["shipping_km"].to_numpy(dtype=float)
    discount_pct = df["discount_pct"].to_numpy(dtype=float)
    if "order_month" in df.columns:
        order_month = df["order_month"].astype(str).to_numpy()
    else:
        order_month = np.full(len(df), "T3", dtype=object)

    logit = (
        DGP_INTERCEPT
        + 0.95 * (size_diff == 1).astype(float)
        + 2.40 * (size_diff >= 2).astype(float)
        + 2.20 * customer_return_rate
        + 0.95 * ((customer_return_rate >= 0.45) & (payment_method == "COD")).astype(float)
        + 0.55 * (payment_method == "COD").astype(float)
        + 0.40 * (shoe_type == "Boots").astype(float)
        + 0.18 * (shoe_type == "Sneaker").astype(float)
        + 0.40 * is_new_customer
        - 0.85 * bought_same_model
        - 0.35 * (bought_same_model * (size_diff >= 1).astype(float))
        + 0.85 * np.maximum(0.0, 4.0 - product_rating)
        + 0.65 * (product_rating < 3.5).astype(float)
        + 0.012 * shipping_km
        + 0.012 * discount_pct
        + 0.35 * ((discount_pct >= 20) & (shoe_type == "Boots")).astype(float)
        + 0.18 * (order_month == "T4").astype(float)
        + 0.28 * (order_month == "T5").astype(float)
        - 0.12 * (order_month == "T1").astype(float)
    )
    prob = np.clip(1.0 / (1.0 + np.exp(-logit)), 0.02, 0.94)
    return logit, prob


def compute_oracle_probs(df: pd.DataFrame) -> np.ndarray:
    """Return exact true DGP return probabilities for the given orders DataFrame."""
    _, prob = compute_logit_and_prob(df)
    return prob


def _sample_return_reasons(
    rng: np.random.Generator,
    returned: np.ndarray,
    size_diff: np.ndarray,
    product_rating: np.ndarray,
    payment_method: np.ndarray,
    discount_pct: np.ndarray,
) -> list[str]:
    """Sample post-return reason conditionally on order features (metadata only)."""
    reasons = [""] * len(returned)
    for i in np.flatnonzero(returned == 1):
        sd = size_diff[i]
        if sd >= 2:
            weights = np.array([0.84, 0.07, 0.04, 0.03, 0.02], dtype=float)
        elif sd == 1:
            weights = np.array([0.72, 0.12, 0.08, 0.05, 0.03], dtype=float)
        else:
            weights = np.array([0.13, 0.35, 0.28, 0.16, 0.08], dtype=float)
            if product_rating[i] < 3.6:
                weights[3] += 0.18  # Lỗi sản phẩm
                weights[1] += 0.10  # Không đúng kỳ vọng
            if payment_method[i] == "COD":
                weights[2] += 0.10  # Đổi ý
            if discount_pct[i] >= 20:
                weights[2] += 0.06  # Đổi ý
        weights = weights / weights.sum()
        reasons[i] = str(rng.choice(RETURN_REASONS, p=weights))
    return reasons


def generate_shoe_orders(
    n_samples: int = 3000,
    seed: int = 42,
    id_prefix: str = "DH",
) -> pd.DataFrame:
    """Generate synthetic Vietnamese footwear orders with non-linear & interaction DGP."""
    rng = np.random.default_rng(seed)

    order_id = [f"{id_prefix}{i + 1:04d}" for i in range(n_samples)]
    order_month = rng.choice(
        MONTH_LABELS,
        size=n_samples,
        p=[0.13, 0.14, 0.15, 0.21, 0.22, 0.15],
    )
    shoe_type = rng.choice(
        SHOE_OPTIONS,
        size=n_samples,
        p=[0.34, 0.20, 0.16, 0.15, 0.15],
    )
    payment_method = rng.choice(
        PAYMENT_OPTIONS,
        size=n_samples,
        p=[0.58, 0.27, 0.15],
    )
    usual_size = rng.choice(
        TRAIN_SIZE_OPTIONS,
        size=n_samples,
        p=[0.07, 0.11, 0.16, 0.18, 0.18, 0.14, 0.10, 0.06],
    )

    # Size mismatch: ~74% exact, ~15% +-1, ~11% +-2..4 within [36, 43]
    delta_tier = rng.choice([0, 1, 2], size=n_samples, p=[0.74, 0.15, 0.11])
    sign = rng.choice([-1, 1], size=n_samples)
    large_mag = rng.choice([2, 3, 4], size=n_samples, p=[0.55, 0.30, 0.15])
    delta = np.where(
        delta_tier == 0,
        0,
        np.where(delta_tier == 1, sign, sign * large_mag),
    )
    out_of_bounds = (usual_size + delta < 36) | (usual_size + delta > 43)
    delta = np.where(out_of_bounds, -delta, delta)
    ordered_size = np.clip(usual_size + delta, 36, 43)
    size_diff = np.abs(ordered_size - usual_size)

    # Customer history (~10% brand-new with 0 past orders, ~90% with 1..29)
    no_history = rng.random(n_samples) < 0.10
    customer_past_orders = np.where(
        no_history, 0, rng.integers(1, 30, size=n_samples)
    )
    is_new_customer = (customer_past_orders <= 2).astype(int)

    # Bimodal Beta history rate, strictly 0.0 if 0 past orders, rounded BEFORE logit
    high_return_cluster = rng.random(n_samples) < 0.16
    raw_return_rate = np.where(
        high_return_cluster,
        rng.beta(4.0, 2.0, size=n_samples),
        rng.beta(1.5, 6.0, size=n_samples),
    )
    customer_return_rate = np.round(
        np.where(customer_past_orders == 0, 0.0, np.clip(raw_return_rate, 0.0, 1.0)),
        3,
    )

    same_model_prob = np.where(customer_past_orders >= 3, 0.30, 0.10)
    bought_same_model = np.where(
        customer_past_orders == 0, 0, rng.binomial(1, same_model_prob)
    )

    product_rating = np.round(
        np.clip(rng.normal(loc=4.3, scale=0.48, size=n_samples), 2.8, 5.0),
        1,
    )
    order_price = rng.integers(250_000, 3_500_001, size=n_samples)
    shipping_km = np.round(rng.exponential(scale=12.0, size=n_samples) + 1.0, 1)
    discount_pct = rng.choice(
        [0, 5, 10, 15, 20, 30],
        size=n_samples,
        p=[0.30, 0.20, 0.20, 0.15, 0.10, 0.05],
    )

    df = pd.DataFrame(
        {
            "order_id": order_id,
            "order_month": order_month,
            "shoe_type": shoe_type,
            "payment_method": payment_method,
            "ordered_size": ordered_size.astype(int),
            "usual_size": usual_size.astype(int),
            "size_diff": size_diff.astype(int),
            "customer_return_rate": customer_return_rate.astype(float),
            "customer_past_orders": customer_past_orders.astype(int),
            "order_price": order_price.astype(int),
            "shipping_km": shipping_km.astype(float),
            "discount_pct": discount_pct.astype(int),
            "is_new_customer": is_new_customer.astype(int),
            "product_rating": product_rating.astype(float),
            "bought_same_model": bought_same_model.astype(int),
        }
    )

    _, prob_return = compute_logit_and_prob(df)
    returned = rng.binomial(1, prob_return).astype(int)
    return_reason = _sample_return_reasons(
        rng=rng,
        returned=returned,
        size_diff=size_diff,
        product_rating=product_rating,
        payment_method=payment_method,
        discount_pct=discount_pct,
    )
    df["returned"] = returned
    df["return_reason"] = return_reason

    ordered_cols = ["order_id", "order_month"] + MODEL_FEATURES + ["returned", "return_reason"]
    return df[ordered_cols]


def generate_sample_20_orders(seed: int = 777) -> pd.DataFrame:
    """Create a rich 20-order batch sample (DH001..DH020) including 2 clear OOD cases."""
    rng = np.random.default_rng(seed)
    specs = [
        # Low-risk orders (6)
        ("T2", "Sandals", "EWallet", 38, 38, 0.04, 16, 420_000, 4.5, 0, 4.8, 1),
        ("T1", "Running", "BankTransfer", 41, 41, 0.06, 12, 1_150_000, 6.2, 5, 4.7, 1),
        ("T3", "Loafers", "EWallet", 40, 40, 0.08, 22, 980_000, 8.0, 0, 4.9, 1),
        ("T2", "Sneaker", "BankTransfer", 37, 37, 0.05, 19, 790_000, 5.4, 5, 4.6, 1),
        ("T6", "Sandals", "BankTransfer", 39, 39, 0.10, 9, 460_000, 9.5, 10, 4.5, 0),
        ("T1", "Running", "EWallet", 42, 42, 0.00, 0, 1_280_000, 7.1, 0, 4.8, 0),
        # Medium / near-threshold orders (6)
        ("T4", "Sneaker", "COD", 40, 39, 0.22, 4, 850_000, 15.0, 15, 4.1, 0),
        ("T3", "Boots", "BankTransfer", 38, 38, 0.28, 6, 1_650_000, 19.5, 15, 3.9, 0),
        ("T5", "Loafers", "COD", 41, 41, 0.18, 2, 1_120_000, 22.0, 10, 4.2, 0),
        ("T4", "Sandals", "COD", 37, 36, 0.19, 7, 520_000, 14.0, 10, 4.0, 1),
        ("T2", "Running", "COD", 42, 42, 0.34, 5, 1_340_000, 28.0, 20, 3.8, 0),
        ("T6", "Sneaker", "BankTransfer", 39, 40, 0.15, 10, 920_000, 11.5, 5, 4.3, 0),
        # High-risk orders (6)
        ("T5", "Boots", "COD", 41, 38, 0.72, 2, 1_890_000, 42.0, 30, 3.2, 0),
        ("T4", "Sneaker", "COD", 42, 40, 0.64, 1, 1_420_000, 36.5, 20, 3.4, 0),
        ("T5", "Boots", "COD", 39, 36, 0.58, 3, 2_250_000, 54.0, 20, 3.1, 0),
        ("T4", "Running", "COD", 37, 40, 0.48, 2, 1_560_000, 31.0, 15, 3.5, 0),
        ("T5", "Loafers", "COD", 43, 41, 0.81, 4, 2_450_000, 48.0, 30, 3.3, 0),
        ("T3", "Sneaker", "COD", 40, 38, 0.69, 1, 1_180_000, 62.0, 15, 3.0, 0),
        # 2 clear OOD orders (out-of-bounds price, distance, discount, size, rating, history logic)
        ("T5", "Boots", "COD", 44, 36, 0.88, 0, 5_500_000, 240.0, 50, 2.1, 0),
        ("T4", "Sandals", "COD", 35, 39, 0.65, 35, 150_000, 165.0, 45, 2.3, 0),
    ]

    # Deterministic tie-breaker shuffle of the 18 in-domain rows, keeping 2 OOD rows at DH019..DH020
    in_domain = specs[:18]
    perm = rng.permutation(len(in_domain))
    ordered_specs = [in_domain[i] for i in perm] + specs[18:]

    rows = []
    for idx, spec in enumerate(ordered_specs, start=1):
        (
            month,
            shoe,
            pay,
            ord_s,
            usu_s,
            ret_r,
            past_o,
            price,
            km,
            disc,
            rating,
            same_m,
        ) = spec
        rows.append(
            {
                "order_id": f"DH{idx:03d}",
                "order_month": month,
                "shoe_type": shoe,
                "payment_method": pay,
                "ordered_size": int(ord_s),
                "usual_size": int(usu_s),
                "size_diff": int(abs(ord_s - usu_s)),
                "customer_return_rate": float(ret_r),
                "customer_past_orders": int(past_o),
                "order_price": int(price),
                "shipping_km": float(km),
                "discount_pct": int(disc),
                "is_new_customer": int(past_o <= 2),
                "product_rating": float(rating),
                "bought_same_model": int(same_m),
            }
        )

    return pd.DataFrame(rows, columns=["order_id", "order_month"] + MODEL_FEATURES)
