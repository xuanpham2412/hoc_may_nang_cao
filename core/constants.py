"""Shared schemas, labels, aliases, presets, and domain constants for ShoeGuard."""

SHOE_OPTIONS = ["Sneaker", "Sandals", "Boots", "Loafers", "Running"]
SHOE_DISPLAY = {
    "Sneaker": "Sneaker (Giày thể thao)",
    "Sandals": "Sandals (Dép / Sandal)",
    "Boots": "Boots (Giày cổ cao)",
    "Loafers": "Loafers (Giày lười / Giày da)",
    "Running": "Running (Giày chạy bộ)",
}

SIZE_OPTIONS = [35, 36, 37, 38, 39, 40, 41, 42, 43, 44]
TRAIN_SIZE_OPTIONS = [36, 37, 38, 39, 40, 41, 42, 43]

PAYMENT_OPTIONS = ["COD", "BankTransfer", "EWallet"]
PAYMENT_DISPLAY = {
    "COD": "COD (Thanh toán khi nhận hàng)",
    "BankTransfer": "Chuyển khoản ngân hàng",
    "EWallet": "Ví điện tử",
}
PAYMENT_SHORT = {
    "COD": "COD",
    "BankTransfer": "Chuyển khoản",
    "EWallet": "Ví điện tử",
}

CAT_COLS = ["shoe_type", "payment_method"]
NUM_COLS = [
    "ordered_size",
    "usual_size",
    "size_diff",
    "customer_return_rate",
    "customer_past_orders",
    "order_price",
    "shipping_km",
    "discount_pct",
    "is_new_customer",
    "product_rating",
    "bought_same_model",
]
MODEL_FEATURES = CAT_COLS + NUM_COLS

METADATA_COLS = ["order_id", "order_month", "return_reason"]
TARGET_COL = "returned"

FEATURE_LABELS = {
    "shoe_type": "Loại giày",
    "payment_method": "Phương thức thanh toán",
    "ordered_size": "Size giày đặt mua",
    "usual_size": "Size thường sử dụng",
    "size_diff": "Chênh lệch size giày",
    "customer_return_rate": "Tỷ lệ hoàn trước đây",
    "customer_past_orders": "Số đơn đã mua trước đây",
    "order_price": "Giá trị đơn hàng",
    "shipping_km": "Khoảng cách giao hàng",
    "discount_pct": "Mức giảm giá",
    "is_new_customer": "Khách hàng mới (≤2 đơn)",
    "product_rating": "Đánh giá sản phẩm",
    "bought_same_model": "Đã mua cùng mẫu giày",
}

MODEL_CANDIDATE_ORDER = [
    "XGBoost",
    "LightGBM",
    "CatBoost",
    "Random Forest",
    "MLP",
    "Logistic Regression",
]

MODEL_DESCRIPTIONS = {
    "XGBoost": "Extreme Gradient Boosting (tối ưu Optuna)",
    "LightGBM": "Light Gradient Boosting Machine (tối ưu Optuna)",
    "CatBoost": "Categorical Boosting (hỗ trợ tốt biến phân loại)",
    "Random Forest": "Rừng ngẫu nhiên 300 cây quyết định",
    "MLP": "Mạng Nơ-ron Đa tầng (ReLU + Adam + Early Stopping)",
    "Logistic Regression": "Hồi quy Logistic (mô hình cơ sở tuyến tính)",
}

DISCRETE_DISCOUNT_SET = {0, 5, 10, 15, 20, 30}

RETURN_REASONS = [
    "Không vừa size",
    "Không đúng kỳ vọng",
    "Đổi ý",
    "Lỗi sản phẩm",
    "Khác",
]

MONTH_LABELS = ["T1", "T2", "T3", "T4", "T5", "T6"]

DEFAULT_TRAIN_BOUNDS = {
    "categorical_values": {
        "shoe_type": sorted(SHOE_OPTIONS),
        "payment_method": sorted(PAYMENT_OPTIONS),
        "discount_pct": [0, 5, 10, 15, 20, 30],
        "ordered_size": TRAIN_SIZE_OPTIONS,
        "usual_size": TRAIN_SIZE_OPTIONS,
    },
    "numeric": {
        "ordered_size": {"min": 36.0, "max": 43.0},
        "usual_size": {"min": 36.0, "max": 43.0},
        "size_diff": {"min": 0.0, "max": 4.0},
        "customer_return_rate": {"min": 0.0, "max": 0.99},
        "customer_past_orders": {"min": 0.0, "max": 29.0},
        "order_price": {"min": 250_000.0, "max": 3_500_000.0},
        "shipping_km": {"min": 1.0, "max": 105.0},
        "discount_pct": {"min": 0.0, "max": 30.0},
        "is_new_customer": {"min": 0.0, "max": 1.0},
        "product_rating": {"min": 2.8, "max": 5.0},
        "bought_same_model": {"min": 0.0, "max": 1.0},
    },
}

PRESET_CONFIGS = {
    "low": {
        "label": "Rủi ro Thấp",
        "description": "Khách quen mua đúng size Sandals (38=38), đã từng mua mẫu này, EWallet, tỷ lệ hoàn 5%, đánh giá 4.8★.",
        "shoe_type": "Sandals",
        "ordered_size": 38,
        "usual_size": 38,
        "payment_method": "EWallet",
        "customer_return_rate_pct": 5,
        "customer_past_orders": 15,
        "order_price": 550_000,
        "shipping_km": 5.0,
        "discount_pct": 0,
        "product_rating": 4.8,
        "bought_same_model": 1,
    },
    "near_threshold": {
        "label": "Đơn Cận ngưỡng",
        "description": "Đơn Sneaker thanh toán COD lệch 1 size (40 vs 39), giảm giá 15%, khách từng hoàn 22% — nằm sát ranh giới phân loại.",
        "shoe_type": "Sneaker",
        "ordered_size": 40,
        "usual_size": 39,
        "payment_method": "COD",
        "customer_return_rate_pct": 22,
        "customer_past_orders": 3,
        "order_price": 850_000,
        "shipping_km": 15.0,
        "discount_pct": 15,
        "product_rating": 4.1,
        "bought_same_model": 0,
    },
    "high": {
        "label": "Rủi ro Cao",
        "description": "Khách đặt size 41 (thường đi 36, lệch 5 size), Boots COD, lịch sử hoàn 75%, đánh giá 3.1★ — cảnh báo cao.",
        "shoe_type": "Boots",
        "ordered_size": 41,
        "usual_size": 36,
        "payment_method": "COD",
        "customer_return_rate_pct": 75,
        "customer_past_orders": 2,
        "order_price": 1_450_000,
        "shipping_km": 32.0,
        "discount_pct": 20,
        "product_rating": 3.1,
        "bought_same_model": 0,
    },
    "ood": {
        "label": "Thử nghiệm OOD",
        "description": "Đơn ngoài miền Train (5,5 triệu đ, 250 km, giảm 50%, 0 đơn trước nhưng hoàn 90%) — phơi bày cảnh báo OOD.",
        "shoe_type": "Boots",
        "ordered_size": 44,
        "usual_size": 36,
        "payment_method": "COD",
        "customer_return_rate_pct": 90,
        "customer_past_orders": 0,
        "order_price": 5_500_000,
        "shipping_km": 250.0,
        "discount_pct": 50,
        "product_rating": 2.1,
        "bought_same_model": 0,
    },
}

CSV_COLUMN_ALIASES = {
    "mã đơn": "order_id",
    "ma_don": "order_id",
    "order_id": "order_id",
    "tháng": "order_month",
    "order_month": "order_month",
    "loại giày": "shoe_type",
    "loại sản phẩm": "shoe_type",
    "sản phẩm": "shoe_type",
    "shoe_type": "shoe_type",
    "size": "ordered_size",
    "size giày": "ordered_size",
    "cỡ giày": "ordered_size",
    "size giày đặt mua": "ordered_size",
    "ordered_size": "ordered_size",
    "size thường sử dụng": "usual_size",
    "size thường dùng": "usual_size",
    "usual_size": "usual_size",
    "chênh lệch size": "size_diff",
    "chênh lệch size giày": "size_diff",
    "size_diff": "size_diff",
    "hình thức thanh toán": "payment_method",
    "phương thức thanh toán": "payment_method",
    "payment_method": "payment_method",
    "tỷ lệ hoàn trước đây (%)": "customer_return_rate",
    "tỷ lệ hoàn trước đây của khách (%)": "customer_return_rate",
    "tỷ lệ từng hoàn trả (%)": "customer_return_rate",
    "tỷ lệ hoàn trước đây": "customer_return_rate",
    "customer_return_rate": "customer_return_rate",
    "số đơn khách đã mua trước đó": "customer_past_orders",
    "số đơn đã mua trước đó": "customer_past_orders",
    "số đơn đã mua trước đây": "customer_past_orders",
    "customer_past_orders": "customer_past_orders",
    "giá trị đơn hàng (vnđ)": "order_price",
    "giá sản phẩm (vnđ)": "order_price",
    "giá trị đơn hàng": "order_price",
    "order_price": "order_price",
    "khoảng cách giao hàng (km)": "shipping_km",
    "khoảng cách giao (km)": "shipping_km",
    "shipping_km": "shipping_km",
    "mức giảm giá (%)": "discount_pct",
    "mức giảm giá": "discount_pct",
    "discount_pct": "discount_pct",
    "khách mới (1=có, 0=không)": "is_new_customer",
    "khách hàng mới": "is_new_customer",
    "loại khách hàng": "is_new_customer",
    "is_new_customer": "is_new_customer",
    "đánh giá sản phẩm": "product_rating",
    "product_rating": "product_rating",
    "đã mua cùng mẫu giày": "bought_same_model",
    "đã mua cùng mẫu": "bought_same_model",
    "bought_same_model": "bought_same_model",
    "returned": "returned",
    "return_reason": "return_reason",
    "nguyên nhân hoàn trả": "return_reason",
}

LEGACY_9_COLUMNS = [
    "shoe_type",
    "size",
    "payment_method",
    "customer_return_rate",
    "customer_past_orders",
    "order_price",
    "shipping_km",
    "discount_pct",
    "is_new_customer",
]
