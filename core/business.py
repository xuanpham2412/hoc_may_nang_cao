"""Business logic, formatting, domain warnings, OOD guardrails, batch I/O, and ROI simulation."""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
import pandas as pd

from core.constants import (
    CSV_COLUMN_ALIASES,
    DEFAULT_TRAIN_BOUNDS,
    DISCRETE_DISCOUNT_SET,
    MODEL_FEATURES,
    PAYMENT_OPTIONS,
    PAYMENT_SHORT,
    SHOE_OPTIONS,
)

MAX_UPLOAD_ROWS = 10_000
DEFAULT_LEGACY_PRODUCT_RATING = 4.2
DEFAULT_LEGACY_BOUGHT_SAME_MODEL = 0

SHOE_VALUE_ALIASES = {
    "giày thể thao": "Sneaker",
    "giày thể thao (sneaker)": "Sneaker",
    "sneaker (giày thể thao)": "Sneaker",
    "sneaker": "Sneaker",
    "dép/sandal": "Sandals",
    "dép / sandal": "Sandals",
    "sandals (dép / sandal)": "Sandals",
    "sandal": "Sandals",
    "sandals": "Sandals",
    "dép": "Sandals",
    "bốt": "Boots",
    "giày cổ cao": "Boots",
    "boots (giày cổ cao)": "Boots",
    "boots": "Boots",
    "giày lười": "Loafers",
    "giày da": "Loafers",
    "giày da / giày lười": "Loafers",
    "giày lười / giày da": "Loafers",
    "loafers (giày lười / giày da)": "Loafers",
    "loafers": "Loafers",
    "giày chạy bộ": "Running",
    "running (giày chạy bộ)": "Running",
    "running": "Running",
}

PAYMENT_VALUE_ALIASES = {
    "thanh toán khi nhận hàng": "COD",
    "thanh toán khi nhận hàng (cod)": "COD",
    "cod (thanh toán khi nhận hàng)": "COD",
    "cod (nhận hàng)": "COD",
    "cod": "COD",
    "chuyển khoản ngân hàng": "BankTransfer",
    "chuyển khoản": "BankTransfer",
    "banktransfer": "BankTransfer",
    "bank transfer": "BankTransfer",
    "ví điện tử": "EWallet",
    "ewallet": "EWallet",
    "e-wallet": "EWallet",
}

BINARY_TRUE_ALIASES = {"có", "co", "khách mới", "khach moi", "đã mua", "đã từng mua", "đúng", "true", "1"}
BINARY_FALSE_ALIASES = {"không", "khong", "khách cũ", "khach cu", "chưa mua", "chưa từng mua", "sai", "false", "0"}

PERCENT_RATE_HEADERS = {
    "tỷ lệ hoàn trước đây (%)",
    "tỷ lệ hoàn trước đây của khách (%)",
    "tỷ lệ từng hoàn trả (%)",
}


def format_vnd(value: float | int) -> str:
    """Format numeric VND amount with dot thousands separator."""
    return f"{float(value):,.0f} ₫".replace(",", ".")


def format_vn_int(value: float | int) -> str:
    """Format integer with dot thousands separator."""
    return f"{int(round(float(value))):,}".replace(",", ".")


def row_to_dict(row: pd.DataFrame | pd.Series | Mapping[str, Any]) -> dict[str, Any]:
    """Convert a 1-row DataFrame, Series, or Mapping into a plain dict."""
    if isinstance(row, pd.DataFrame):
        if row.empty:
            raise ValueError("Dữ liệu đơn hàng rỗng.")
        return row.iloc[0].to_dict()
    if isinstance(row, pd.Series):
        return row.to_dict()
    return dict(row)


def format_feature_value(key: str, val: Any) -> str:
    """Format a raw feature value into readable Vietnamese display text."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    if key == "customer_return_rate":
        return f"{float(val) * 100:.1f}%"
    if key == "order_price":
        return format_vnd(float(val))
    if key == "shipping_km":
        return f"{float(val):g} km"
    if key == "discount_pct":
        return f"{int(round(float(val)))}%"
    if key == "customer_past_orders":
        return f"{int(round(float(val)))} đơn"
    if key in {"ordered_size", "usual_size", "size"}:
        return f"Size {int(round(float(val)))}"
    if key == "size_diff":
        diff_int = int(round(float(val)))
        return "0 size (đúng size)" if diff_int == 0 else f"Lệch {diff_int} size"
    if key == "is_new_customer":
        return "Có (≤2 đơn)" if int(round(float(val))) == 1 else "Không (>2 đơn)"
    if key == "bought_same_model":
        return "Đã từng mua" if int(round(float(val))) == 1 else "Chưa từng mua"
    if key == "product_rating":
        return f"{float(val):.1f} ★"
    if key == "payment_method":
        return PAYMENT_SHORT.get(str(val), str(val))
    return str(val)


def _safe_float(data: Mapping[str, Any], key: str, default: float) -> float:
    val = data.get(key, default)
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return default
    return float(val)


def extract_order_warnings(row_dict: pd.DataFrame | pd.Series | Mapping[str, Any]) -> dict[str, list[str]]:
    """Extract Vietnamese risk and protective domain signals for a single order."""
    data = row_to_dict(row_dict)
    ordered_size = _safe_float(data, "ordered_size", _safe_float(data, "size", 39.0))
    usual_size = _safe_float(data, "usual_size", ordered_size)
    size_diff = _safe_float(data, "size_diff", abs(ordered_size - usual_size))
    return_rate = _safe_float(data, "customer_return_rate", 0.0)
    past_orders = int(round(_safe_float(data, "customer_past_orders", 0.0)))
    is_new = int(round(_safe_float(data, "is_new_customer", float(past_orders <= 2))))
    payment_method = str(data.get("payment_method", ""))
    product_rating = _safe_float(data, "product_rating", DEFAULT_LEGACY_PRODUCT_RATING)
    discount_pct = _safe_float(data, "discount_pct", 0.0)
    shipping_km = _safe_float(data, "shipping_km", 0.0)
    bought_same_model = int(round(_safe_float(data, "bought_same_model", 0.0)))

    risk_factors: list[str] = []
    protective_factors: list[str] = []

    if size_diff >= 1:
        diff_int = int(round(size_diff))
        if "ordered_size" in data and "usual_size" in data:
            risk_factors.append(
                f"Size đặt mua ({int(round(ordered_size))}) lệch {diff_int} size so với size thường dùng ({int(round(usual_size))})."
            )
        else:
            risk_factors.append(
                f"Size đặt mua lệch {diff_int} size so với size thường dùng."
            )
    else:
        protective_factors.append("Size đặt mua khớp đúng size thường dùng của khách.")

    if return_rate >= 0.45:
        risk_factors.append(f"Tỷ lệ hoàn trả trong lịch sử cao ({return_rate:.0%}).")
    elif return_rate >= 0.25:
        risk_factors.append(f"Tỷ lệ hoàn trả lịch sử ở mức cần lưu ý ({return_rate:.0%}).")
    elif return_rate <= 0.15 and past_orders >= 3:
        protective_factors.append(
            f"Khách quen ({past_orders} đơn) có tỷ lệ hoàn thấp ({return_rate:.0%})."
        )

    if payment_method == "COD":
        risk_factors.append("Đơn sử dụng phương thức thanh toán COD.")
    elif payment_method:
        label = PAYMENT_SHORT.get(payment_method, payment_method)
        protective_factors.append(f"Thanh toán trả trước ({label}), mức cam kết nhận hàng cao hơn.")

    if is_new == 1:
        risk_factors.append("Khách hàng mới (≤2 đơn trước đó), độ bất định cao hơn.")

    if product_rating < 3.8:
        risk_factors.append(f"Đánh giá sản phẩm chưa cao ({product_rating:.1f}★).")
    elif product_rating >= 4.4:
        protective_factors.append(f"Sản phẩm được đánh giá tích cực ({product_rating:.1f}★).")

    if discount_pct >= 20:
        risk_factors.append(
            f"Mức giảm giá cao ({int(round(discount_pct))}%), dễ phát sinh mua ngẫu hứng."
        )

    if shipping_km >= 50:
        risk_factors.append(f"Khoảng cách giao hàng xa ({shipping_km:g} km).")

    if bought_same_model == 1:
        protective_factors.append("Khách đã từng mua cùng mẫu giày này trước đây.")

    return {
        "risk_factors": risk_factors,
        "protective_factors": protective_factors,
    }


def risk_level_and_action(
    prob: float,
    row_dict: pd.DataFrame | pd.Series | Mapping[str, Any] | None = None,
) -> tuple[str, str, str, str]:
    """Map predicted probability and order context to risk tier, colors, and safe operational advice."""
    data = row_to_dict(row_dict) if row_dict is not None else {}
    ordered_size = _safe_float(data, "ordered_size", _safe_float(data, "size", 39.0))
    usual_size = _safe_float(data, "usual_size", ordered_size)
    size_diff = _safe_float(data, "size_diff", abs(ordered_size - usual_size))
    payment_method = str(data.get("payment_method", ""))

    if prob >= 0.65:
        if size_diff >= 1:
            action = (
                "Ưu tiên gọi xác nhận chiều dài bàn chân và bảng quy đổi size trước khi đóng gói; "
                "nếu khách đặt COD, xác nhận lại nhu cầu nhận hàng (không tự động chặn đơn)."
            )
        elif payment_method == "COD":
            action = (
                "Liên hệ xác nhận lại mẫu giày, size và thời gian nhận đơn COD trước khi xuất kho; "
                "nhắc rõ chính sách đổi trả (không tự động từ chối đơn)."
            )
        else:
            action = (
                "Liên hệ xác nhận lại size, mẫu sản phẩm và kỳ vọng sử dụng trước khi đóng gói "
                "(hỗ trợ tư vấn chủ động, không tự động chặn đơn)."
            )
        return ("Cao", "#b42318", "#fff0ee", action)

    if prob >= 0.35:
        if size_diff >= 1:
            action = (
                "Nhắn tin hoặc gọi nhanh kiểm tra lại size đặt so với size thường dùng và gửi bảng đo chân; "
                "nhắc rõ chính sách hỗ trợ đổi size."
            )
        else:
            action = "Xác nhận lại thông tin giao hàng và nhắc rõ chính sách đổi size trước khi giao."
        return ("Trung bình", "#a15c00", "#fff6e5", action)

    return (
        "Thấp",
        "#087443",
        "#eaf8f0",
        "Xử lý và đóng gói theo quy trình giao hàng tiêu chuẩn (không cần can thiệp bổ sung).",
    )


def _get_bound(num_bounds: Mapping[str, Any], key: str, default_min: float, default_max: float) -> tuple[float, float]:
    default_entry = DEFAULT_TRAIN_BOUNDS["numeric"].get(key, {})
    entry = num_bounds.get(key, default_entry)
    return (
        float(entry.get("min", default_min)),
        float(entry.get("max", default_max)),
    )


def detect_ood(
    row: pd.DataFrame | pd.Series | Mapping[str, Any],
    train_bounds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Check whether a single order falls outside training domain bounds or contains logical contradictions."""
    data = row_to_dict(row)
    bounds = train_bounds or DEFAULT_TRAIN_BOUNDS
    num_bounds = bounds.get("numeric", DEFAULT_TRAIN_BOUNDS["numeric"])
    cat_bounds = bounds.get("categorical_values", DEFAULT_TRAIN_BOUNDS["categorical_values"])

    warnings_list: list[str] = []
    notes_list: list[str] = []

    price = float(data["order_price"])
    price_min, price_max = _get_bound(num_bounds, "order_price", 250_000.0, 3_500_000.0)
    if price < price_min or price > price_max:
        warnings_list.append(
            f"Giá trị đơn hàng ({format_vnd(price)}) ngoài miền Train [{format_vnd(price_min)}, {format_vnd(price_max)}]."
        )

    km = float(data["shipping_km"])
    km_min, km_max = _get_bound(num_bounds, "shipping_km", 1.0, 105.0)
    if km < km_min or km > km_max:
        warnings_list.append(
            f"Khoảng cách giao ({km:g} km) ngoài miền Train [{km_min:g} km, {km_max:g} km]."
        )

    disc = float(data["discount_pct"])
    disc_min, disc_max = _get_bound(num_bounds, "discount_pct", 0.0, 30.0)
    if disc < disc_min or disc > disc_max:
        warnings_list.append(
            f"Mức giảm giá ({disc:g}%) ngoài miền Train [{disc_min:g}%, {disc_max:g}%]."
        )
    elif int(round(disc)) not in DISCRETE_DISCOUNT_SET or not np.isclose(disc, round(disc)):
        notes_list.append(
            f"Mức giảm giá {disc:g}% không nằm trong tập rời rạc của bộ sinh {{0, 5, 10, 15, 20, 30}}%."
        )

    past_orders = int(round(float(data["customer_past_orders"])))
    past_min, past_max = _get_bound(num_bounds, "customer_past_orders", 0.0, 29.0)
    if past_orders < past_min or past_orders > past_max:
        warnings_list.append(
            f"Số đơn đã mua trước đó ({past_orders}) ngoài miền Train [{int(past_min)}, {int(past_max)}]."
        )

    ret_rate = float(data["customer_return_rate"])
    if ret_rate < 0.0 or ret_rate > 1.0:
        warnings_list.append(f"Tỷ lệ hoàn lịch sử ({ret_rate:.1%}) ngoài khoảng hợp lệ [0%, 100%].")

    ordered_size = float(data.get("ordered_size", data.get("size", 39.0)))
    ord_min, ord_max = _get_bound(num_bounds, "ordered_size", 36.0, 43.0)
    if ordered_size < ord_min or ordered_size > ord_max:
        warnings_list.append(
            f"Size đặt mua ({ordered_size:g}) ngoài miền Train [{ord_min:g}, {ord_max:g}]."
        )

    if "usual_size" in data:
        usual_size = float(data["usual_size"])
        usu_min, usu_max = _get_bound(num_bounds, "usual_size", 36.0, 43.0)
        if usual_size < usu_min or usual_size > usu_max:
            warnings_list.append(
                f"Size thường dùng ({usual_size:g}) ngoài miền Train [{usu_min:g}, {usu_max:g}]."
            )
    else:
        usual_size = ordered_size

    size_diff = float(data.get("size_diff", abs(ordered_size - usual_size)))
    diff_min, diff_max = _get_bound(num_bounds, "size_diff", 0.0, 4.0)
    if size_diff < diff_min or size_diff > diff_max:
        warnings_list.append(
            f"Chênh lệch size ({size_diff:g}) ngoài miền Train [{diff_min:g}, {diff_max:g}]."
        )
    if not np.isclose(size_diff, abs(ordered_size - usual_size)):
        warnings_list.append(
            f"Mâu thuẫn logic: size_diff ({size_diff:g}) khác |ordered_size - usual_size| ({abs(ordered_size - usual_size):g})."
        )

    if "product_rating" in data:
        rating = float(data["product_rating"])
        rat_min, rat_max = _get_bound(num_bounds, "product_rating", 2.8, 5.0)
        if rating < rat_min or rating > rat_max:
            warnings_list.append(
                f"Đánh giá sản phẩm ({rating:.1f}★) ngoài miền Train [{rat_min:.1f}★, {rat_max:.1f}★]."
            )

    bought_same = int(round(float(data.get("bought_same_model", 0))))
    if past_orders == 0 and ret_rate > 0:
        warnings_list.append(
            f"Mâu thuẫn logic: Số đơn trước = 0 nhưng tỷ lệ hoàn lịch sử = {ret_rate:.1%} (> 0%)."
        )
    if past_orders == 0 and bought_same == 1:
        warnings_list.append(
            "Mâu thuẫn logic: Số đơn trước = 0 nhưng ghi nhận đã từng mua cùng mẫu giày."
        )

    allowed_shoes = set(cat_bounds.get("shoe_type", SHOE_OPTIONS))
    allowed_payments = set(cat_bounds.get("payment_method", PAYMENT_OPTIONS))
    if str(data["shoe_type"]) not in allowed_shoes:
        warnings_list.append(f"Loại giày '{data['shoe_type']}' không xuất hiện trong Train.")
    if str(data["payment_method"]) not in allowed_payments:
        warnings_list.append(f"Thanh toán '{data['payment_method']}' không xuất hiện trong Train.")

    is_ood = len(warnings_list) > 0
    if is_ood:
        summary = "Ngoài miền Train (OOD)"
    elif notes_list:
        summary = "Khác mức rời rạc"
    else:
        summary = "Trong miền Train"

    return {
        "is_ood": is_ood,
        "warnings": warnings_list,
        "notes": notes_list,
        "summary": summary,
    }


def detect_ood_batch(
    features_df: pd.DataFrame,
    train_bounds: Mapping[str, Any] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Vectorized OOD check on a validated feature DataFrame; returns (mask, labels)."""
    bounds = train_bounds or DEFAULT_TRAIN_BOUNDS
    num_bounds = bounds.get("numeric", DEFAULT_TRAIN_BOUNDS["numeric"])
    cat_bounds = bounds.get("categorical_values", DEFAULT_TRAIN_BOUNDS["categorical_values"])

    price_min, price_max = _get_bound(num_bounds, "order_price", 250_000.0, 3_500_000.0)
    km_min, km_max = _get_bound(num_bounds, "shipping_km", 1.0, 105.0)
    disc_min, disc_max = _get_bound(num_bounds, "discount_pct", 0.0, 30.0)
    past_min, past_max = _get_bound(num_bounds, "customer_past_orders", 0.0, 29.0)
    ord_min, ord_max = _get_bound(num_bounds, "ordered_size", 36.0, 43.0)
    usu_min, usu_max = _get_bound(num_bounds, "usual_size", 36.0, 43.0)
    diff_min, diff_max = _get_bound(num_bounds, "size_diff", 0.0, 4.0)
    rat_min, rat_max = _get_bound(num_bounds, "product_rating", 2.8, 5.0)

    price = features_df["order_price"].astype(float)
    km = features_df["shipping_km"].astype(float)
    disc = features_df["discount_pct"].astype(float)
    past = features_df["customer_past_orders"].astype(float)
    ret = features_df["customer_return_rate"].astype(float)
    ord_size = (
        features_df["ordered_size"]
        if "ordered_size" in features_df
        else features_df["size"]
    ).astype(float)
    usu_size = (
        features_df["usual_size"].astype(float)
        if "usual_size" in features_df
        else ord_size
    )
    size_diff = (
        features_df["size_diff"].astype(float)
        if "size_diff" in features_df
        else (ord_size - usu_size).abs()
    )
    rating = (
        features_df["product_rating"].astype(float)
        if "product_rating" in features_df
        else pd.Series(DEFAULT_LEGACY_PRODUCT_RATING, index=features_df.index)
    )
    bought_same = (
        features_df["bought_same_model"].astype(float)
        if "bought_same_model" in features_df
        else pd.Series(0.0, index=features_df.index)
    )

    allowed_shoes = set(cat_bounds.get("shoe_type", SHOE_OPTIONS))
    allowed_payments = set(cat_bounds.get("payment_method", PAYMENT_OPTIONS))

    cond_price = (price < price_min) | (price > price_max)
    cond_km = (km < km_min) | (km > km_max)
    cond_disc = (disc < disc_min) | (disc > disc_max)
    cond_past = (past < past_min) | (past > past_max)
    cond_size = (
        (ord_size < ord_min)
        | (ord_size > ord_max)
        | (usu_size < usu_min)
        | (usu_size > usu_max)
        | (size_diff < diff_min)
        | (size_diff > diff_max)
    )
    cond_rating = (rating < rat_min) | (rating > rat_max)
    cond_cat = (~features_df["shoe_type"].astype(str).isin(allowed_shoes)) | (
        ~features_df["payment_method"].astype(str).isin(allowed_payments)
    )
    cond_logic = ((past == 0) & ((ret > 0) | (bought_same == 1))) | (
        ~np.isclose(size_diff, (ord_size - usu_size).abs())
    )

    is_ood_mask = (
        cond_price
        | cond_km
        | cond_disc
        | cond_past
        | cond_size
        | cond_rating
        | cond_cat
        | cond_logic
    )

    labels: list[str] = []
    for i in range(len(features_df)):
        if not is_ood_mask.iloc[i]:
            labels.append("Trong miền")
            continue
        reasons: list[str] = []
        if cond_price.iloc[i]:
            reasons.append("Giá")
        if cond_km.iloc[i]:
            reasons.append("Km")
        if cond_disc.iloc[i]:
            reasons.append("Giảm giá")
        if cond_past.iloc[i]:
            reasons.append("Số đơn")
        if cond_size.iloc[i]:
            reasons.append("Size")
        if cond_rating.iloc[i]:
            reasons.append("Đánh giá")
        if cond_cat.iloc[i]:
            reasons.append("Danh mục")
        if cond_logic.iloc[i]:
            reasons.append("Logic 0-đơn/Size")
        labels.append("OOD (" + ", ".join(reasons) + ")")

    return is_ood_mask.to_numpy(), labels


def _check_duplicate_aliases(columns: list[Any]) -> None:
    normalized = [
        CSV_COLUMN_ALIASES.get(str(col).strip().lower(), str(col).strip().lower())
        for col in columns
    ]
    if len(normalized) != len(set(normalized)):
        raise ValueError(
            "File có tiêu đề trùng (hoặc hai tên cột cùng trỏ tới một đặc trưng). Hãy giữ một cột cho mỗi thông tin."
        )


def read_orders_file(uploaded_file: Any) -> pd.DataFrame:
    """Read uploaded orders from CSV (UTF-8-SIG/UTF-8) or Excel (.xlsx/.xls) with header alias checks."""
    if isinstance(uploaded_file, (str, Path)):
        path = Path(uploaded_file)
        suffix = path.suffix.lower()
        raw_bytes = path.read_bytes()
    else:
        name = str(getattr(uploaded_file, "name", "") or "")
        suffix = Path(name).suffix.lower()
        if hasattr(uploaded_file, "getvalue"):
            raw_bytes = uploaded_file.getvalue()
        else:
            if hasattr(uploaded_file, "seek"):
                uploaded_file.seek(0)
            raw_bytes = uploaded_file.read()

    is_excel = suffix in {".xlsx", ".xls", ".xlsm"} or raw_bytes[:4] == b"PK\x03\x04"
    if is_excel:
        df = pd.read_excel(io.BytesIO(raw_bytes), engine="openpyxl")
        _check_duplicate_aliases(list(df.columns))
        return df

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "Không giải mã được file CSV theo UTF-8/UTF-8-SIG. Hãy lưu lại file dưới dạng UTF-8 CSV hoặc Excel (.xlsx)."
        ) from exc

    header = next(csv.reader(io.StringIO(text)), [])
    _check_duplicate_aliases(header)
    return pd.read_csv(io.StringIO(text))


read_orders_csv = read_orders_file


def _normalize_binary_series(series: pd.Series) -> pd.Series:
    def _convert(value: Any) -> Any:
        if pd.isna(value):
            return value
        if isinstance(value, (bool, np.bool_)):
            return int(value)
        cleaned = str(value).strip().lower()
        if cleaned in BINARY_TRUE_ALIASES:
            return 1
        if cleaned in BINARY_FALSE_ALIASES:
            return 0
        return value

    return series.map(_convert)


def _fill_optional_columns(prepared: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Fill optional/legacy columns cleanly and return human-readable notes."""
    df = prepared.copy()
    notes: list[str] = list(prepared.attrs.get("notes", []))
    auto_filled: list[str] = list(prepared.attrs.get("auto_filled_columns", []))

    if "ordered_size" not in df.columns and "size" in df.columns:
        df["ordered_size"] = df["size"]

    if "ordered_size" in df.columns and "usual_size" not in df.columns:
        df["usual_size"] = df["ordered_size"]
        if "size_diff" not in df.columns:
            df["size_diff"] = 0
            auto_filled.extend(["usual_size", "size_diff"])
        else:
            auto_filled.append("usual_size")
        msg = (
            "Không có cột `usual_size` (schema 9 cột cũ): hệ thống tự đặt `usual_size = ordered_size` "
            "và `size_diff = 0`."
        )
        if msg not in notes:
            notes.append(msg)

    if "ordered_size" in df.columns and "usual_size" in df.columns and "size_diff" not in df.columns:
        ord_num = pd.to_numeric(df["ordered_size"], errors="coerce")
        usu_num = pd.to_numeric(df["usual_size"], errors="coerce")
        df["size_diff"] = (ord_num - usu_num).abs()
        auto_filled.append("size_diff")
        msg = "Không có cột `size_diff`: hệ thống tự tính `|ordered_size - usual_size|`."
        if msg not in notes:
            notes.append(msg)

    if "customer_past_orders" in df.columns and "is_new_customer" not in df.columns:
        past_num = pd.to_numeric(df["customer_past_orders"], errors="coerce")
        df["is_new_customer"] = np.where(past_num.notna(), (past_num <= 2).astype(int), np.nan)
        auto_filled.append("is_new_customer")
        msg = "Không có cột `is_new_customer`: hệ thống tự suy ra `1` khi số đơn trước ≤ 2, ngược lại `0`."
        if msg not in notes:
            notes.append(msg)

    if "ordered_size" in df.columns and "product_rating" not in df.columns:
        df["product_rating"] = DEFAULT_LEGACY_PRODUCT_RATING
        auto_filled.append("product_rating")
        msg = (
            f"Không có cột `product_rating`: hệ thống tự điền mặc định {DEFAULT_LEGACY_PRODUCT_RATING:.1f}★."
        )
        if msg not in notes:
            notes.append(msg)

    if "ordered_size" in df.columns and "bought_same_model" not in df.columns:
        df["bought_same_model"] = DEFAULT_LEGACY_BOUGHT_SAME_MODEL
        auto_filled.append("bought_same_model")
        msg = (
            "Không có cột `bought_same_model`: hệ thống tự điền mặc định 0 (chưa từng mua cùng mẫu)."
        )
        if msg not in notes:
            notes.append(msg)

    df.attrs["notes"] = notes
    df.attrs["auto_filled_columns"] = list(dict.fromkeys(auto_filled))
    return df, notes


def prepare_uploaded_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize English/Vietnamese headers, legacy 9-column schema, and categorical/binary values."""
    renamed: dict[Any, str] = {}
    rate_is_percent = False
    for column in df.columns:
        clean_column = str(column).strip().lower()
        canonical = CSV_COLUMN_ALIASES.get(clean_column, clean_column)
        renamed[column] = canonical
        if clean_column in PERCENT_RATE_HEADERS or (
            canonical == "customer_return_rate" and "(%)" in clean_column
        ):
            rate_is_percent = True

    prepared = df.rename(columns=renamed).copy()
    if prepared.columns.duplicated().any():
        raise ValueError(
            "Tên cột bị trùng sau khi đổi tên. Chỉ dùng một tên cho mỗi đặc trưng."
        )

    if "customer_return_rate" in prepared:
        rate_values = pd.to_numeric(prepared["customer_return_rate"], errors="coerce")
        prepared["customer_return_rate"] = rate_values / 100.0 if rate_is_percent else rate_values

    if "shoe_type" in prepared:
        prepared["shoe_type"] = prepared["shoe_type"].map(
            lambda value: value
            if pd.isna(value)
            else SHOE_VALUE_ALIASES.get(str(value).strip().lower(), str(value).strip())
        )
    if "payment_method" in prepared:
        prepared["payment_method"] = prepared["payment_method"].map(
            lambda value: value
            if pd.isna(value)
            else PAYMENT_VALUE_ALIASES.get(str(value).strip().lower(), str(value).strip())
        )
    if "is_new_customer" in prepared:
        prepared["is_new_customer"] = _normalize_binary_series(prepared["is_new_customer"])
    if "bought_same_model" in prepared:
        prepared["bought_same_model"] = _normalize_binary_series(prepared["bought_same_model"])

    prepared, _ = _fill_optional_columns(prepared)
    return prepared


def validate_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Validate uploaded orders against the 13-feature ShoeGuard schema and preserve auto-fill notes."""
    work_df, notes = _fill_optional_columns(df)
    missing = [col for col in MODEL_FEATURES if col not in work_df.columns]
    if missing:
        raise ValueError("File thiếu cột bắt buộc: " + ", ".join(missing))
    if work_df.empty:
        raise ValueError("File chưa có dòng dữ liệu đơn hàng.")
    if len(work_df) > MAX_UPLOAD_ROWS:
        raise ValueError(f"Mỗi file chỉ nhận tối đa {format_vn_int(MAX_UPLOAD_ROWS)} dòng.")

    features = work_df.loc[:, MODEL_FEATURES].copy()
    for name, allowed in {
        "shoe_type": SHOE_OPTIONS,
        "payment_method": PAYMENT_OPTIONS,
    }.items():
        features[name] = features[name].astype("string").str.strip()
        if not features[name].isin(allowed).all():
            raise ValueError(
                f"Cột {name} có giá trị trống hoặc không hợp lệ. Chỉ nhận: {', '.join(allowed)}."
            )

    bounds: dict[str, tuple[float, float]] = {
        "ordered_size": (34, 46),
        "usual_size": (34, 46),
        "size_diff": (0, 12),
        "customer_return_rate": (0, 1),
        "customer_past_orders": (0, 200),
        "order_price": (100_000, 20_000_000),
        "shipping_km": (0.1, 2_000),
        "discount_pct": (0, 90),
        "is_new_customer": (0, 1),
        "product_rating": (1.0, 5.0),
        "bought_same_model": (0, 1),
    }
    int_columns = {
        "ordered_size",
        "usual_size",
        "size_diff",
        "customer_past_orders",
        "is_new_customer",
        "bought_same_model",
    }

    for name, (low, high) in bounds.items():
        values = pd.to_numeric(features[name], errors="coerce")
        arr = values.to_numpy(dtype=float)
        if not np.isfinite(arr).all() or not values.between(low, high).all():
            extra_hint = (
                " Tỷ lệ tiếng Anh customer_return_rate dùng 0..1; cột có (%) dùng 0..100."
                if name == "customer_return_rate"
                else ""
            )
            raise ValueError(
                f"Cột {name} phải đủ số hữu hạn trong khoảng [{low}, {high}].{extra_hint}"
            )
        if name in int_columns and not np.isclose(values, values.round()).all():
            raise ValueError(f"Cột {name} phải là số nguyên.")
        features[name] = values.round().astype(int) if name in int_columns else values.astype(float)

    expected_diff = (features["ordered_size"] - features["usual_size"]).abs()
    if not expected_diff.eq(features["size_diff"]).all():
        raise ValueError(
            "Cột size_diff phải bằng |ordered_size - usual_size|."
        )

    expected_new = (features["customer_past_orders"] <= 2).astype(int)
    if not expected_new.eq(features["is_new_customer"]).all():
        raise ValueError(
            "Khách mới (`is_new_customer`) phải bằng 1 khi số đơn trước ≤ 2, ngược lại bằng 0."
        )

    features.attrs["notes"] = notes
    features.attrs["auto_filled_columns"] = list(work_df.attrs.get("auto_filled_columns", []))
    return features


def validate_orders_with_notes(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate orders and explicitly return `(features_df, notes)`."""
    features = validate_orders(df)
    return features, list(features.attrs.get("notes", []))


def export_batch_excel(df_out: pd.DataFrame) -> bytes:
    """Export batch prediction results to a styled `.xlsx` workbook in memory."""
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Du_doan_hoan_don"

    headers = list(df_out.columns)
    ws.append(headers)

    header_fill = PatternFill(start_color="0F4C5C", end_color="0F4C5C", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)
    thin_side = Side(border_style="thin", color="D0D7DE")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    for col_idx in range(1, len(headers) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = header_align
        cell.border = cell_border
    ws.row_dimensions[1].height = 28

    for row_vals in df_out.itertuples(index=False, name=None):
        clean_vals = [
            None if pd.isna(val) else (val.item() if hasattr(val, "item") else val)
            for val in row_vals
        ]
        ws.append(clean_vals)

    body_font = Font(name="Calibri", size=10.5)
    body_align = Alignment(vertical="center")
    for row_idx in range(2, len(df_out) + 2):
        for col_idx in range(1, len(headers) + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            cell.font = body_font
            cell.alignment = body_align
            cell.border = cell_border

    for col_idx, col_name in enumerate(headers, start=1):
        series = df_out[col_name]
        max_len = len(str(col_name))
        if not series.empty:
            lengths = [len(str(v)) for v in series.tolist() if pd.notna(v)]
            if lengths:
                max_len = max(max_len, max(lengths))
        ws.column_dimensions[get_column_letter(col_idx)].width = min(max(max_len + 4, 12), 48)

    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:{get_column_letter(max(1, len(headers)))}{max(1, len(df_out) + 1)}"

    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()


def simulate_business_roi(
    monthly_orders: float,
    base_return_rate_pct: float,
    assumed_reduction_pct: float,
    cost_per_return_vnd: float,
    intervention_cost_per_alert_vnd: float = 0.0,
    alert_share_pct: float = 25.0,
) -> dict[str, Any]:
    """Simulate monthly and annual financial impact of return-risk intervention under explicit assumptions."""
    orders = max(0.0, float(monthly_orders))
    base_rate = float(np.clip(base_return_rate_pct, 0.0, 100.0))
    reduction = float(np.clip(assumed_reduction_pct, 0.0, 100.0))
    cost_return = max(0.0, float(cost_per_return_vnd))
    cost_alert = max(0.0, float(intervention_cost_per_alert_vnd))
    alert_share = float(np.clip(alert_share_pct, 0.0, 100.0))

    before_returns = orders * (base_rate / 100.0)
    prevented_returns = before_returns * (reduction / 100.0)
    after_returns = max(0.0, before_returns - prevented_returns)
    after_return_rate_pct = (after_returns / orders * 100.0) if orders > 0 else 0.0

    before_cost = before_returns * cost_return
    after_cost = after_returns * cost_return
    gross_monthly_savings = before_cost - after_cost

    alerted_orders = orders * (alert_share / 100.0)
    intervention_monthly_cost = alerted_orders * cost_alert
    net_monthly_savings = gross_monthly_savings - intervention_monthly_cost
    net_annual_savings = net_monthly_savings * 12.0
    roi_ratio = (
        net_monthly_savings / intervention_monthly_cost
        if intervention_monthly_cost > 0
        else None
    )

    return {
        "before_returns": float(before_returns),
        "after_returns": float(after_returns),
        "prevented_returns": float(prevented_returns),
        "after_return_rate_pct": float(after_return_rate_pct),
        "before_cost": float(before_cost),
        "after_cost": float(after_cost),
        "gross_monthly_savings": float(gross_monthly_savings),
        "alerted_orders": float(alerted_orders),
        "intervention_monthly_cost": float(intervention_monthly_cost),
        "net_monthly_savings": float(net_monthly_savings),
        "net_annual_savings": float(net_annual_savings),
        "roi_ratio": float(roi_ratio) if roi_ratio is not None else None,
        "disclaimer": (
            "Mô phỏng giả định mang tính minh họa: độ chính xác dự đoán không đồng nghĩa với hiệu quả "
            "can thiệp nhân quả. Cần chạy thử nghiệm A/B thực tế trước khi chốt ngân sách vận hành."
        ),
    }
