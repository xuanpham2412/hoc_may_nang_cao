# ShoeGuard — Dự đoán Rủi ro Hoàn trả Đơn hàng Giày (Flask Web Demo)

Demo học tập môn **Học máy nâng cao** (Nhóm 17 · Lớp D18CNPM5) với đề tài **“Ứng dụng các thuật toán học máy nâng cao trong dự đoán rủi ro hoàn trả đơn hàng kinh doanh giày trực tuyến”**, thiết kế giao diện tối giản, phản hồi tức thời theo phong cách `HocMay_NangCao-kham-benh-tim-old-` (Flask + HTML/CSS/JS thuần, chạy ngoại tuyến 100%).

## Chạy nhanh trên máy hiện tại

Nhấp đúp [run_demo.bat](run_demo.bat), sau đó mở <http://127.0.0.1:8502>. Dừng bằng `Ctrl+C`.

```powershell
Set-Location -LiteralPath 'D:\ChatGPt\Hoc May Nang Cao\demo'
.\.venv\Scripts\python.exe app.py
```

## Cài đặt & tái lập trên máy Windows khác

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe train_model.py
.\.venv\Scripts\python.exe run_revision_experiments.py
.\.venv\Scripts\python.exe app.py
```

- `train_model.py`: sinh dữ liệu mô phỏng đặc thù ngành giày (`3.000` mẫu `seed=42` + `1.000` Final Holdout `seed=20261210` + `20` đơn mẫu CSV/Excel), tối ưu siêu tham số `CatBoost / XGBoost / LightGBM` bằng Optuna trên Validation, huấn luyện 6 mô hình (`CatBoost`, `XGBoost`, `LightGBM`, `Random Forest`, `MLP`, `Logistic Regression`), lưu artifact & `models/verification.json`.
- `run_revision_experiments.py`: chạy đánh giá bổ sung (EDA theo tháng & nguyên nhân hoàn, Perceptron, Oracle, Class Weight/SMOTE, Sandbox MLP NumPy thuần + Gradient Check, Bootstrap 95%, Global SHAP) vào `models/revision_results.json`.

## Cấu trúc thư mục & Giao diện 4 Tab gọn nhẹ

```text
demo/
├── app.py                        # Server Flask & các REST API (/api/predict, /api/predict_batch, /api/retrain...)
├── templates/index.html          # Giao diện Web 3 Tab tối giản
├── static/
│   ├── style.css                 # CSS sáng, thoáng, rõ nét
│   └── main.js                   # Tương tác tức thời, vẽ Canvas Learning Curve & Monthly Trend
├── core/
│   ├── constants.py              # Schema 13 đặc trưng, ánh xạ cột Excel/CSV, Presets, OOD bounds
│   ├── data_generator.py         # Bộ sinh đơn hàng giày (DGP phi tuyến) & Oracle
│   ├── models.py                 # 6 mô hình, Optuna tuner, SMOTE/Class Weight, NumPy MLP Sandbox
│   ├── explainability.py         # SHAP Local/Global (6 mô hình), RF Saabas (float32), LR Log-Odds
│   └── business.py               # Cảnh báo OOD, đề xuất xử lý, đọc/xuất Excel/CSV, mô phỏng ROI
├── data/                         # train/validation/test/sample_20_orders (.csv & .xlsx)
├── models/                       # *.joblib, model_metrics.json, revision_results.json, verification.json
└── tests/verify_shoeguard.py     # Bộ kiểm thử tự động & Flask test_client E2E
```

1. **Tab 1 — Dự đoán đơn hàng:** Chọn nhanh kịch bản/đơn mẫu (`DH001..DH020`), chọn mô hình, mở rộng chỉnh thử 13 thông số, xem xác suất, thanh đo, phân tầng ưu tiên (`Thấp / Trung bình / Cao`), cảnh báo OOD, yếu tố bảo vệ, đề xuất xử lý, **Top yếu tố SHAP cục bộ**, đối chiếu 3 mô hình, **phân tích giả định What-If (thử thay đổi 1 yếu tố)** và bảng sàng lọc lô `.csv`/`.xlsx` kèm biểu đồ phân bố mức rủi ro, lọc theo mức & sắp xếp (hỗ trợ cả bộ 20 đơn 9 cột từ `shoe-return-risk`).
2. **Tab 2 — Đánh giá mô hình:** 3 KPI chống rò rỉ, bảng so sánh 3 mô hình chọn lọc trên `1.000` Final Holdout, biểu đồ Train/Val Loss + **Huấn luyện lại MLP NumPy**, **Ma trận nhầm lẫn kéo thanh trượt ngưỡng `θ` sống**, và mục xem thêm **Ý nghĩa các chỉ số & Đối chiếu đầy đủ 6 mô hình + bản gốc `shoe-return-risk`**, Global SHAP / Optuna.
3. **Tab 3 — Tổng quan & ROI:** 4 KPI kinh doanh mô phỏng, biểu đồ tỷ lệ hoàn theo tháng `T1–T6`, nguyên nhân hoàn trả (hậu kiểm, loại khỏi đầu vào mô hình), và **Bộ mô phỏng hiệu quả kinh tế (ROI)** kèm lưu ý kiểm chứng bằng A/B Testing.
4. **Tab 4 — Trực quan hóa dữ liệu:** Khám phá trực tiếp dữ liệu theo từng tập (`Gốc 3.000`, `Train`, `Validation`, `Holdout`, `Toàn bộ 4.000`), lọc theo loại giày & phương thức thanh toán, xem biểu đồ **Số đơn & Tỷ lệ hoàn theo Loại giày**, **Tỷ lệ hoàn theo nhóm đặc trưng** (chênh lệch size, thanh toán, đánh giá ★, khách mới, mua lại mẫu, giảm giá, tháng), **Phân bố tỷ lệ hoàn lịch sử**, **Tương quan Pearson**, **Ma trận tương quan (Heatmap)** và bảng thống kê mô tả.
