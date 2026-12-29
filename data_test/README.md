# Bộ Dữ Liệu Kiểm Thử Upload Web Demo ShoeGuard (`data_test/`)

Thư mục này chứa sẵn 9 tệp mẫu đa dạng phục vụ trình diễn trực tiếp chức năng **Sàng lọc hàng loạt** trên Tab 1 (`1. Dự đoán đơn hàng` → nút `Upload lô đơn (.csv / .xlsx)`).

| Tên file | Số dòng | Mục đích & Kết quả kỳ vọng |
|---|---|---|
| `01_don_hon_hop_20.csv` | 20 | Bộ 20 đơn chuẩn UTF-8 CSV (có đủ đơn Thấp / Trung bình / Cao để demo bảng xếp hạng). |
| `02_don_hon_hop_20.xlsx` | 20 | Bản Excel (`.xlsx`) tương đương file `01` để demo đọc trực tiếp file Excel. |
| `03_don_tieng_viet_15.xlsx` | 15 | **Khuyên dùng khi bảo vệ**: Tiêu đề & giá trị 100% tiếng Việt (*Giày thể thao*, *Chuyển khoản*, *Ví điện tử*, tỷ lệ hoàn `%`), chứng minh khả năng chuẩn hóa dữ liệu thực tế. |
| `04_don_tieng_viet_15.csv` | 15 | Bản CSV UTF-8-SIG 100% tiếng Việt. |
| `05_don_nguy_co_cao_10.xlsx` | 10 | 10 đơn nguy cơ cao điển hình (lệch 2–4 size, COD, lịch sử hoàn 50–85%, rating thấp) để demo lọc nhóm "Cao" và xuất Excel CSKH. |
| `06_don_schema_cu_9_cot_12.csv` | 12 | Schema rút gọn 9 cột cũ: hệ thống tự nội suy `usual_size = size`, `product_rating = 4.2★` và hiển thị ghi chú minh bạch. |
| `07_lo_lon_100_don.xlsx` | 100 | Lô lớn 100 đơn Excel sinh độc lập để kiểm thử tốc độ xử lý hàng loạt. |
| `08_kiem_thu_ood_canh_bao_8.csv` | 8 | Gồm các đơn hợp lệ cú pháp nhưng ngoài miền Train (giá 8,5 triệu, 320 km, size 45, 0 đơn trước mà hoàn 60%...) — dùng test cơ chế **cảnh báo OOD** khi hội đồng hỏi. |
| `09_du_lieu_loi_validation.csv` | 3 | File cố tình sai logic (`size_diff` không khớp hiệu hai size) để kiểm thử thông báo lỗi tiếng Việt an toàn, không crash hệ thống. |
| `10_don_shoe_return_risk_20.csv` | 20 | Bộ 20 đơn mẫu gốc từ bản demo `shoe-return-risk` (schema 9 cột cũ không có `order_id`), chứng minh khả năng hợp nhất và tự động nâng cấp lên schema 13 đặc trưng. |
