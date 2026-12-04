# Q017 – Tỷ số Calmar (mô tả) và ghi nhận duyệt Q016 mục 4

- Ngày: 04/12/2026
- Trạng thái: Đã duyệt 04/12/2026
- Phạm vi: thêm một cột mô tả vào Bảng 7 (b1_b3_backtest.py); ghi nhận duyệt Q016 mục 4 (Q016 đã commit ở 4b67dbc nên không sửa file đó). Q001–Q016 không bị sửa.
- Thời điểm: sau B1–B3 (đã có kết quả OOS).

## 1. Ghi nhận duyệt Q016 mục 4

- Huy duyệt đổi nhãn code (Q016 mục 4) ngày 04/12/2026, sau khi đối chiếu: 10/12 file kết quả trùng SHA-256 với bản trước; e3_do_nhay.csv và b2_h3.csv trùng từng ô sau ánh xạ nhãn.

## 2. Tỷ số Calmar

- Định nghĩa: lợi suất vượt rf trung bình năm hóa (trung bình hằng ngày × 249,8) chia |Max Drawdown| trên toàn OOS 2016–2025 (Shu, Yu & Mulvey 2024a, tr. 15, Bảng 4: "Calmar ratio (average excess return over MDD)").
- Vai trò: chỉ mô tả, như Max Drawdown. Không kiểm định, không là điều kiện của RQ3, không đổi câu trả lời RQ3.
- Báo cáo cho cả 9 chiến lược ở phí chính và trong bảng độ nhạy phí, rf.
- Không thêm chiến lược nên M = 9, N̂ và V[SR_n] của DSR không đổi (Q014). Lần chạy lại b1_b3 không phải thử nghiệm mới.
- Kiểm tra sau khi chạy lại: mọi cột cũ của b1_bang7.csv và b3_do_nhay.csv trùng từng số với bản 04/12/2026 15:20; b1_loi_suat.csv, b2_h3.csv, b3_dsr.csv trùng SHA-256.
- Lưu ý khi viết: Max Drawdown của mỗi chiến lược do một đợt sụt giảm quyết định, nên Calmar nhạy với đợt đó; báo cáo Calmar của mọi chiến lược, kể cả những chiến lược cao hơn A.

## Duyệt

- [x] Huy duyệt Q016 mục 4 – 04/12/2026
- [x] Huy đồng ý thêm Calmar dạng cột mô tả – 04/12/2026
