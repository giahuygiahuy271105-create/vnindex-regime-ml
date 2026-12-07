# Q018 – Số thử nghiệm của DSR và phạm vi báo cáo DSR

- Ngày: 07/12/2026
- Trạng thái: Đã duyệt 07/12/2026 (Huy quyết định mục 1 và mục 2)
- Phạm vi: xử lý hai chỗ không khớp giữa các file đã commit. Q001–Q017 và ra_soat_leakage.md không bị sửa.
- Thời điểm: sau B1–B3 (đã có kết quả OOS), khi viết Chương 3 và chuẩn bị Chương 4. Không đổi mô hình, dữ liệu, tham số, phép thử, ngưỡng, số chiến lược hay cách tính DSR.

## 1. Lần chạy nào được tính vào M, N̂ và V[SR_n] của DSR

- Mâu thuẫn: ra_soat_leakage.md §2 (gạch đầu dòng cuối) ghi các lần chạy phát triển trên 2016–2025 (01–02/12/2026) "được tính vào N̂ của Deflated Sharpe Ratio". Q014 ghi ngược lại: lần chạy có che_do = phat_trien, thu, chon, do_vung chỉ ghi nhật ký, không tính vào M, N̂ và V[SR_n].
- Quyết định: **Q014 là quy tắc đúng và thay câu đó trong ra_soat_leakage.md §2.** Chỉ lần chạy có xuất danh mục và tính Sharpe mới là một thử nghiệm.
- Căn cứ: Bailey & López de Prado (2014, tr. 97): mỗi thử nghiệm là một backtest gắn với một ước lượng Sharpe. Các lần chạy phát triển chỉ sinh tín hiệu, không tính Sharpe (Q014).
- Code đã chạy theo Q014 từ đầu: b3_dsr.csv có M = 9, ρ̂ = 0,730, N̂ = 3,16. Biến thể phí và rf = 0 không cộng vào M (Q015 mục 12). Không chạy lại gì.

## 2. Phạm vi của câu về DSR trong Q016 §3

- Mâu thuẫn: Q016 §3 ghi "DSR không chiến lược nào đạt 0,95". Theo b3_dsr.csv, tập tat_ca (M = 9) có MA200: DSR = 0,9665 ≥ 0,95; câu của Q016 chỉ đúng với tập rq3 (M = 4: A, buy-and-hold, MA, volatility; cao nhất 0,936).
- Quyết định (phương án (a)): Chương 4 ghi đúng số: trong tập 9 chiến lược, **MA200 là chiến lược duy nhất có DSR ≥ 0,95**; mọi chiến lược của RQ3 đều dưới 0,95. DSR vẫn chỉ là mô tả, không là điều kiện của RQ3 (Proposal 6.3), nên câu trả lời RQ3 không đổi.
- MA200 là benchmark mô tả (Q015 mục 9), không phải chiến lược được chọn hay so sánh trong RQ3.

## Duyệt

- [x] Huy chọn giữ Q014 – 07/12/2026
- [x] Huy chọn phương án (a) cho DSR – 07/12/2026
