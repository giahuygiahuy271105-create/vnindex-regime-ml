# Q015 – Quy tắc chấm OOS (E1–E4) và backtest (B1–B3)

- Ngày: 03/12/2026
- Trạng thái: Đã duyệt 03/12/2026 (Huy chốt từng mục trước khi tính metric tương ứng)
- Phạm vi: làm rõ Proposal 5.2, 5.6, 6.2, 6.3 và Q014 ở những chỗ văn bản chưa đủ để viết code. Q001–Q014 không bị sửa.
- Thời điểm: sau R2, R3 (tín hiệu OOS đã sinh), trước khi tính metric của từng bước. Không chỉnh thiết kế mô hình.

## E1–E4 (chấm phát hiện trạng thái)

1. Pha cuối chưa xác nhận của nhãn LT (10/04/2025 → 31/12/2025): chấm như nhãn đang gán; chỉ 20 phiên cuối mẫu áp quy tắc "chưa xác định" của Proposal 5.2 (cắt khỏi tử số và mẫu số báo động giả). Bản bỏ cả pha cuối báo cáo làm độ nhạy.
2. Đợt có tín hiệu đã bật tại ngày đỉnh (phiên trước ngày Bear đầu tiên): độ trễ = 0, gắn cờ flag_bat_san để giải trình ở Bảng 5.
3. Giai đoạn con 2016–2022 và 2023–2025 chỉ dùng cho Bảng 4 mô tả; sign test của H2, H_B chỉ chạy trên toàn mẫu 5 đợt Bear.
4. Báo động giả tách theo volatility 20 phiên tại t: mốc top 20% tính trên phân phối của chính giai đoạn OOS (chỉ mô tả).
5. "Mỗi năm" = số phiên OOS / 10 (249,8 phiên).
6. Diebold–Mariano (bằng chứng bổ sung): sai số chuẩn HAC theo Newey & West (1994, tr. 634–635), cùng quy trình Q010 mục 4.
7. V = 252: không chạy lại tầng 2 trên OOS; ghi vào hạn chế.

## B1–B3 (giá trị kinh tế)

8. Lợi suất của buy-and-hold và của phần nắm cổ phiếu: chỉ số giá VN-Index (không gồm cổ tức); ghi vào hạn chế.
9. MA200: Bear khi giá đóng cửa < trung bình 200 phiên gần nhất kể cả t.
10. Sharpe năm hóa bằng √249,8.
11. Phép thử A của H3: sai số chuẩn HAC bằng delta method với kernel Bartlett, làm trắng VAR(1), bước trễ tự động Newey & West (1994) (Ledoit & Wolf 2008, tr. 852 chấp nhận bước trễ tự động kiểu Newey–West); nhất quán với Q010 mục 4.
12. DSR: M = 9 chiến lược ở mức phí chính. Biến thể phí và rf = 0 chỉ là độ nhạy, không cộng vào M, N̂ hay V[SR_n] (Q014).

## Duyệt

- [x] Huy chốt mục 1–7 – 03/12/2026
- [x] Huy chốt mục 8–12 – 03/12/2026
