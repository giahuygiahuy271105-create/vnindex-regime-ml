# R0b – Rà soát leakage độc lập (02/12/2026)

Phạm vi: các script dùng ở R2, R3 (t1_walk_forward, m1_tang2, r1_chay_oos) và module chúng gọi (mo_hinh, dgp, heuristic, l1_nhan_lt, d2_rf, d3_vi_mo, f1, d4_breadth). Phiên rà soát chỉ đọc code, chạy pytest và kiểm tra cắt chuỗi trong bộ nhớ; không sửa file.

## 1. Kết quả theo quy tắc CLAUDE.md

| Quy tắc | Kết luận | Bằng chứng chính | Test |
|---|---|---|---|
| 1. Tín hiệu tại t chỉ dùng dữ liệu ≤ t | Đạt | t1: HMM fit trên y[a:τ+1], xác suất filtered; Jump online DP trên cửa sổ kết thúc tại t; MA, ngưỡng vol trên [a, τ]. m1: fit trên chỉ số ≤ τ, tín hiệu trên (τ, end]; EWM xác suất nhân quả, nối liền qua mốc | test_t1 cắt chuỗi; test_mo_hinh online khớp cửa sổ; test_m1 cắt chuỗi tại τ+1 (A và B) |
| 1. Hành động từ t+1 | Không áp dụng ở R2, R3 | Script chỉ xuất tín hiệu tại t; dịch t+1 kiểm ở E/B | Bổ sung test ở E1, B1 |
| 2. Nhãn tại τ chỉ từ dữ liệu ≤ τ; nhãn chỉ làm target | Đạt | l1.nhan_tai_moc dùng p[:τ+1]; m1 lấy t* từ LT tính tại τ; feature chỉ từ nhóm giá, vĩ mô, breadth | test_l1; test_m1 cắt chuỗi |
| 3. Chuẩn hóa, lọc biến, siêu tham số trên dữ liệu huấn luyện | Đạt, kèm ngoại lệ đã duyệt | z-score, lọc HAC trên C và trên T của chính lần fit; M2 làm trong từng fold | test_m1 zscore, lọc vĩ mô |
| 4. Mỹ, Hồng Kông ngày d → phiên VN d+1; chỉ forward-fill | Đạt | d3 ghep_tre_1 (merge_asof backward, mốc d−1); rf dùng y(t−1), đã kiểm trên d2_rf.csv | test_d1_d3 |
| 5. Không dùng smoothed, Viterbi, chuỗi giải toàn mẫu làm tín hiệu | Đạt | forward-backward, Viterbi chỉ tạo điểm khởi đầu; truy vết DP chỉ khi ước lượng | test_mo_hinh, test_t1 |
| Không dùng dữ liệu sau 2015 cho lựa chọn (λ, L, p, C, họ, h, F7) | Đạt về code | λ, L, p đọc từ s4; M2, M3, h tại mốc 31/12/2015; F7 tính trên 2009–2015 | — |

Kiểm tra bổ sung: cắt dữ liệu tại τ+1 rồi chạy lại m1.mot_moc ở 3 trường hợp (B mốc 0, B mốc 20, A mốc 5): xác suất, nhãn V và báo động giả Jump Model trên V trùng khớp hoàn toàn.

Kết luận về code: 0 mục chưa đạt.

## 2. Điểm đã sửa sau rà soát (Huy duyệt 02/12/2026)

- Chế độ OOS dừng với lỗi nếu thiếu xgboost (trước đây lặng lẽ bỏ họ xgb).
- `--thu` cắt dữ liệu ngay khi đọc (t1.load_returns, m1.load_all), có test.
- Test cắt chuỗi của m1 cắt tại τ+1, chỉ dùng dữ liệu ≤ 2015, phủ phiên bản B và quy tắc dự phòng breadth.
- Nhật ký chạy băm cả file đầu vào (d1, d2, f1, s4).
- m3_chon_ho không chia cho 0 khi V thiếu một lớp.
- Các lần chạy phát triển trên dữ liệu 2016–2025 (01–02/12/2026) đã ghi vào nhat_ky_chay.csv với che_do = phat_trien; file đầu ra cũ chuyển vào data/processed/cu/phat_trien_20261202/. Các lần này được tính vào N̂ của Deflated Sharpe Ratio.

## 3. Giới hạn ghi nhận (nêu trong khóa luận)

- Q010 mục 6: thống kê z-score breadth ở bước chọn ngưỡng có chứa V và đoạn (t*, τ]; chỉ dùng dữ liệu ≤ τ.
- CV của M2: nhãn từ một Jump fit trên toàn bộ ≤ τ0; không có purge/embargo giữa các khối; mọi dữ liệu ≤ 2015 và chỉ ảnh hưởng việc chọn C.
- Chưa có test múi giờ cho HSI và USD/VND; chưa có test cắt chuỗi riêng cho M2, M3, h.
- CV của M2 giữ không có khoảng loại (Q013); bảng độ nhạy theo khoảng loại nằm ở scripts/m2_do_vung_purge.py.

## 4. Survivorship bias của panel breadth (d4_panel_hose)

- Nguồn: thống kê cuối ngày của HOSE theo từng ngày giao dịch (api.hsx.vn, quote-report, 2009–2025; data/raw/nguon_du_lieu.csv). Mỗi ngày là danh sách mã có giao dịch hoặc có dòng thống kê trên HOSE đúng ngày đó, không phải danh sách mã đang niêm yết hôm nay chiếu ngược về quá khứ.
- Panel lấy mọi mã 3 ký tự có dòng trong thống kê ngày t, kể cả mã hủy niêm yết hoặc chuyển sàn về sau (scripts/d4_panel_hose.py). Mẫu số của F1–F7 gồm cả mã không khớp lệnh trong ngày (Q004).
- Kết quả (d4_panel_kiem_dinh.txt): 549 mã trên 4.242 phiên; 149 mã ngừng xuất hiện trước 01/12/2025 (hủy niêm yết hoặc chuyển sàn) vẫn nằm trong panel ở các ngày chúng còn niêm yết. Số mã theo năm tăng từ 222 (2009) lên 412 (2022), sau đó 407 (2025).
- Vì tập mã tại mỗi ngày là tập niêm yết thật của ngày đó, breadth không bị survivorship bias theo nghĩa chỉ giữ mã còn sống. Giới hạn còn lại: nguồn HOSE chỉ có từ 2009, nên breadth và phiên bản B bắt đầu từ 2009; chứng chỉ quỹ, ETF và chứng quyền (mã khác 3 ký tự) không nằm trong panel.

## Duyệt

- [x] Huy duyệt – 03/12/2026
