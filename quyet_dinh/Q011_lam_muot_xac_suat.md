# Q011 – Làm mượt xác suất của classifier tầng 2 (bổ sung thiết kế)

- Ngày: 02/12/2026
- Trạng thái: Đã duyệt 02/12/2026 (Huy chọn (a) cho mục 2–4)
- Phạm vi: bổ sung Proposal 5.5; thay Q001 mục 3 ("không làm mượt xác suất"). Q001 không bị sửa; các quyết định khác giữ nguyên.
- Thời điểm: trước khi chấm bất kỳ metric OOS nào.

## 1. Lý do

- Jump Model có quán tính chuỗi thời gian nhờ hàm phạt λ: trạng thái chỉ đổi khi feature lệch đủ lâu. Classifier tầng 2 dự báo độc lập từng ngày nên bản chất không có quán tính; quán tính của Jump Model nằm ở cách suy luận trên đường đi quá khứ, không nằm trong feature tại t, nên classifier không học được.
- Làm mượt xác suất bằng EWM đưa hai mô hình về cùng tính chất động học, để phép so sánh báo động giả (quy tắc ngưỡng trên V; điều kiện của H2, Q002 mục 5) công bằng.
- Nguồn: Shu, Yu & Mulvey (2024b, tr. 11, bản PDF): "Since the XGBoost classifier does not incorporate explicit temporal information, the persistence of the inferred regime probability series is reduced", và làm mượt bằng EWM; halflife chọn trong {0, 2, 4, 8} ngày trên cửa sổ validation đầu tiên (tr. 12, chú thích 14).
- Bằng chứng trên dữ liệu trước OOS (mốc 31/12/2015, V = 07/08/2012 → 24/08/2015, phiên bản A): Jump Model online đổi trạng thái 5,3 lần/năm, 1,69 báo động giả/năm; logistic không làm mượt đổi 12,2–16,5 lần/năm và không ngưỡng nào trong lưới đạt điều kiện báo động giả (random forest: 14,2–22,1 lần/năm, cũng không đạt). Với h = 2: logistic đổi 6,6 lần/năm, ngưỡng 0,70 đạt điều kiện.

## 2. Cách làm mượt

- p̃_t = (1 − a)·p̃_{t−1} + a·p_t, a = 1 − 0,5^(1/h); h = 0 là không làm mượt. Chỉ dùng xác suất đến t.
- Trên V: làm mượt từ phiên đầu của V (p̃ = p tại phiên đầu), rồi áp quy tắc ngưỡng của Proposal 5.5 lên p̃.
- Trên OOS: làm mượt liên tục qua các mốc refit (giá trị p̃ của phiên cuối khối trước là điểm khởi đầu của khối sau), như một hệ thống chạy thật (Huy chọn (a)).
- Áp cho mọi phiên bản (A, A', B, A0), mọi họ, và bảng độ nhạy theo λ.

## 3. Chọn halflife h

- Chọn một lần, sau M3, tại mốc 31/12/2015, trên V, phiên bản A, họ chính; dùng chung cho mọi phiên bản và mốc (Huy chọn (a)).
- Lưới h ∈ {0, 2, 4, 8} (Shu et al. 2024b, tr. 12, chú thích 14). Ưu tiên các h có ngưỡng đạt điều kiện báo động giả, lấy BAC trên V cao nhất; hòa → h nhỏ hơn (ít trễ hơn). Không h nào đạt → h có báo động giả trên V nhỏ nhất (hòa → h nhỏ hơn).
- Khác Shu et al.: tiêu chí là BAC theo quy tắc ngưỡng của đề tài, không phải Sharpe của chiến lược 0/1, vì đề tài đo phát hiện trạng thái.

## 4. Thứ tự với M3

- M3 giữ như đã đăng ký: chọn họ theo BAC trên V ở ngưỡng 0,5, chưa làm mượt; sau đó chọn h cho họ chính (Huy chọn (a)).

## 5. Hệ quả cần nêu

- Làm mượt thêm độ trễ; với h = 2, EWM có trọng số giảm một nửa sau 2 phiên. Độ trễ thêm này được đo trong đường đánh đổi độ trễ – báo động giả (Q002 mục 5).
- M2 (chọn C bằng deviance) không đổi: deviance đo xác suất từng ngày, không phụ thuộc làm mượt.
- Tầng 1 không làm mượt: Gaussian/Student-t HMM có quán tính qua ma trận chuyển trạng thái, Jump Model qua λ, heuristic là quy tắc xác định.

## Duyệt

- [x] Huy chọn (a) cho chọn h, thứ tự với M3, làm mượt liên tục trên OOS – 02/12/2026
