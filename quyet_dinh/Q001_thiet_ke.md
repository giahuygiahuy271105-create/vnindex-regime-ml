# Q001 – Thiết kế nghiên cứu

**Trạng thái:** Đã duyệt · 29/11/2026 · Huy Bui
**Nguồn thiết kế:** Proposal "Nhận diện trạng thái thị trường online trên TTCK Việt Nam" (29/11/2026), mục 2–7.

## Đã chốt
- Hướng: tầng 2 học nhãn Jump Model; feature giá + biến vĩ mô đã lọc; giữ H1a, H1b, H2, H_B, H3a, H3b.
- Dữ liệu 2005–2025; 2005 khởi động feature; 2006–2015 huấn luyện ban đầu; OOS 2016–2025; không dùng 2026.
- Biến vĩ mô: 4 biến Mỹ (DGS2 sai phân, T10Y2Y mức và sai phân, VIX log-sai phân) + 3 biến VN/khu vực
  (lợi suất 1 năm VN, USD/VND, Hang Seng); trễ 1 phiên.
- Lọc biến vĩ mô bên trong mọi lần fit: giữ nếu |t_HAC| ≥ 1,96 trong hồi quy biến theo nhãn Jump Model.
- Detector chính: phiên bản A (giá + vĩ mô, từ 2006). Phiên bản B (A + breadth F1–F7) từ 2009, so với A' cùng mốc.
- Breadth z-score riêng cho biên ±5% (2009 → 14/01/2013) và ±7% (từ 15/01/2013).
- Không thêm độ rộng biên làm feature; độ nhạy bỏ 27/03–15/08/2008.
- rf: lãi suất cơ bản NHNN đến 29/06/2007, VN01Y từ 02/07/2007.
- Ba họ classifier: logistic L1, random forest, gradient boosting (XGBoost mặc định).

## Đã duyệt 29/11/2026 (kế hoạch P0)

Mỗi điểm: đề xuất, nguồn đã đọc, cách làm, kết quả có thể xảy ra. Huy duyệt tất cả đề xuất ngày 29/11/2026.

### 1. Chọn λ của Jump Model
- Đề xuất: chọn trên mô phỏng bằng BAC của tín hiệu online, gộp đều 3 DGP có regime; quy tắc 1-SE lấy λ lớn nhất có BAC ≥ BAC(λ_best) − SE; lưới {5, 15, 50, 150, 500}; λ_best ở mép thì thêm 1,67 hoặc 1.500, tối đa một lần.
- Nguồn: quy tắc 1-SE (Hastie et al. 2009, tr. 61, 244); λ lớn làm mô hình ít đổi trạng thái hơn (Nystrup et al. 2020, tr. 5–6).
- Phân biệt với lưới so khớp của H1b (Q002 §6): lưới ở đây chỉ để chọn λ dùng thật (Jump Model online ở tầng 1, nhãn tầng 2, mốc so sánh của H2). Lưới so khớp {5, …, 500} cộng [0, 5] bước 0,25 chỉ dùng trong phép thử H1b trên mô phỏng, để đưa Jump Model về tốc độ của Gaussian HMM.
- Lý do: chọn trên mô phỏng thì không dùng dữ liệu thật sau 2015; 1-SE nghiêng về mô hình ít đổi trạng thái, giảm overfit.
- Kết quả có thể: λ nằm trong lưới (bình thường); λ ở mép (mở rộng một lần, ghi lại); λ khác nhau giữa các DGP (báo cáo λ riêng từng DGP, vẫn dùng λ gộp).
- Quyết định: Đồng ý (Huy, 29/11/2026).

### 2. Chọn họ classifier chính
- Đề xuất: chọn một lần tại 31/12/2015 bằng 1-SE theo thứ tự đơn giản: logistic L1 < random forest < XGBoost; SE = ½·√(TPR(1−TPR)/n₁ + TNR(1−TNR)/n₀) của họ tốt nhất.
- Nguồn: quy tắc 1-SE (Hastie et al. 2009, tr. 244).
- Lý do: chốt một họ trước OOS để tránh chọn họ theo kết quả OOS; hai họ còn lại chỉ là độ nhạy.
- Kết quả có thể: logistic được chọn (khác biệt nằm trong 1 SE); họ phức tạp hơn được chọn (vượt rõ hơn 1 SE).
- Quyết định: Đồng ý (Huy, 29/11/2026).

### 3. Làm mượt xác suất
- Đề xuất: không làm mượt xác suất của classifier ở mô hình chính.
- Nguồn: Shu et al. (2024b, tr. 11–12) làm mượt bằng EWM với halflife {0, 2, 4, 8}; đề tài chọn khác bài gốc.
- Lý do: (i) làm mượt thêm độ trễ, đi ngược mục tiêu của H2; (ii) báo động giả đã được kiểm soát bằng quy tắc chọn ngưỡng trên V; (iii) bớt một siêu tham số phải tune.
- Kết quả có thể: tín hiệu nhấp nháy nhiều hơn (đo bằng flicker, báo cáo ở E1); nếu flicker cao, đó là hạn chế được nêu, không đổi thiết kế sau OOS.
- Quyết định: Đồng ý (Huy, 29/11/2026).

### 4. Điều kiện báo động giả của H2
- Đã chốt trong Q002 §5 (Huy đồng ý 29/11/2026): báo động giả/năm OOS của detector A ≤ của Jump Model online.

### 5. Quy tắc cắt mô phỏng
- Đề xuất: nếu S2 ước tính tổng thời gian > 20 giờ thì dùng 100 chuỗi hiệu chỉnh + 100 chuỗi kiểm định mỗi DGP thay cho 200 + 200.
- Nguồn: không có ngưỡng trong tài liệu; 20 giờ là ngân sách tính toán theo lịch (mô phỏng chạy qua đêm 30/11 → 01/12), không phải ngưỡng thống kê. Sai số chuẩn tỷ lệ với 1/√n, nên 100 chuỗi cho SE lớn hơn khoảng 1,41 lần so với 200.
- Kết quả có thể: chạy đủ 200 + 200; hoặc cắt còn 100 + 100 và ghi rõ trong Chương 3.
- Quyết định: Đồng ý (Huy, 29/11/2026).

### 6. Cài xgboost
- Đề xuất: cài xgboost==2.1.1 trong conda env thesis, ghi vào requirements.txt; nếu không cài được thì Huy chọn phiên bản khác và ghi lại.
- Nguồn: XGBClassifier với tham số mặc định (Shu et al. 2024b, tr. 11).
- Kết quả có thể: import chạy được, test M1 qua; hoặc xung đột phiên bản với scikit-learn 1.5.2, khi đó chọn bản khác trước khi viết M1.
- Quyết định: Đồng ý (Huy, 29/11/2026).
