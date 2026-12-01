# Q008 – Ba quy tắc vận hành cho S4–S6

- Ngày: 01/12/2026
- Trạng thái: Đã duyệt 01/12/2026 (Huy chọn phương án (a) cho cả ba mục)
- Phạm vi: làm rõ Proposal 5.2, 5.4, 6.1 ở những chỗ văn bản chưa đủ để viết code. Q001–Q007 không bị sửa.
- Thời điểm: ba phương án được đề xuất trước khi S3 chạy; Huy chọn khi S3 vừa xong, lúc chưa có bảng metric tổng hợp nào của S3 được tính hay xem.

## 1. Chiều "đơn giản hơn" khi chọn tham số heuristic (Proposal 5.4)

- Proposal: 1-SE cho heuristic với chiều "đơn giản hơn = ít đổi trạng thái hơn".
- Quyết định: đo trực tiếp. Trong các giá trị có BAC ≥ BAC_best − SE_best, chọn giá trị có flicker/năm trung bình thấp nhất, gộp đều 3 DGP có regime, trên bộ hiệu chỉnh.
- Lý do: đúng với chữ của Proposal; thứ tự tham số (L dài hơn, p cao hơn) không chắc đơn điệu theo số lần đổi trạng thái, nhất là với heuristic volatility.
- Jump Model giữ nguyên Proposal 5.4: λ lớn nhất (Nystrup et al. 2020, tr. 5–6: λ lớn làm mô hình ít đổi trạng thái hơn).

## 2. Độ trễ theo chuỗi trong điều kiện kèm của H1 (Proposal 6.1)

- Quyết định: độ trễ của một chuỗi là trung vị độ trễ các đợt Bear trong chuỗi, đợt bị bỏ lỡ tính là +∞ (Proposal 5.2: "trong kiểm định, đợt bị bỏ lỡ tính là chậm nhất"). Chuỗi có hai trung vị bằng nhau (kể cả cùng +∞) bị loại khỏi sign test và được đếm, như phép thử chính.

## 3. Mốc D_ref của bước so khớp tốc độ (Proposal 6.1)

- Quyết định: D_ref là trung vị độ trễ gộp trên mọi đợt Bear được phát hiện của 200 chuỗi hiệu chỉnh; đợt bị bỏ lỡ không vào trung vị. Bỏ lỡ được kiểm soát riêng bằng M_ref (tỷ lệ bỏ lỡ gộp). Áp dụng như nhau cho Gaussian HMM (mốc) và cho mô hình thách thức khi so khớp.

## Duyệt

- [x] Huy chọn (a) cho cả ba mục – 01/12/2026
