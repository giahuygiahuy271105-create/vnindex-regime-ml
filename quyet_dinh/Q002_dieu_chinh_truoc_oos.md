# Q002 – Điều chỉnh thiết kế trước khi chạy bất kỳ thí nghiệm nào

- Ngày: 29/11/2026
- Trạng thái: Đã duyệt 29/11/2026
- Phạm vi: bổ sung Q001. Q001 không bị sửa.
- Thời điểm: ghi trước mọi lần chạy mô phỏng, chạy thử 2013–2015 và OOS. Chưa có kết quả nào được xem.
- Lý do chung: mỗi thay đổi dưới đây được biện minh bằng thiết kế (số đếm, power, tính nhất quán), không dựa vào kết quả.

## 1. H2 và H_B: vai trò của phép thử

- Sign test chính xác một phía 5% trên các cặp độ trễ là phép thử duy nhất quyết định H2 và H_B.
- Power tiên nghiệm: với 5 đợt Bear OOS và xác suất detector A nhanh hơn ở mỗi đợt là q, power = q^5 (q = 0,7 → 0,17; 0,8 → 0,33; 0,9 → 0,59).
- Không bác bỏ H0 được đọc là chưa đủ bằng chứng, không phải bác bỏ H2.
- Bằng chứng bổ sung, báo cáo riêng, không dùng để kết luận, không có quy tắc "hoặc":
  1. Diebold–Mariano trên loss phân loại hằng ngày cân bằng theo lớp so với nhãn LT 2016–2025, sai số chuẩn HAC (Diebold & Mariano 1995, tr. 254–255).
  2. Sign test trên các đợt Bear của nhãn LT (10, 10).
- Huy đồng ý 29/11/2026.

## 2. Xử lý đợt hòa trong H2 và H_B

- Giữ nguyên Proposal: đợt hòa nằm trong n và không tính là nhanh hơn; đợt bị bỏ lỡ tính là chậm nhất. Hai mô hình cùng bỏ lỡ một đợt là hòa.
- Lý do: tính hòa là thắng làm xác suất thắng dưới H0 lớn hơn 1/2, nên p-value của sign test sai; loại đợt chậm hơn khỏi n là chọn mẫu theo kết quả.
- Khác với H1 (chuỗi có d = 0 bị loại khỏi n, Diebold & Mariano 1995, tr. 254–255): với 5 đợt, hai cách cho cùng kết luận, vì cả hai đều đòi 5/5 đợt nhanh hơn thật sự.
- Huy xác nhận 29/11/2026.

## 3. Tầng 2: cửa sổ validation để chọn ngưỡng

- V = 756 phiên cuối tính đến t* (trước là 252).
- Lý do: với 252 phiên, số báo động giả của Jump Model online trên V thường là 0–3, nên ngưỡng bị đẩy lên cao hoặc rơi về 0,95. Không có tài liệu trong Zotero quy định độ dài V; đây là lập luận từ số đếm.
- Độ nhạy: V = 252; báo cáo số mốc phải dùng ngưỡng 0,95 ở cả hai độ dài.
- Huy đồng ý 29/11/2026.

## 4. Tầng 2: λ của nhãn

- Nhãn dùng cùng λ với Jump Model online, không tune riêng.
- Lý do: tách riêng hiệu ứng của classifier và biến vĩ mô; tránh cho tầng 2 thêm ngân sách tuning. Shu et al. (2024b, tr. 13–14) tune λ theo Sharpe trên validation; đề tài không làm như vậy.
- Độ nhạy: λ nhãn trên cả lưới {5, 15, 50, 150, 500}.
- Huy đồng ý 29/11/2026.

## 5. H2: điều kiện báo động giả OOS

- Giữ điều kiện báo động giả/năm OOS của detector A ≤ của Jump Model online.
- Báo cáo kèm: đường đánh đổi độ trễ – báo động giả theo ngưỡng 0,05–0,95 cho detector A và Jump Model online.
- Huy đồng ý 29/11/2026.

## 6. H1b: so khớp tốc độ

- Lưới so khớp của Jump Model = lưới chọn λ {5, 15, 50, 150, 500} cộng lưới mịn [0, 5] bước 0,25. λ = 0 là k-means trên cùng feature.
- Chọn λ so khớp trên bộ hiệu chỉnh; so báo động giả trên bộ kiểm định.
- Không λ nào thỏa → H1b không được ủng hộ ở DGP đó và được báo cáo như một phát hiện.
- Phân tích phụ, không dùng để kết luận: nâng ngưỡng Gaussian HMM đến khi độ trễ trung vị gộp bằng Jump Model ở λ đã chọn, rồi so báo động giả.
- Huy đồng ý 29/11/2026.

## 7. Mốc thời gian

- Xong phần nghiên cứu: 06/12/2026. Hoàn thành khóa luận: 11/12/2026. Nộp: 12/12/2026.

## 8. Cấu trúc khóa luận

- Theo cấu trúc 5 chương dạng nghiên cứu định lượng của Khoa; tên mục được chỉnh cho phù hợp đề tài.
- Không có trang "Nhận xét của đơn vị thực tập" (không bắt buộc, Huy xác nhận 29/11/2026).

## Duyệt

- [x] Huy duyệt toàn bộ Q002 (29/11/2026)
