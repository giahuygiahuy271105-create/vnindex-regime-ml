# Q007 – Đợt Bear vắt qua mốc OOS

- Ngày: 01/12/2026
- Trạng thái: Đã duyệt 01/12/2026 (Huy chọn phương án (a))
- Phạm vi: bổ sung Proposal 5.2 (định nghĩa đo lường) và 6.2 (H2, H_B). Q001–Q006 không bị sửa.
- Thời điểm: sau L1 (nhãn LT 2005–2025), trước mọi lần chấm tín hiệu trên OOS.

## Vấn đề

Nhãn LT (15, 15) có một đợt Bear từ đỉnh 05/11/2015 (ngày Bear đầu tiên 06/11/2015) đến đáy 21/01/2016, giảm 15,2%. Chấm metric trên riêng đoạn OOS sẽ coi 04/01/2016 là ngày bắt đầu một đợt Bear: OOS có 6 đợt thay vì 5, và độ trễ của đợt này đo từ một mốc không phải ngày bắt đầu thật.

## Quyết định

- Đợt Bear có ngày Bear đầu tiên trước 01/01/2016 không được tính vào độ trễ phát hiện, tỷ lệ bỏ lỡ và sign test của H2, H_B (bị cắt trái).
- Các ngày Bear của đợt đó trong OOS vẫn được tính trong BAC, trong loss phân loại hằng ngày (Diebold–Mariano, bằng chứng bổ sung) và khi xét báo động giả (một lần bật tín hiệu trong các ngày này không phải báo động giả vì nhãn tại đó là Bear).
- Áp dụng như nhau cho mọi bộ lọc LT độ nhạy.
- Lý do: độ trễ chỉ có nghĩa khi biết ngày bắt đầu của đợt; cách đếm này khớp với "5 đợt Bear OOS" của Proposal 6.2.
- Kết quả có thể: số đợt dùng cho sign test của bộ lọc chính là 5 (2018, 2019–2020, 2022, 2023, 2025); các bộ lọc độ nhạy có số đợt theo `l1_tom_tat.csv`.

## Duyệt

- [x] Huy chọn phương án (a) – 01/12/2026
