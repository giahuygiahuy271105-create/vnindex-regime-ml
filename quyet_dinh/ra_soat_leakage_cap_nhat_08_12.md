# Cập nhật cho R0b – Rà soát leakage (08/12/2026)

File `ra_soat_leakage.md` (viết 02/12/2026, duyệt 03/12/2026) giữ nguyên. Ghi chú này cập nhật tình trạng của một dòng ở mục 3 "Giới hạn ghi nhận" của file đó.

## Múi giờ của Hang Seng và USD/VND

- Dòng cũ: "Chưa có test múi giờ cho HSI và USD/VND".
- Tình trạng: đã xử lý trong commit `4b42a8e` (03/12/2026, R0–R1). Commit này sửa `scripts/d3_vi_mo.py` và thêm bốn test vào `tests/test_d1_d3.py`:
  - `test_hsi_lay_ngay_theo_mui_gio_san`: ngày của Hang Seng lấy theo giờ sàn Hồng Kông (Asia/Hong_Kong), không theo ngày UTC.
  - `test_usdvnd_cong_7_gio`: nến USD/VND của TradingView có nhãn 22:00 UTC ngày d−1 được gán cho ngày giao dịch d theo giờ Việt Nam.
  - `test_hsi_usdvnd_ngay_d_chi_dung_cho_phien_vn_sau_d`: giá trị ngày d của Hang Seng và USD/VND chỉ được dùng từ phiên Việt Nam d+1.
  - `test_file_goc_mui_gio_hsi_usdvnd`: trên file gốc, mọi nến Hang Seng rơi vào thứ Hai–thứ Sáu và trước 16:00 giờ Hồng Kông; mọi nến USD/VND có mốc 22:00; ngày sau khi quy đổi không trùng.
- Kiểm tra lại ngày 09/12/2026 trong môi trường `thesis` đã khóa (Python 3.11.18, pytest 9.2.0, Windows): `pytest tests/test_d1_d3.py` cho 8/8 test đạt, gồm bốn test trên.
- Phần còn lại của dòng cũ ("chưa có test cắt chuỗi riêng cho M2, M3, h") không thay đổi.

## Thay đổi trong khóa luận (08/12/2026)

- Mục 3.2.7: "Ba điểm còn rủi ro" đổi thành "Hai điểm còn rủi ro"; bỏ vế về test múi giờ.
- Mục A.8: đổi tên thành "Hai điểm còn rủi ro về rò rỉ dữ liệu"; gạch đầu dòng về múi giờ thay bằng câu mô tả bốn test trên.

## Duyệt

- [x] Huy duyệt – 09/12/2026
