# Q012 – Bằng chứng trên dữ liệu đến 31/12/2015 cho Q010 mục 6 và Q011

- Ngày: 02/12/2026
- Trạng thái: Đã duyệt 02/12/2026
- Phạm vi: bổ sung nguồn thông tin của hai quyết định đã duyệt. Q010, Q011 không bị sửa; không đổi quy tắc nào.
- Lý do: phần "Vấn đề" của Q010 mục 6 dẫn t* tại các mốc τ đến 16/05/2018. CLAUDE.md không cho dùng dữ liệu sau 31/12/2015 cho bất kỳ lựa chọn nào. File này ghi lại rằng cả hai quyết định đều có căn cứ đầy đủ từ dữ liệu đến 31/12/2015 (Huy chọn phương án (a), 02/12/2026).

## 1. Q010 mục 6 (z-score breadth khi C thiếu giai đoạn ±7%)

Tính bằng hàm của m1_tang2.py (load_all cắt dữ liệu tại 31/12/2015, lt_tai, chi_so_huan_luyen), phiên bản B, mốc τ = 31/12/2015:

| Đại lượng | Giá trị |
|---|---|
| t* (nhãn LT tính tại τ) | 24/08/2015 |
| V (756 phiên đến t*) | 07/08/2012 → 24/08/2015; 644/756 phiên thuộc giai đoạn ±7% |
| C (trước V) | 02/01/2009 → 06/08/2012; 896 phiên, 0 phiên thuộc giai đoạn ±7% |

Vấn đề của mục 6 đã xuất hiện ở mốc đầu tiên của OOS chỉ với dữ liệu đến 31/12/2015. Ba phương án (a), (b), (c) được xây dựng từ cấu trúc này, không phụ thuộc thông tin sau 2015. Câu trong Q010 dẫn 29 mốc đến 16/05/2018 là mô tả phạm vi ảnh hưởng, không phải căn cứ chọn phương án.

Giới hạn cấu trúc: tại mốc này mọi phiên ±7% đến t* đều nằm trong V, nên không có cách chuẩn hóa nhóm ±7% ở bước chọn ngưỡng mà không dùng phân phối feature của V.

## 2. Q011 (làm mượt xác suất)

- Bằng chứng ghi trong Q011 mục 1 lấy tại mốc 31/12/2015 (V = 07/08/2012 → 24/08/2015, phiên bản A): Jump Model online 5,3 lần đổi/năm, 1,69 báo động giả/năm; logistic không làm mượt 12,2–16,5 lần đổi/năm và không ngưỡng nào đạt điều kiện báo động giả.
- h chọn một lần tại mốc 31/12/2015 (Q011 mục 3).
- Chạy thử R0 (mốc đầu 31/12/2012, dữ liệu đến 31/12/2015): ở mốc đầu, Jump Model online không có báo động giả nào trên V, nên mọi h đều có ngưỡng đạt điều kiện (h = 0: ngưỡng 0,95, BAC 0,501). R0 không lặp lại hiện tượng "không ngưỡng nào đạt" của mốc 31/12/2015; hai mốc khác nhau ở số báo động giả của Jump Model trên V.

## Duyệt

- [x] Huy duyệt – 02/12/2026
