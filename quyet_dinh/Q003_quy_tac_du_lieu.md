# Q003 – Quy tắc lấy dữ liệu và kiểm chứng đa nguồn

- Ngày: 30/11/2026
- Trạng thái: Đã duyệt 30/11/2026
- Phạm vi: bước D1–D3 (VN-Index, lãi suất phi rủi ro, biến vĩ mô). Bổ sung Q001, Q002; không sửa hai file đó.

## 1. Nguyên tắc chung
- Mỗi chuỗi có một nguồn chính và ít nhất một nguồn đối chiếu; nguồn chính ưu tiên cơ quan phát hành (HOSE, NHNN, FRED).
- File gốc lưu nguyên văn trong data/raw/, kèm dòng trong data/raw/nguon_du_lieu.csv: nguồn, URL, ngày tải, SHA256, ghi chú.
- Mọi xử lý nằm trong script ở scripts/, mỗi script ghi báo cáo kiểm tra data/processed/<bước>_kiem_dinh.txt.
- Không sửa file gốc; không dùng dữ liệu sau 31/12/2025.

## 2. VN-Index (D1)
- Nguồn chính: CafeF (2005–2025). Lịch giao dịch: thống kê cuối ngày HOSE (2009–2025); API HOSE không có dữ liệu trước 2009.
- Nguồn đối chiếu: VN-Index chính thức HOSE (từ 14/01/2010); TradingView HOSE:VNINDEX (thay Vietstock: tài khoản Vietstock chỉ xem được dữ liệu gần đây; Investing không mở được).
- Phiên CafeF thiếu so với lịch HOSE: lấy từ HOSE chính thức.
- Phiên CafeF và HOSE chính thức lệch > 0,1%: chọn nguồn trùng với TradingView (lệch ≤ 0,05%) (Huy duyệt 29/11/2026).
- 2005–2008: so với lịch thứ Hai–thứ Sáu; ngày thiếu được chú thích (lễ, Tết, nghỉ bù) hoặc xác nhận bằng nguồn.
- Phiên CafeF làm lợi suất vượt biên độ HOSE (+0,5 điểm %) mà TradingView không vượt: dùng TradingView (Huy duyệt 30/11/2026; chỉ áp cho 18/01/2007).
- 03/05/2005, 16/01/2006, 04/09/2006, 01/09/2008: CafeF và TradingView cùng không có, chưa tìm được thông báo gốc → chấp nhận là ngày nghỉ, nêu trong hạn chế (Huy duyệt 30/11/2026).
- Hạn chế: ở 2005–2008 TradingView khớp CafeF đến 10^-8, nhiều khả năng cùng nguồn gốc, nên chỉ bắt được lỗi nhập liệu riêng lẻ.

## 3. Lãi suất phi rủi ro (D2)
- Đến 29/06/2007: lãi suất cơ bản NHNN, đọc Điều 1 của từng quyết định/thông báo (18 văn bản). Tháng không tìm được văn bản: giữ mức tháng trước.
- Từ 02/07/2007: TradingView TVC:VN01Y.
- rf(t) = y(t−1)/100 × số ngày lịch/365 (không look-ahead).

## 4. Biến vĩ mô (D3)
- FRED: DGS2, T10Y2Y, VIXCLS. Yahoo: ^HSI.
- USD/VND: Yahoo VND=X không đạt (138 bước nhảy > 3%/ngày, sai đơn vị) → thay bằng TradingView FX_IDC:USDVND (Huy đồng ý đổi nguồn 29–30/11/2026). 11 đỉnh nhọn một ngày (giá nhảy > 2% rồi quay lại hôm sau) được giữ nguyên, không sửa, vì muốn nhận ra đỉnh phải nhìn giá hôm sau (look-ahead ở khâu làm sạch); báo cáo danh sách trong d3_kiem_dinh.txt và phần dữ liệu (Huy duyệt 30/11/2026). Không đối chiếu được với Vietcombank (API chỉ có dữ liệu gần đây).
- Phiên t chỉ nhận quan sát có ngày < t; ngày nghỉ lệch nhau chỉ forward-fill bằng giá trị đã biết.

## Duyệt
- [x] Huy duyệt toàn bộ Q003 (30/11/2026)
