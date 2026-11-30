# Q004 – Độ rộng thị trường theo thanh khoản (Liquidity-weighted Market Breadth)

- Ngày: 30/11/2026
- Trạng thái: Đã duyệt 30/11/2026
- Phạm vi: định nghĩa trọng số và ý nghĩa của F1–F7. Thay "trọng số vốn hóa t−1" trong Proposal 4.5. Không sửa Q001–Q003.

## 1. Lý do bỏ trọng số vốn hóa
- Vốn hóa = giá × số cổ phiếu lưu hành. HOSE không công bố số cổ phiếu theo ngày; mọi cách ước lượng có sẵn cho
  2009–2025 dùng thông tin công bố sau t (FOL hiện tại áp ngược, mốc neo sau t, quyết định niêm yết ban hành sau).
- Nguồn point-in-time khả dĩ không phủ đủ mẫu: room khối ngoại HOSE chỉ có từ 03/09/2013; dữ liệu báo cáo tài chính và
  sự kiện phát hành truy cập được chỉ có 730 ngày gần nhất.
- Không có bài trong Zotero quy định trọng số cho breadth; lựa chọn dựa trên nguyên tắc point-in-time.

## 2. Quyết định
- Chọn trọng số giá trị giao dịch: w_i,t = trung bình giá trị khớp lệnh của mã i trong 20 phiên t−20 … t−1
  (cần tối thiểu 5 phiên; thiếu thì w = 0). Chỉ dùng thông tin đã công bố trước phiên t.
- Huy chọn trực tiếp, không chạy phép thử so sánh với trọng số bằng nhau (phép thử ở bản nháp trước đã hủy, chưa chạy).
- Tên gọi: Độ rộng thị trường theo thanh khoản (Liquidity-weighted Market Breadth).

## 3. Định nghĩa
F_k,t = Σ_i w_i,t · 1{mã i ở trạng thái k tại t} / Σ_i w_i,t, trên mọi mã có dòng trong thống kê HOSE ngày t (mẫu số gồm cả mã không khớp lệnh).

| Feature | Trạng thái của mã i tại t | Ý nghĩa |
|---|---|---|
| F1 | đóng cửa tại giá sàn | phần dòng tiền thường ngày của thị trường đang bị chặn ở giá sàn |
| F2 | đóng cửa tại giá trần | phần dòng tiền thường ngày bị chặn ở giá trần |
| F3 | F2 − F1 (trần − sàn) | cán cân kẹt trần và kẹt sàn; giá trị âm = nghiêng về kẹt sàn (hoảng loạn) |
| F4 | đóng cửa tại giá sàn, trọng số bằng nhau (tỷ lệ số mã) | không đổi so với Proposal |
| F5 | giá thấp nhất chạm sàn nhưng đóng cửa trên sàn | có lực đỡ ở giá sàn |
| F6 | đóng cửa tại giá sàn ở t và ở phiên giao dịch trước của mã đó | kẹt sàn kéo dài (dấu hiệu dồn ứ) |
| F7 | mở = cao = thấp = đóng = giá sàn | khóa sàn cả phiên (dấu hiệu dồn ứ nặng nhất) |

- Ý nghĩa của trọng số: mức giao dịch thường ngày của mã trước phiên t; không dùng giá trị giao dịch của chính ngày t
  (khi khóa sàn, giá trị ngày t gần bằng 0 và sẽ làm F1 đánh giá thấp mức kẹt sàn).
- Trắng bên mua cả phiên (Huy yêu cầu 30/11/2026): dữ liệu không có sổ lệnh nên không quan sát trực tiếp dư bán sàn.
  Proxy: mã không khớp lệnh tại t mà phiên trước của mã đang ở trạng thái nằm sàn (kể cả nằm sàn theo proxy, nên lan
  qua các phiên không khớp liên tiếp) được tính là nằm sàn và khóa sàn cả phiên, vào F1, F6, F7. Chỉ dùng t và t−1.
  Proxy không nhận ra ngày trắng bên mua đầu tiên (phiên trước chưa nằm sàn).
- F4 giữ cách đếm số mã có khớp lệnh (không áp proxy), nên bản tính theo số mã vẫn được báo cáo song song (Proposal 6.2).
- Quy tắc F7 giữ nguyên: bỏ F7 nếu |r(F7, F6)| > 0,7 trên 2009–2015.

## 4. Hạn chế
- Mã vốn hóa lớn nhưng ít giao dịch có trọng số thấp.
- Khi một mã nằm sàn nhiều phiên, giá trị giao dịch giảm nên trọng số của mã giảm dần sau vài phiên.
- Dồn ứ thật (dư bán ở giá sàn) nằm trong sổ lệnh, không có trong dữ liệu; F6, F7 và proxy trắng bên mua chỉ là dấu hiệu gián tiếp.
- Proxy trắng bên mua: 4.807 dòng mã-ngày (1.577 chuỗi; trung vị 1 phiên, dài nhất 154 phiên). Chuỗi dài nhiều khả năng là
  tạm ngừng giao dịch hoặc mất thanh khoản chứ không phải trắng bên mua; ảnh hưởng tự giảm vì trọng số về 0 sau khoảng
  20 phiên không giao dịch. Phần trọng số của proxy trong một phiên lớn nhất 0,31% (11/04/2014), trung bình ≈ 0%.

## Duyệt
- [x] Huy duyệt (30/11/2026)
