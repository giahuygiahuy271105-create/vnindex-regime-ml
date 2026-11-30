# Quy ước làm việc

## Vai trò
- Huy quyết định mô hình, tham số và cách xử lý. Claude viết code và đề xuất.
- Mọi đề xuất phải kèm: nguồn có PDF trong Zotero và số trang đã đọc, cách làm, các kết quả có thể xảy ra.
  Lựa chọn không có nguồn ghi rõ "lựa chọn của khóa luận".
- Trước khi viết code mới: nêu kế hoạch và các điểm có thể leakage, chờ Huy đồng ý.
- Khi thấy hai quyết định của Huy mâu thuẫn nhau (trong Proposal, file quyết định, kế hoạch hay chat): dừng việc đang làm và báo Huy ngay, nêu rõ hai quyết định và chỗ mâu thuẫn.

## Trích dẫn
- Chỉ trích dẫn trang đã đọc thật trong PDF có trong Zotero.

## Git
- Chỉ commit, tag khi Huy yêu cầu trong phiên làm việc. Huy push.
- Không force-push, amend, rebase, reset --hard hay sửa lịch sử.
- File trong quyet_dinh/ đã commit thì không sửa; thay đổi ghi thành file quyết định mới, Huy duyệt.

## Dữ liệu
- data/ chỉ đọc qua script trong repo; không đọc tay rồi chép số.
- Không commit dữ liệu, PDF, khóa API hay mật khẩu.
- Không dùng dữ liệu năm 2026.
- Không dùng dữ liệu sau 31/12/2015 cho bất kỳ lựa chọn nào (mô hình, ngưỡng, λ, siêu tham số, biến).

## Chống leakage (bắt buộc có test)
1. Tín hiệu tại t chỉ dùng dữ liệu ≤ t; hành động từ phiên t+1. Test cắt chuỗi: thêm dữ liệu sau t không đổi tín hiệu tại t.
2. Nhãn dùng tại mốc τ chỉ được tính từ dữ liệu ≤ τ. Nhãn chỉ làm target, không làm feature.
3. Chuẩn hóa, lọc biến, chọn siêu tham số chỉ trên dữ liệu huấn luyện của chính lần fit đó (kể cả từng fold CV).
4. Dữ liệu Mỹ và Hồng Kông ngày d chỉ dùng cho phiên VN d+1; ngày thiếu chỉ forward-fill.
5. Không dùng xác suất smoothed, Viterbi hay chuỗi trạng thái giải toàn mẫu để tạo tín hiệu.

## Chạy OOS 2016–2025
- Chỉ chạy khi tag pre-oos nằm trong lịch sử HEAD và không còn thay đổi chưa commit (trừ nhat_ky_chay.csv).
- Mỗi lần chạy ghi một dòng vào nhat_ky_chay.csv (dùng cho N̂ của Deflated Sharpe Ratio).
- Không chỉnh thiết kế sau khi xem kết quả OOS.

## Môi trường
- Chỉ dùng conda env `thesis`. Không cài gói khi Huy chưa đồng ý; gói mới ghi vào requirements.txt.

## Zotero
- Chỉ ghi khi Huy cho phép; xóa thì chuyển vào Thùng rác, không xóa hẳn.

## Đặt tên
- Script: scripts/<mã bước>_ten.py theo mã bước trong kế hoạch (vd scripts/d1_vnindex.py). Đầu ra: data/processed/bXX_*. Báo cáo: bXX_kiem_dinh.txt. Hình: hinh/bXX_*.
