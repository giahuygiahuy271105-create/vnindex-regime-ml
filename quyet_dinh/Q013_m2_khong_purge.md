# Q013 – CV của M2 giữ không có khoảng loại; báo cáo độ vững; các lựa chọn chốt trước OOS

- Ngày: 02/12/2026
- Trạng thái: Đã duyệt 02/12/2026 (Huy chọn giữ thiết kế)
- Phạm vi: bổ sung Q010 mục 1 (M2) và ghi lại các lựa chọn một lần tại 31/12/2015. Q010, Q011, Q012 không bị sửa.
- Thời điểm: sau R0, trước R1. Chưa chấm metric OOS nào. Mọi số liệu dưới đây dùng dữ liệu đến 31/12/2015.

## 1. Vấn đề

- CV 5 khối liền nhau của M2 có train ở cả hai phía của khối test. Phiên train ngay sau khối test mang thông tin của khối test qua feature EWM (halflife dài nhất 63 phiên); nhãn Jump Model giải đường đi trên toàn bộ dữ liệu đến τ0 nên nhãn sát biên phụ thuộc khối test.
- M2 là bước chọn duy nhất có dữ liệu huấn luyện nằm sau dữ liệu đánh giá. T1, M1 tại mỗi mốc, quy tắc ngưỡng (C trước V), M3 và h đều là holdout tiến; S4–S7 dùng hai bộ chuỗi mô phỏng độc lập.
- Mọi tín hiệu OOS sinh theo walk-forward nhân quả; leakage trong CV của M2 chỉ có thể làm chọn C kém tối ưu, không đưa thông tin sau τ vào tín hiệu.

## 2. Quyết định

- Giữ thiết kế đã đăng ký: CV của M2 không có khoảng loại (e = 0).
- Báo cáo độ vững bằng `scripts/m2_do_vung_purge.py`: bỏ khỏi train e phiên trước và sau mỗi khối test, e ∈ {0, 21, 63, 126}. Kết quả chỉ báo cáo, không dùng cho lựa chọn nào.
- Nghiên cứu giữ thiết kế ban đầu e = 0 để tuân thủ tính đăng ký trước (preregistration), đồng thời thực hiện kiểm tra độ nhạy theo chuẩn mực purging/embargo của López de Prado (2018, tr. 105–107) và ghi nhận sự dịch chuyển của tham số C ở bản A vào phần Thảo luận hạn chế.
- López de Prado (2018): k-fold CV hỏng trong tài chính vì quan sát không IID, và rò rỉ xảy ra khi tập train chứa thông tin cũng có trong tập test (tr. 104); purging bỏ khỏi train các quan sát có nhãn chồng thời gian với nhãn của tập test, embargo bỏ các quan sát train ngay sau tập test vì feature có tương quan chuỗi (tr. 105); khoảng embargo h ≈ 0,01T thường đủ (tr. 107).
- Lưới e là lựa chọn của khóa luận: 21 = một chu kỳ refit, gần mức 0,01T ≈ 25 phiên (T = 2.490 phiên huấn luyện của A); 63, 126 = một và hai lần halflife dài nhất của feature. Khoảng loại áp cả hai phía khối test: phía sau là embargo, phía trước là purging, vì nhãn Jump Model được giải trên cả đoạn nên nhãn sát biên phụ thuộc khối test.
- C gần như bất biến theo e (mục 3); chọn e sau khi đã thấy bảng độ nhạy sẽ là một lần chọn theo kết quả.

## 3. Kết quả độ vững (τ0 = 31/12/2015)

| Phiên bản | e = 0 | e = 21 | e = 63 | e = 126 |
|---|---|---|---|---|
| A | 0,1 | 0,1 | 0,316 | 0,316 |
| A′, B, A0, A_bo08 | 0,316 | 0,316 | 0,316 | 0,316 |

- Ở e = 21 (gần 0,01T), C của mọi phiên bản không đổi. Chỉ A đổi một nấc khi e ≥ 63, về phía điều chuẩn nhẹ hơn; deviance của A tại C = 0,1 nằm sát ranh giới 1-SE.
- H_B (B so với A′) không bị ảnh hưởng. H2 và H3a, H3b dùng phiên bản A với C = 0,1; C = 0,316 là điểm nhạy cần nêu trong phần hạn chế.

## 4. Các lựa chọn chốt trước OOS

Chạy `python scripts/m1_tang2.py --chi-chon --breadth-rule tau` trên máy Huy (env thesis, xgboost 2.1.1), 02/12/2026 14:16, dữ liệu cắt khi đọc tại 31/12/2015:

- M2: C = 0,1 (A); 0,316 (A′, B, A0, A_bo08).
- M3: BAC trên V ở ngưỡng 0,5 – logistic 0,6408; rf 0,6435; xgb 0,6417; SE 0,0195 → họ chính logistic (1-SE).
- h = 2 (h = 0: không ngưỡng nào đạt, BAC 0,615, báo động giả 3,04/năm; h = 2: ngưỡng 0,70, BAC 0,618, báo động giả 1,69/năm).
- Mốc τ0: t* 24/08/2015; C 03/01/2006 → 06/08/2012; V 07/08/2012 → 24/08/2015; Jump Model online 1,69 báo động giả/năm trên V.
- Trùng với kết quả của bản chạy trên cloud (logistic, rf).

## Duyệt

- [x] Huy chọn giữ thiết kế, báo cáo độ vững – 02/12/2026
- [x] Huy duyệt văn bản – 03/12/2026 (trích dẫn López de Prado 2018 bổ sung cùng ngày, sau khi có PDF)
