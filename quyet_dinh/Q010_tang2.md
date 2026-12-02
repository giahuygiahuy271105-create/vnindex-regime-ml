# Q010 – Quy tắc vận hành tầng 2 (M1–M3)

- Ngày: 01/12/2026
- Trạng thái: Đã duyệt (mục 1–5: 01/12/2026; mục 6: 02/12/2026; Huy chọn (a))
- Phạm vi: làm rõ Proposal 5.5 và Q002 mục 3–5 ở những chỗ chưa đủ để viết code. Q001–Q009 không bị sửa.
- Thời điểm: sau T1, trước khi chạy tầng 2 trên bất kỳ mốc nào.

## 1. C của logistic L1 (M2)

- Chọn riêng cho từng phiên bản (A, A', B, A0), mỗi phiên bản chọn một lần trên dữ liệu của chính nó đến 31/12/2015; cố định cho mọi mốc.
- CV 5 khối thời gian liền nhau; tiêu chí deviance; 1-SE nghiêng về điều chuẩn mạnh hơn (C nhỏ hơn); lưới C = 10^k, k ∈ {−3; −2,5; …; 2} (Proposal 5.5). Lọc vĩ mô và z-score chạy lại trong từng fold. Nhãn = trạng thái Jump Model fit trên dữ liệu của phiên bản đến 31/12/2015.
- Lý do: B có thêm 7 feature breadth nên mức điều chuẩn phù hợp có thể khác.

## 2. Họ classifier chính (M3)

- Chọn một lần trên phiên bản A, tại mốc 31/12/2015, theo BAC trên V ở ngưỡng 0,5 và 1-SE theo thứ tự logistic < random forest < XGBoost (Proposal 5.5); dùng chung cho A, A', B, A0.
- Lý do: H_B so B với A' bằng cùng một họ classifier.

## 3. Nhãn chấm BAC và báo động giả trên V

- Nhãn LT (15, 15) tính lại tại τ (chỉ dùng giá ≤ τ, đến t*), cùng nhãn tham chiếu với OOS. Nhãn Jump Model chỉ làm target huấn luyện.

## 4. HAC trong bước lọc vĩ mô

- Theo quy trình khuyến nghị của Newey & West (1994, tr. 634–635, pt. 2.2): kernel Bartlett; làm trắng sơ bộ h_t = Z_t·û_t bằng VAR(1); n = ⌊4(T/100)^{2/9}⌋; σ̂_j, ŝ⁽¹⁾, ŝ⁽⁰⁾, γ̂ = 1,1447·{(ŝ⁽¹⁾/ŝ⁽⁰⁾)²}^{1/3}; m = ⌊γ̂·T^{1/3}⌋; tô màu lại bằng (I − Â)⁻¹. Trọng số w = (0, 1)′ (hệ số của Bear). Tự viết bằng numpy, không cài thêm thư viện.

## 5. Độ nhạy theo λ của nhãn (Q002 mục 4)

- Chỉ cho phiên bản A với họ chính; λ ∈ {5, 15, 50, 150, 500}, thay đồng thời λ của nhãn tầng 2, của mốc báo động giả trên V và của Jump Model online OOS (mốc so sánh của H2).

## 6. Z-score breadth khi dữ liệu huấn luyện thiếu một giai đoạn biên độ

- Vấn đề: Q001 z-score breadth riêng cho giai đoạn biên ±5% (2009 → 14/01/2013) và ±7% (từ 15/01/2013). Ở bước chọn ngưỡng, dữ liệu huấn luyện là đoạn C (từ 09/01/2009 đến trước V). Tại 29/119 mốc (τ từ 31/12/2015 đến 16/05/2018), t* là 24/08/2015, 05/11/2015 hoặc 21/01/2016, nên C kết thúc trong 08/2012 – 04/01/2013 và không có phiên nào thuộc giai đoạn ±7%, trong khi V gần trọn trong giai đoạn ±7%. Chỉ phiên bản B, chỉ bước chọn ngưỡng bị ảnh hưởng; bước fit đến τ luôn có đủ hai giai đoạn.
- Quyết định (a): giai đoạn có < 252 phiên trong dữ liệu huấn luyện thì lấy mean/sd của giai đoạn đó trên mọi dữ liệu ≤ τ; chỉ áp cho breadth; số mốc dùng quy tắc này được đếm (cột co_zscore trong m1_moc.csv).
- Các phương án đã xét: (a) giai đoạn có < 252 phiên trong dữ liệu huấn luyện thì lấy mean/sd của giai đoạn đó trên mọi dữ liệu ≤ τ (không look-ahead; thống kê chứa phân phối feature của V); (b) dùng mean/sd gộp hai giai đoạn trên C; (c) B dùng ngưỡng 0,5 và gắn cờ ở các mốc đó.

## Duyệt

- [x] Huy chọn (a) cho mục 1–5 – 01/12/2026
- [x] Huy chọn (a) cho mục 6 – 02/12/2026
