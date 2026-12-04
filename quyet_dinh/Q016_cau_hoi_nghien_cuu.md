# Q016 – Khung câu hỏi nghiên cứu thay cho giả thuyết

- Ngày: 04/12/2026
- Trạng thái: Chờ duyệt
- Phạm vi: cách trình bày Proposal mục 2, mục 6 và Chương 4; nhãn đầu ra của e1_e2_cham_oos.py, e3_e4_do_nhay.py, b1_b3_backtest.py. Q001–Q015 không bị sửa.
- Thời điểm: sau R2, R3, E1–E4, B1–B3 (đã có kết quả OOS). Không chỉnh mô hình, dữ liệu, tham số, phép thử, ngưỡng hay số chiến lược của DSR.

## 1. Cấu trúc

- Khóa luận trình bày 3 câu hỏi nghiên cứu, mỗi câu có 2 câu hỏi con; không dùng thuật ngữ "giả thuyết".
- Mỗi câu hỏi con được trả lời ở một trong ba mức: **CÓ**, **KHÔNG**, **CHƯA ĐỦ BẰNG CHỨNG**.
  - CÓ: đạt mọi tiêu chí đã chốt.
  - KHÔNG: vi phạm một điều kiện xác định không phải phép thử thống kê (ví dụ điều kiện báo động giả của RQ2).
  - CHƯA ĐỦ BẰNG CHỨNG: không vi phạm điều kiện xác định nào nhưng phép thử thống kê không bác bỏ H0 (Q002: không bác bỏ H0 được đọc là chưa đủ bằng chứng).

| Câu hỏi | Câu hỏi con | Nhãn cũ | Bằng chứng chính | Kiểm tra độ vững |
|---|---|---|---|---|
| RQ1. Trên VN-Index 2016–2025, nới lỏng giả định Gaussian có làm detector tầng 1 ít báo động giả và ít nhấp nháy hơn Gaussian HMM không, và độ trễ phát hiện thay đổi thế nào? | RQ1.1 Student-t HMM; RQ1.2 Jump Model | H1a; H1b | OOS, mô tả: báo động giả/năm (cửa sổ 20), nhấp nháy/năm, BAC theo nhãn LT (15, 15), độ trễ từng đợt (e1_kiem_dinh.txt, e1_bang4.csv, e1_bang5_dot.csv) | Mô phỏng S6–S7: so khớp tốc độ, sign test, quy tắc giao trên carry và MS-GARCH (Q002 §6, Q005; s4_s7_kiem_dinh.txt) |
| RQ2. Detector học máy học nhãn Jump Model có phát hiện Bear sớm hơn Jump Model online không? | RQ2.1 A logistic so với Jump Model online; RQ2.2 B logistic (có breadth) so với A' logistic | H2; H_B | Sign test một phía trên 5 đợt Bear OOS và điều kiện báo động giả/năm OOS (Q002, Q007, Q015) | E3: nhãn LT khác, cửa sổ 10 và 40, họ rf và xgb, λ khác, bỏ pha cuối |
| RQ3. Tín hiệu học máy có tạo giá trị kinh tế sau phí không? | RQ3.1 so với buy-and-hold; RQ3.2 so với MA 10 và volatility | H3a; H3b | Δ Sharpe, phép thử C và A (Ledoit & Wolf 2008), quy tắc giao rồi Holm k = 3 (Q015) | DSR (M = 9, Q014), độ nhạy phí và rf; drawdown chỉ mô tả |

## 2. RQ1: bằng chứng chính là OOS

- Lý do: cấu trúc khóa luận theo khung câu hỏi nghiên cứu của Khoa. Bằng chứng chính của RQ1 chuyển từ phép thử trên mô phỏng (Q002 §6) sang so sánh trên OOS; phép thử mô phỏng giữ nguyên và báo cáo đầy đủ ở mục kiểm tra độ vững. Khóa luận không ghi câu giải trình về việc chuyển đổi này (Huy quyết định 04/12/2026).
- Khi viết: không mô tả bằng chứng OOS của RQ1 là đã xác định trước khi chạy OOS; báo cáo đủ kết quả S6–S7, kể cả phần không đạt.
- OOS cho RQ1 chỉ mô tả, không có phép thử: 5 đợt Bear, nhãn tham chiếu do nghiên cứu xây dựng.
- Trả lời (mô tả):
  - RQ1.1 – KHÔNG: Student-t HMM gần như trùng Gaussian HMM (34 so với 35 báo động giả; 3,43 so với 3,53 mỗi năm; nhấp nháy 12,1 so với 12,5; độ trễ bằng nhau ở cả 5 đợt). Mô phỏng cùng chiều: không đạt quy tắc giao.
  - RQ1.2 – CÓ về báo động giả và nhấp nháy: 1,41 so với 3,53 mỗi năm; 4,9 so với 12,5; BAC 0,718 so với 0,622. Độ trễ không đồng nhất: nhanh hơn 1 đợt (2019–2020: 16 so với 54 phiên), chậm hơn 2 đợt (2018: 9 so với 7; 2022: 66 so với 6), bằng 2 đợt. Mô phỏng: chỉ đạt trên MS-GARCH (199/200 chuỗi); trên carry và MS Gaussian không λ nào đạt tốc độ của Gaussian HMM, nên không đạt quy tắc giao.

## 3. RQ2 và RQ3: tiêu chí giữ nguyên, đổi mức trả lời

- RQ2.1 – KHÔNG: nhanh hơn 3/5 đợt, p = 0,5 (chưa đủ bằng chứng về tốc độ); báo động giả 1,81 so với 1,41 mỗi năm (vi phạm điều kiện).
- RQ2.2 – KHÔNG: nhanh hơn 2/5 đợt, p = 0,8125; báo động giả 2,32 so với 1,71 mỗi năm.
- RQ3.1 – CHƯA ĐỦ BẰNG CHỨNG: Δ Sharpe năm hóa −0,035, p_C = 0,918.
- RQ3.2 – CHƯA ĐỦ BẰNG CHỨNG: so với MA 10 Δ = +0,257, p_C = 0,446; so với volatility Δ = +0,242, p_C = 0,348.
- Mô tả kèm RQ3: max drawdown −26% so với −45% (buy-and-hold); DSR không chiến lược nào đạt 0,95.

## 4. Nhãn trong code

- H1a → RQ1.1, H1b → RQ1.2, H2 → RQ2.1, H_B → RQ2.2, H3a → RQ3.1, H3b_ma → RQ3.2_ma, H3b_vol → RQ3.2_vol, H3 → RQ3.
- Đổi nhãn đầu ra trong e1_e2_cham_oos.py, e3_e4_do_nhay.py (cột gia_thuyet → cau_hoi), b1_b3_backtest.py; thêm khối mô tả RQ1 vào e1_kiem_dinh.txt; thêm test mức trả lời.
- Giữ nguyên m1_tang2.py và s4_s7_phan_tich.py (đã commit, đã chạy dưới tag pre-oos) và tên file đầu ra (e2_h_b_breadth.csv, b2_h3.csv) để giữ chuỗi SHA-256 trong nhật ký.
- Chạy lại ba script chỉ để đổi nhãn. Số liệu phải trùng bản trước; các file không chứa nhãn phải trùng SHA-256.
- Lần chạy lại b1_b3 cùng 9 chiến lược, cùng phí, cùng seed nên không phải thử nghiệm mới: không cộng vào M, N̂ hay V[SR_n] (Q014).

## Duyệt

- [x] Huy duyệt khung và mức trả lời (mục 1–3) – 04/12/2026
- [x] Huy duyệt đổi nhãn code sau khi đối chiếu số liệu (mục 4) – 04/12/2026
