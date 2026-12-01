# Q009 – Quy tắc vận hành walk-forward tầng 1 (T1) và phân tích thăm dò feature

- Ngày: 01/12/2026
- Trạng thái: Đã duyệt 01/12/2026 (Huy chọn (a) cho cả ba mục)
- Phạm vi: làm rõ Proposal 5.3, 5.5 cho T1; ghi một phân tích thăm dò. Q001–Q008 không bị sửa.
- Thời điểm: sau S4–S7, trước khi chạy bất kỳ mô hình nào trên OOS 2016–2025.

## 1. Tiêu chí hội tụ HMM tại mỗi mốc refit

- Dùng tiêu chí Q006: BFGS thành công; hoặc BFGS dừng vì precision loss, max |∂ℓ/∂θᵢ| ≤ 0,01 và Hessian của −ℓ xác định dương.
- Mốc không hội tụ giữ tham số của mốc hội tụ gần nhất trước đó và được đếm; yêu cầu hội tụ ở ≥ 95% số mốc (kế hoạch T1).
- Lý do: nhất quán với S1; không để kết quả phụ thuộc phiên bản thư viện.

## 2. Điểm khởi đầu khi refit

- Mỗi mốc ước lượng độc lập: 1 điểm từ dữ liệu + 4 điểm ngẫu nhiên, như Proposal 5.3. Không dùng tham số mốc trước làm điểm khởi đầu.
- Lý do: đúng văn bản đã đăng ký; tham số tại τ chỉ phụ thuộc dữ liệu ≤ τ và seed của mốc.

## 3. Phân tích thăm dò: feature thay thế cho Jump Model

- Thực hiện sau T1, M1–M3 nếu còn thời gian: Jump Model với bộ 15 feature của Aydınhan et al. (2024, Algorithm 1, tr. 7 bản PDF), chạy lại trên đúng các chuỗi S3 (sinh lại từ seed).
- Vai trò: thăm dò, không dùng để kết luận H1b; trả lời câu hỏi "Jump Model thua do mô hình hay do bộ feature".
- Lý do: S4–S7 cho thấy hai feature Sortino của bộ Shu et al. (2024a, tr. 10–11) kéo tâm cụm theo xu hướng, trong khi regime 2006–2015 khác nhau chủ yếu ở biến động; Nystrup et al. (2021, tr. 9) dùng độ lệch chuẩn trượt cho trường hợp regime nằm ở mô men bậc hai.

## Ghi chú (không phải quyết định mới)

- λ = 5/3 (S4) cố định cho Jump Model online ở mọi mốc, cho nhãn tầng 2 và mốc so sánh của H2; không tune lại trên dữ liệu thật (Proposal 5.4, Q001 mục 1, Q002 mục 4). Độ nhạy H2 theo λ ∈ {5, 15, 50, 150, 500} báo cáo ở Chương 4.
- LT online không gộp pha Bull ngắn (việc gộp cần dữ liệu sau t); trước lần xác nhận đầu tiên là Bull.

## Kết quả T1 (máy Huy, env `thesis`, scipy 1.17.1)

- Gaussian HMM hội tụ (Q006) ở 119/119 mốc; Student-t HMM ở 114/119 mốc (95,8%, đạt yêu cầu ≥ 95%), 5 mốc dùng tham số mốc trước.
- Cùng code chạy trên môi trường cloud (scipy 1.18.1): Student-t 112/119 (94,1%). Các mốc khó nằm ở vùng log-likelihood rất phẳng theo ν (ν ≈ 26–35); gradient lớn nhất 0,011–0,066, Hessian xác định dương. Ghi là hạn chế về độ ổn định số học; Student-t chỉ là baseline mô tả trên OOS. Bản chính thức là bản chạy trên máy Huy.
- Nhãn Jump Model λ = 5/3 trên 2006–2015 (mô tả): 3,95 lần đổi/năm, tỷ lệ Bear 0,566.

## Duyệt

- [x] Huy chọn (a) cho mục 1, 2, 3 – 01/12/2026
- [x] Huy duyệt T1 – 01/12/2026
