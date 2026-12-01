# Q005 – Điều chỉnh sau S1, trước mọi lần chạy mô phỏng S2/S3

- Ngày: 01/12/2026
- Trạng thái: Đã duyệt 01/12/2026
- Phạm vi: bổ sung Proposal 5.3 và 5.4. Q001–Q004 không bị sửa.
- Thời điểm: sau S1 (ước lượng DGP trên 2006–2015), trước S2, S3. Chưa có chuỗi mô phỏng nào được chấm bằng metric 5.2 (độ trễ, bỏ lỡ, báo động giả, BAC). Không dùng dữ liệu sau 2015.
- Lý do chung: mỗi thay đổi dựa trên kết quả ước lượng DGP hoặc chẩn đoán gán nhãn, không dựa trên kết quả nhận diện.

## 1. Thuật toán ước lượng HMM

- Proposal 5.3 ghi "ước lượng EM". Đổi thành: **ML trực tiếp bằng BFGS** trên tham số không ràng buộc. Điểm khởi đầu: 1 điểm từ dữ liệu (EM Gaussian → Viterbi → mô men từng nhóm) + 4 điểm ngẫu nhiên; giữ nghiệm có log-likelihood cao nhất. Student-t HMM: ν chung, ν ∈ (2,05; 40].
- Nguồn: Bulla (2011, tr. 460): hai cách phổ biến để cực đại log-likelihood của HMM là "direct numerical maximization" và thuật toán EM; tác giả giới hạn ν dưới 40.
- Lý do: hai cách cùng tìm ước lượng hợp lý cực đại của một hàm likelihood; code ML trực tiếp đã có test (log-likelihood khớp bộ lọc Hamilton; nghiệm không kém tham số thật); không ảnh hưởng lịch chạy mô phỏng.
- Kết quả có thể: BFGS dừng ở cực trị địa phương trên một số chuỗi. Giảm rủi ro bằng 5 điểm khởi đầu; tỷ lệ hội tụ và tỷ lệ nghiệm tốt nhất đến từ điểm ngẫu nhiên được báo cáo trong `s3_kiem_dinh.txt`.
- Quyết định: phương án (a) (Huy, 01/12/2026).

## 2. DGP MS-AR(1): nhiễu Gaussian thay cho Student-t

- Kết quả S1 với bản Student-t (Proposal 5.4): không hội tụ ("precision loss"), Hessian không xác định dương, ν = 199,98 chạm biên trên 200. Không đạt tiêu chí S1 ("hội tụ, tham số không chạm biên"). Proposal chỉ có phương án dự phòng cho MS-GARCH, không có cho DGP này.
- Bối cảnh: lợi suất vượt rf 2006–2015 có excess kurtosis 0,84, tức đuôi mỏng hơn phân phối t có ν nhỏ. Giả thuyết giải thích (chưa kiểm định): biên độ ±5%/±7% cắt đuôi phân phối lợi suất ngày.
- Quyết định: dùng **MS-AR(1) Gaussian** (ν = ∞). Ước lượng thử trên cùng dữ liệu: hội tụ, Hessian xác định dương, không chạm biên, BIC 8.756,5 (bản t: 8.765,2).
- Lý do giữ DGP: vai trò của nó là xấp xỉ hiệu ứng dồn biến động của biên độ giá (Kim & Rhee 1997, tr. 886) bằng thành phần AR(1); vai trò này không phụ thuộc đuôi dày. Gaussian HMM vẫn sai dạng dưới DGP này (thiếu thành phần AR).
- Hệ quả: H1 vẫn dùng quy tắc giao trên hai DGP sai dạng có regime (MS-AR(1) Gaussian và MS-GARCH), như Proposal 6.1.
- Quyết định: phương án (a) (Huy, 01/12/2026).

## 3. Định nghĩa Bear: trạng thái có độ lệch chuẩn cao hơn

- Thay định nghĩa của Proposal 5.3 (HMM: trạng thái có trung bình thấp hơn; Jump Model: trạng thái có lợi suất vượt rf tích lũy thấp hơn) và trạng thái thật của DGP ở 5.4 (trung bình không điều kiện thấp hơn).
- Lý do: các regime ước lượng trên 2006–2015 khác nhau chủ yếu ở biến động (MS Gaussian: σ 0,96 so với 2,31; c 0,009 so với −0,040 %/phiên). Chẩn đoán gán nhãn trên 40 chuỗi mỗi DGP (seed riêng 99991; chỉ đo dấu tương quan giữa trạng thái ước lượng và trạng thái thật trên đoạn huấn luyện, không đo metric 5.2), theo định nghĩa cũ:

  | Tỷ lệ chuỗi bị gán nhãn Bear ngược | MS Gaussian | MS-AR(1) (bản t) | MS-GARCH |
  |---|---|---|---|
  | Gaussian HMM | 27,5% | 42,5% | 0% |
  | Jump Model (λ = 50) | 32,5% | 27,5% | 2,5% |

  Chuỗi bị gán ngược cho tín hiệu ngược (BAC ≈ 1 − BAC đúng), và Proposal 5.4 không cho ghép nhãn bằng hoán vị. Kết quả H1 khi đó phản ánh may rủi gán nhãn hơn là khả năng phát hiện.
- Định nghĩa vận hành:
  - Gaussian HMM, Student-t HMM: trạng thái có σ ước lượng lớn hơn (nhiễu t chuẩn hóa phương sai 1, nên σ là độ lệch chuẩn).
  - Jump Model: trạng thái có độ lệch chuẩn của r lớn hơn trên cửa sổ huấn luyện. Khi chỉ còn một trạng thái, mọi ngày là Bull.
  - Trạng thái thật của DGP: MS Gaussian và MS-AR(1) theo σ_k. MS-GARCH theo độ lệch chuẩn thực nghiệm của r trong từng regime trên 100.000 phiên mô phỏng (seed 20061231), vì phương sai có điều kiện phụ thuộc đường đi nên không có σ_k cố định.
- Nguồn: Bulla (2011, tr. 470) đặt tên trạng thái "low risk"/"high risk" theo độ lệch chuẩn có điều kiện, và kết luận các ước lượng "confirm the link between periods of high volatility and falling stock prices".
- Phạm vi ảnh hưởng:
  - Mô phỏng (H1a, H1b): định nghĩa mới cho cả mô hình và trạng thái thật.
  - Dữ liệu thật: Jump Model online và nhãn tầng 2 dùng định nghĩa mới, nên H2, H_B, H3 chịu ảnh hưởng gián tiếp.
  - Không đổi: nhãn tham chiếu LT và cách chấm OOS (5.1, 5.2); hai heuristic (tín hiệu đã có hướng).
- Hạn chế (nêu ở Chương 3 và 5): trạng thái biến động cao không nhất thiết là thị trường giá xuống. Trên OOS, độ lệch giữa hai khái niệm hiện ra khi so tín hiệu với nhãn LT.
- Quyết định: phương án (A) (Huy, 01/12/2026).

## 4. Kết quả S1 sau điều chỉnh

Chạy lại `scripts/s1_uoc_luong_dgp.py` sau mục 2 và 3 (log: `data/processed/s1_kiem_dinh.txt`; Python 3.13.18, numpy 2.5.3, scipy 1.18.1, pandas 3.0.5):

| DGP | Hội tụ | Hessian xác định dương | Chạm biên | Phục hồi tham số, \|z\| lớn nhất (tiêu chí < 2) |
|---|---|---|---|---|
| MS Gaussian | Có | Có | Không | 1,63 |
| MS-AR(1) Gaussian | Có | Có | Không | 1,76 |
| MS-GARCH (bản đầy đủ, nhiễu chuẩn; BIC nhỏ nhất trong các bản hợp lệ) | Có | Có | Không | 1,81 |
| GARCH(1,1)-t (null) | Có | Có | Không | 0,62 |

- Nhãn Bear của MS Gaussian và MS-GARCH không đổi so với lần chạy đầu (regime có trung bình thấp hơn cũng là regime có độ lệch chuẩn cao hơn). MS-GARCH: regime Bear có μ = −1,52 %/phiên, độ lệch chuẩn thực nghiệm 2,21 so với 1,57, xác suất dừng 0,088, thời gian trung bình 2,7 phiên.
- Chẩn đoán gán nhãn sau mục 3 (cùng 40 chuỗi mỗi DGP, seed 99991):

  | Tỷ lệ chuỗi bị gán nhãn Bear ngược | MS Gaussian | MS-AR(1) Gaussian | MS-GARCH |
  |---|---|---|---|
  | Gaussian HMM | 0% | 0% | 0% |
  | Jump Model (λ = 50) | 10,0% | 5,0% | 12,5% |

- Với Jump Model ở λ = 50, tương quan trung vị giữa trạng thái ước lượng và trạng thái thật trên đoạn huấn luyện chỉ 0,09–0,12, nên dấu của tương quan dao động quanh 0 trên một phần chuỗi. Đây là đặc điểm của mô hình ở λ này, không phải lỗi gán nhãn; không thay đổi thiết kế, kết quả nhận diện được đo ở S3.
- Môi trường: S1 chạy trong môi trường cloud do máy ảo trên máy Huy không có scipy. Huy chạy lại trong env `thesis` để tái lập.

## Duyệt

- [x] Huy chọn mục 1 (a), mục 2 (a), mục 3 (A) – 01/12/2026
- [x] Huy duyệt văn bản Q005 – 01/12/2026
