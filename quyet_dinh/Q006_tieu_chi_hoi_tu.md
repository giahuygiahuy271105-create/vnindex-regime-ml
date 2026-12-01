# Q006 – Tiêu chí hội tụ khi ước lượng DGP

- Ngày: 01/12/2026
- Trạng thái: Đã duyệt 01/12/2026
- Phạm vi: định nghĩa "hội tụ" trong tiêu chí S1 và quy tắc dự phòng MS-GARCH của Proposal 5.4. Q001–Q005 không bị sửa.
- Thời điểm: sau khi chạy S1 trên máy của Huy, trước S3. Chưa có chuỗi mô phỏng nào được chấm bằng metric 5.2.

## Vấn đề

Code S1 coi "hội tụ" là cờ `success` của BFGS trong scipy. Cùng dữ liệu, cùng seed, cùng code:

| MS-GARCH đầy đủ, nhiễu chuẩn | Môi trường cloud (scipy 1.18.1) | Máy Huy, env `thesis` (scipy 1.17.1) |
|---|---|---|
| Log-likelihood | −4.324,650 | −4.324,650 |
| Tham số | trùng đến khoảng 4 chữ số | |
| Hessian của −log-likelihood | xác định dương | xác định dương |
| Cờ BFGS | thành công | "precision loss" |
| Nhánh MS-GARCH | đầy đủ | F2 (bỏ MS-GARCH) |

Hai môi trường đến cùng một điểm cực đại; tại điểm đó max |∂ℓ/∂θᵢ| của log-likelihood tổng ≈ 0,002 (đo trên môi trường cloud, sai phân trung tâm). "Precision loss" nghĩa là bước tìm theo đường cuối cùng không tìm được điểm tốt hơn do sai số dấu phẩy động, không có nghĩa là chưa đến cực đại. Giữ định nghĩa cũ làm một DGP chính của H1 bị loại vì phiên bản thư viện.

## Quyết định

Một lần ước lượng **hội tụ** khi:
1. BFGS báo thành công; hoặc
2. BFGS dừng vì precision loss (mã trạng thái 2), max |∂ℓ/∂θᵢ| ≤ **0,01** tại nghiệm (log-likelihood tổng, θ là tham số không ràng buộc, sai phân trung tâm bước 10⁻⁵), và Hessian của −ℓ xác định dương.

Dừng vì hết số vòng lặp không được áp ngoại lệ ở điều 2.

- Nguồn: Hamilton (1994, tr. 137): lặp "until some convergence criterion is satisfied, such as that the gradient vector … is within some specified tolerance of zero", hoặc khi thay đổi của tham số hay log-likelihood nhỏ hơn một ngưỡng. Hessian xác định dương là điều kiện bậc hai để điểm dừng là cực đại.
- Ngưỡng 0,01 không lấy từ tài liệu. Lý do: một thay đổi 0,01 của log-likelihood nhỏ hơn nhiều so với 3,84 (giá trị tới hạn 5% của thống kê LR một bậc tự do). Ngưỡng được đặt sau khi đã thấy gradient tại nghiệm (≈ 0,002); ngưỡng chỉ liên quan đến sai số số học, không liên quan đến kết quả nhận diện.
- Log S1 ghi cả cờ BFGS, max |gradient| và kết luận hội tụ theo Q006.
- Phạm vi áp dụng: ước lượng DGP (`dgp.fit`, S1). Cờ hội tụ của HMM trong S3 chỉ là chẩn đoán, không quyết định gì; giữ nguyên cờ BFGS.

## Lưu ý không phải quyết định

- Ở regime Bear của MS-GARCH, a0 ước lượng gần 0 trên cả hai môi trường (cloud 9×10⁻⁶; máy Huy 2×10⁻⁶), so với ngưỡng "chạm biên" 10⁻⁶. Bản đầy đủ vẫn đạt nhưng sát ngưỡng. Trong regime này phương sai được duy trì bởi a1·(r − μ₁)² với μ₁ ≈ −1,52, nên a0 ≈ 0 vẫn cho mô hình hợp lệ. Không đổi ngưỡng.

## Kết quả có thể

- MS-GARCH đầy đủ được chọn trên cả hai môi trường (dự kiến): S3 chạy với 4 DGP như Proposal 5.4.
- Bản đầy đủ có gradient > 0,01 hoặc Hessian không xác định dương: quy tắc dự phòng F1/F2 của Proposal 5.4 áp dụng như cũ.

## Kết quả S1 sau Q006 (máy Huy, env `thesis`, scipy 1.17.1)

| Mô hình | Cờ BFGS | max \|gradient\| | Hessian xác định dương | Hội tụ (Q006) |
|---|---|---|---|---|
| MS Gaussian | thành công | 1,38×10⁻³ | Có | Có |
| MS-AR(1) Gaussian | thành công | 1,96×10⁻³ | Có | Có |
| MS-GARCH đầy đủ, nhiễu chuẩn | precision loss | 5,94×10⁻³ | Có | Có |
| MS-GARCH đầy đủ, nhiễu t | precision loss | 1,72×10⁻² | Có | Không |
| GARCH(1,1)-t | thành công | 1,56×10⁻³ | Có | Có |

- Nhánh MS-GARCH: đầy đủ, nhiễu chuẩn (BIC 8.727,5), giống môi trường cloud. Phục hồi tham số: \|z\| lớn nhất 1,81.
- S2 (4 DGP, 8 tiến trình): 42,0 giây mỗi chuỗi; ước tính 2,3 giờ cho 200 + 200 chuỗi mỗi DGP, dưới ngân sách 20 giờ → 200 + 200.

## Duyệt

- [x] Huy duyệt phương án (a) – 01/12/2026
- [x] Huy duyệt văn bản Q006 – 01/12/2026
