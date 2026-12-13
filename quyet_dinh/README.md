# Quyết định thiết kế

Thư mục này ghi mọi quyết định thiết kế của khóa luận theo thứ tự thời gian. Mỗi file ghi ngày, trạng thái, phạm vi,
thời điểm so với các bước chạy, phương án được chọn và lý do. **File đã commit thì không sửa**: muốn thay đổi thì viết một
file quyết định mới và nêu rõ file đó bổ sung hay thay thế điều gì (ví dụ Q011 thay Q001 mục 3; Q018 thay một câu trong
`ra_soat_leakage.md`).

## Mốc thời gian so với giai đoạn ngoài mẫu (OOS)

| Ngày | Sự kiện |
|---|---|
| 29/11/2026 | Q001–Q002: thiết kế nghiên cứu, trước mọi thí nghiệm |
| 30/11/2026 | Q003–Q004: quy tắc dữ liệu và độ rộng thị trường |
| 01/12/2026 | Q005–Q009: ước lượng DGP, mô phỏng, chọn tham số, walk-forward tầng 1 |
| 01–02/12/2026 | Q010–Q013: tầng 2. Các lần chạy phát triển T1, M1 trên 2016–2025 chỉ sinh tín hiệu, chưa chấm metric; được ghi trong `nhat_ky_chay.csv` và không tính là thử nghiệm của DSR (Q014, Q018) |
| 03/12/2026, 10:54 | Tag **`pre-oos`** (commit `4b42a8e`, gồm Q012–Q014): khóa thiết kế |
| 03/12/2026, 11:08 và 11:18 | Chạy OOS chính thức: tầng 1 (`t1_walk_forward.py`) và tầng 2 (`m1_tang2.py`) qua `r1_chay_oos.py` |
| 03/12/2026 | Q015: quy tắc chấm và backtest, chốt từng mục trước khi tính metric tương ứng |
| 04–07/12/2026 | Q016–Q018: cách trình bày câu trả lời và phạm vi báo cáo DSR, sau khi có kết quả; không đổi mô hình, tham số hay phép thử |
| 08/12/2026 | Cập nhật rà soát leakage (múi giờ Hang Seng, USD/VND) |

Sau tag `pre-oos`, không file code mô hình nào bị sửa; mọi thay đổi trong `scripts/` là file mới (chấm điểm, backtest,
hậu kiểm, hình). Kiểm tra bằng:

```bash
git diff --stat pre-oos..HEAD -- scripts/
```

## Danh mục

| Mã | Ngày duyệt | Nội dung chính | Thời điểm |
|---|---|---|---|
| [Q001](Q001_thiet_ke.md) | 29/11/2026 | Thiết kế: chia mẫu 2005/2006–2015/2016–2025; bảy biến vĩ mô lọc bằng \|t_HAC\| ≥ 1,96; phiên bản A và B so với A′ | Trước mọi thí nghiệm |
| [Q002](Q002_dieu_chinh_truoc_oos.md) | 29/11/2026 | Sign test một phía là phép thử duy nhất của RQ2 (power tiên nghiệm); xử lý đợt hòa; cửa sổ V chọn ngưỡng; λ của nhãn; điều kiện báo động giả | Trước mọi thí nghiệm |
| [Q003](Q003_quy_tac_du_lieu.md) | 30/11/2026 | Mỗi chuỗi một nguồn chính và ít nhất một nguồn đối chiếu; lưu file gốc kèm SHA-256 | Bước dữ liệu D1–D3 |
| [Q004](Q004_trong_so_breadth.md) | 30/11/2026 | Độ rộng thị trường F1–F7 theo thanh khoản thay cho trọng số vốn hóa (tránh thông tin sau t) | Bước D4 |
| [Q005](Q005_dieu_chinh_sau_s1.md) | 01/12/2026 | HMM ước lượng bằng hợp lý cực đại trực tiếp (BFGS); MS-AR(1) nhiễu Gaussian; Bear là trạng thái có độ lệch chuẩn cao hơn | Sau S1, trước mô phỏng |
| [Q006](Q006_tieu_chi_hoi_tu.md) | 01/12/2026 | Tiêu chí hội tụ không phụ thuộc phiên bản scipy (gradient và Hessian khi BFGS dừng vì mất độ chính xác) | Trước S3 |
| [Q007](Q007_dot_bear_vat_moc_oos.md) | 01/12/2026 | Đợt Bear bắt đầu 06/11/2015 vắt qua mốc OOS không vào độ trễ và sign test | Trước khi chấm OOS |
| [Q008](Q008_quy_tac_s4_s6.md) | 01/12/2026 | Quy tắc 1-SE với tiêu chí ít nhấp nháy; độ trễ theo chuỗi; mốc so khớp tốc độ | Trước khi xem kết quả S3 |
| [Q009](Q009_t1_walk_forward.md) | 01/12/2026 | Walk-forward tầng 1: hội tụ tại mỗi mốc, điểm khởi đầu khi ước lượng lại | Trước OOS |
| [Q010](Q010_tang2.md) | 01–02/12/2026 | Tầng 2: chọn C của logistic L1, họ classifier chính, nhãn chấm trên V, HAC khi lọc vĩ mô, z-score breadth | Trước OOS |
| [Q011](Q011_lam_muot_xac_suat.md) | 02/12/2026 | Làm mượt xác suất tầng 2 bằng EWM; halflife chọn một lần trên dữ liệu đến 31/12/2015 | Trước OOS |
| [Q012](Q012_bang_chung_truoc_2016.md) | 02/12/2026 | Căn cứ cho Q010 mục 6 và Q011 chỉ từ dữ liệu đến 31/12/2015 | Trước OOS |
| [Q013](Q013_m2_khong_purge.md) | 02/12/2026 | Giữ kiểm định chéo không có khoảng loại (purging); báo cáo độ vững; các lựa chọn chốt tại 31/12/2015 | Trước OOS |
| [Q014](Q014_dsr_so_thu_nghiem.md) | 03/12/2026 | Chỉ lần chạy có tính Sharpe mới là một thử nghiệm của Deflated Sharpe Ratio | Trước OOS |
| [Q015](Q015_quy_tac_cham_va_backtest.md) | 03/12/2026 | Quy tắc chấm OOS (pha cuối chưa xác nhận, tín hiệu bật sẵn) và backtest (thời điểm giao dịch, phí, phép thử) | Sau khi sinh tín hiệu, trước khi tính metric |
| [Q016](Q016_cau_hoi_nghien_cuu.md) | 04/12/2026 | Ba câu hỏi nghiên cứu, ba mức trả lời Có / Không / Chưa đủ bằng chứng; tiêu chí giữ nguyên | Sau khi có kết quả |
| [Q017](Q017_calmar_va_duyet_q016.md) | 04/12/2026 | Thêm tỷ số Calmar (mô tả) vào bảng backtest; ghi nhận duyệt Q016 mục 4 | Sau khi có kết quả |
| [Q018](Q018_dsr_pham_vi_va_so_thu_nghiem.md) | 07/12/2026 | Xác nhận Q014 cho số thử nghiệm của DSR; phạm vi báo cáo DSR (tập 9 chiến lược và tập RQ3) | Sau khi có kết quả |
| [Rà soát leakage](ra_soat_leakage.md) | 02–03/12/2026 | Rà soát độc lập theo năm quy tắc chống leakage; các điểm đã sửa; giới hạn ghi nhận | Trước OOS |
| [Cập nhật rà soát](ra_soat_leakage_cap_nhat_08_12.md) | 08/12/2026 | Test múi giờ Hang Seng và USD/VND đã có từ commit `4b42a8e` | Sau OOS |

Ghi chú: dòng "Trạng thái" ở đầu Q016 vẫn ghi "Chờ duyệt" vì file đã commit trước khi duyệt; mục "Duyệt" cuối file ghi
mục 1–3 và mục 4 đều được duyệt ngày 04/12/2026 (Q017 mục 1 ghi nhận lại mục 4).
