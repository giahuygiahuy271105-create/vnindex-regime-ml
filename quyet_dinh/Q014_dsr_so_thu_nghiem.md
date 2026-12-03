# Q014 – Lần chạy nào được tính vào N̂ và phương sai Sharpe của Deflated Sharpe Ratio

- Ngày: 03/12/2026
- Trạng thái: Đã duyệt 03/12/2026 (Huy quyết định)
- Phạm vi: làm rõ CLAUDE.md mục "Chạy OOS 2016–2025" (nhật ký dùng cho N̂) và Proposal B3. Không sửa file quyết định nào trước đó.
- Thời điểm: trước R1, chưa có backtest nào.

## Quyết định

- Chỉ những lần chạy có xuất danh mục (chiến lược) và tính Sharpe mới được đưa vào số thử nghiệm M, N̂ và phương sai Sharpe giữa các thử nghiệm V[{SR_n}] của DSR.
- Các lần chạy có che_do = phat_trien, thu, chon, do_vung chỉ ghi nhật ký để minh bạch; không tính vào N̂ và V[{SR_n}].
- Đến 03/12/2026, nhật ký có 6 lần chạy phát triển (T1, M1 trên 2016–2025, chỉ sinh tín hiệu), 2 lần chạy thử R0 và 1 lần chọn trước OOS; chưa lần nào xuất danh mục hay tính Sharpe.

## Căn cứ

- Bailey & López de Prado (2014, tr. 97): mỗi thử nghiệm là một backtest gắn với một ước lượng Sharpe.
- Bailey & López de Prado (2014, tr. 98, phương trình 1–2): ngưỡng SR₀ tăng theo số thử nghiệm độc lập N và theo phương sai V[{SR_n}].
- Bailey & López de Prado (2014, tr. 104–105, Phụ lục C): với M thử nghiệm có tương quan trung bình ρ̂, N̂ = ρ̂ + (1 − ρ̂)M.

## Duyệt

- [x] Huy quyết định – 03/12/2026
- [x] Huy duyệt văn bản – 03/12/2026
