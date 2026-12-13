# Hướng dẫn tái lập kết quả

Tài liệu này mô tả cách chạy lại toàn bộ khóa luận từ dữ liệu thô đến bảng và hình, theo đúng thứ tự đã chạy. Phần tóm
tắt bằng tiếng Anh nằm trong [README.md](../README.md#reproducing-the-results).

## 1. Môi trường

Các số trong khóa luận được chạy trên máy Windows 10, 16 CPU logic, Python 3.11.18. Phiên bản chính xác của thư viện nằm
trong `requirements-lock.txt` (numpy 2.4.6, scipy 1.17.1, pandas 3.1.1, scikit-learn 1.5.2, xgboost 2.1.1).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt
pytest tests                          # khoảng 4 phút; test cần data/ tự bỏ qua khi chưa có dữ liệu
```

Mọi lệnh bên dưới chạy từ thư mục gốc của repo. Mỗi script ghi đầu ra vào `data/processed/` và một file
`<bước>_kiem_dinh.txt` ghi các kiểm tra của bước đó; đọc file này trước khi sang bước sau.

## 2. Dữ liệu thô

Dữ liệu thô không có trong repo vì điều khoản của nguồn (TradingView, CafeF, Yahoo Finance). Đặt các file vào `data/raw/`
với đúng tên trong cột `file` của [`nguon_du_lieu.csv`](../nguon_du_lieu.csv). File đó ghi nguồn, URL, ngày tải và SHA-256
đầy đủ của từng file.

| Cách lấy | File | Lệnh |
|---|---|---|
| Script trong repo | `cafef_vnindex_2005_2008.json.gz` | `python scripts/d1_tai_cafef_2005_2008.py` |
| Script trong repo | `fred_DGS2.csv`, `fred_T10Y2Y.csv`, `fred_VIXCLS.csv`, `yahoo_HSI.json`, `yahoo_VND_X.json` | `python scripts/d3_tai_vi_mo.py` |
| Script chạy trên Google Colab | `tradingview_VNINDEX.csv`, `tradingview_USDVND.csv` | `scripts/d1_d3_tai_tradingview_colab.py` |
| Tải thủ công | `vnindex_daily_2009_2025_cafef.csv`, `hose_vnindex_marketcap_official.csv`, `hose_eod_2009_2026.json.gz`, `Vietnam_Rf_1Y_Daily_2010_2025_GMT7.xlsx` | xem cột `url`, `ghi_chu` |
| Lập tay từ văn bản NHNN | `lai_suat_co_ban_nhnn_2005_2008.csv` | xem cột `nguon` trong file |

Kiểm tra file đã tải có đúng bản dùng trong khóa luận:

```bash
python - <<'EOF'
import csv, hashlib, pathlib
for r in csv.DictReader(open("nguon_du_lieu.csv", encoding="utf-8")):
    p = pathlib.Path("data/raw") / r["file"]
    if not p.exists():
        print("THIẾU ", r["file"]); continue
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    print("KHỚP " if h == r["sha256"] else "KHÁC ", r["file"])
EOF
```

Dữ liệu tải lại sau ngày ghi trong `ngay_tai` có thể khác (nguồn sửa số liệu cũ hoặc thêm phiên mới); khi đó SHA-256 sẽ
khác và các số phía sau có thể lệch.

## 3. Các bước

Thời gian là thời gian thực trên máy nói ở mục 1, lấy từ các file `*_kiem_dinh.txt`; "—" là bước không ghi thời gian.

### 3.1. Dữ liệu, feature và nhãn tham chiếu

| Bước | Lệnh | Đầu ra chính | Thời gian |
|---|---|---|---|
| D1 | `python scripts/d1_vnindex.py` | `d1_vnindex.csv` | — |
| D2 | `python scripts/d2_rf.py` | `d2_rf.csv` | — |
| D3 | `python scripts/d3_vi_mo.py` | `d3_vi_mo.csv` | — |
| D4 | `python scripts/d4_panel_hose.py` rồi `python scripts/d4_breadth.py` | `d4_panel_hose.csv.gz`, `d4_breadth.csv` | — |
| D5 | `python scripts/d5_bien_do.py` | `d5_bien_do_theo_thang.csv` | — |
| F1 | `python scripts/f1_feature.py` | `f1_feature.csv` | — |
| L1 | `python scripts/l1_nhan_lt.py` | `l1_nhan_lt.csv`, `l1_bang_dot_bear.csv` | 0,1 giây |

### 3.2. Kiểm tra tiền đề và mô phỏng (chỉ dùng dữ liệu 2006–2015)

| Bước | Lệnh | Đầu ra chính | Thời gian |
|---|---|---|---|
| T0 | `python scripts/t0_bic_k.py` | `t0_bic_k.csv` | 92,6 giây |
| S1 | `python scripts/s1_uoc_luong_dgp.py` | `s1_tham_so_dgp.json` | 1.992,9 giây |
| S2 | `python scripts/s2_do_thoi_gian.py --jobs 8` | `s2_thoi_gian.csv` | 7,2 phút |
| S3 | `python scripts/mo_phong.py --jobs 8 --n-chuoi 200` | `s3_metric_hc.csv.gz`, `s3_metric_kd.csv.gz` | 108,0 phút |
| S4–S7 | `python scripts/s4_s7_phan_tich.py` | `s4_chon_cau_hinh.json`, `s4_bang_bac.csv`, `s7_null.csv` | 2,0 giây |

S2 đo 20 chuỗi mỗi DGP để chọn số chuỗi cho S3 theo Q001 mục 5: nếu 200 + 200 chuỗi mỗi DGP vượt 20 giờ thì giảm còn
100 + 100. Trên máy nói trên, S2 ước tính 2,3 giờ nên S3 chạy 200 + 200 chuỗi; thời gian thực là 108 phút. Trên máy ít
nhân hơn, chạy S2 trước để biết S3 mất bao lâu. S3 lưu từng chuỗi vào `data/processed/s3_tam/`; nếu bị dừng giữa
chừng, chạy lại đúng lệnh cũ để tiếp tục, chuỗi đã xong không chạy lại.

`s4_chon_cau_hinh.json` chứa λ của Jump Model và tham số của hai heuristic (MA, volatility) chọn trên mô phỏng; mọi bước
sau đọc cấu hình từ file này.

### 3.3. Lựa chọn chốt trước OOS (dữ liệu đến 31/12/2015)

| Bước | Lệnh | Đầu ra chính | Thời gian |
|---|---|---|---|
| M2, M3, h | `python scripts/m1_tang2.py --chi-chon --breadth-rule tau` | `m1_chon_truoc_oos.json` | 0,1 phút |
| Độ vững M2 | `python scripts/m2_do_vung_purge.py --breadth-rule tau` | `m2_do_vung_purge.csv` | 0,1 phút |
| Chạy thử (tùy chọn) | `python scripts/t1_walk_forward.py --thu` và `python scripts/m1_tang2.py --thu --breadth-rule tau` | `t1_thu_*`, `m1_thu_*` (tín hiệu 2013–2015) | 0,8 và 1,0 phút |

`m1_chon_truoc_oos.json` ghi C của logistic L1 cho từng phiên bản, họ classifier chính và halflife làm mượt (h = 2), tất
cả chọn trên dữ liệu đến 31/12/2015 (Q010, Q011, Q013).

### 3.4. Chạy OOS 2016–2025

```bash
python scripts/r1_chay_oos.py --jobs 8
```

Lệnh này chạy `t1_walk_forward.py` (tầng 1 và baseline, 3,3 phút) rồi `m1_tang2.py --breadth-rule tau` (tầng 2, 7,0
phút). Trước khi chạy, mỗi script kiểm tra:

- tag `pre-oos` có trong lịch sử của HEAD;
- cây làm việc sạch, trừ `nhat_ky_chay.csv`;
- toàn bộ `pytest tests/` qua (thêm khoảng 4 phút);
- script chưa chạy OOS ở cùng commit. Muốn chạy lại ở cùng commit thì thêm `--chay-lai "<lý do>"`; lý do được ghi vào
  nhật ký.

Mỗi lần chạy thêm một dòng vào `nhat_ky_chay.csv`, gồm commit, cấu hình, seed và SHA-256 (16 ký tự đầu) của file đầu ra.

Code mô hình không đổi sau tag `pre-oos` (`git diff --stat pre-oos..HEAD -- scripts/` chỉ liệt kê file mới), nên chạy ở
HEAD dùng đúng code đã chạy OOS trong khóa luận. Bản chạy của khóa luận (commit `4b42a8e`) có SHA-256:

| File | SHA-256 (16 ký tự đầu) |
|---|---|
| `t1_tin_hieu.csv` | `4f47598c44790a24` |
| `m1_tin_hieu.csv` | `a09bc2bf3fcdf382` |

So bằng:

```bash
python -c "import sys; sys.path.insert(0, 'scripts'); import r1_chay_oos as r; \
print(r.sha256('data/processed/t1_tin_hieu.csv'), r.sha256('data/processed/m1_tin_hieu.csv'))"
```

Việc tái lập trên hệ điều hành hoặc phiên bản thư viện khác chưa được kiểm tra; nếu SHA-256 khác, so trực tiếp các bảng
ở mục 3.5 với khóa luận.

### 3.5. Chấm điểm, backtest, hậu kiểm và hình

| Bước | Lệnh | Đầu ra chính | Thời gian |
|---|---|---|---|
| E1–E2 | `python scripts/e1_e2_cham_oos.py` | `e1_bang4.csv`, `e1_bang5_dot.csv` (Bảng 4.3, 4.4) | 0,2 giây |
| E3–E4 | `python scripts/e3_e4_do_nhay.py` | `e3_do_nhay.csv`, `e4_vi_mo.csv` (Bảng B.2) | 1,6 giây |
| B1–B3 | `python scripts/b1_b3_backtest.py` | `b1_bang7.csv`, `b3_dsr.csv` (Bảng 4.5, 4.6) | 1,1 giây |
| Bảng 4.1 | `python scripts/bang_4_1_thong_ke_mo_ta.py` | `bang_4_1_thong_ke_mo_ta.csv` | — |
| H1 | `python scripts/h1_hau_kiem.py` | `h1_*.csv` | 57 giây |
| H2 | `python scripts/h2_he_so_logistic.py --jobs 8` | `h2_he_so_logistic.csv`, hình trong `hinh/hau_kiem/` | 0,5 phút |
| H3 | `python scripts/h3_phan_ra_va_d_t.py --jobs 8` | hình trong `hinh/hau_kiem/` | 0,5 phút |
| H4 | `python scripts/h4_mo_hinh_moc_17_12_2021.py` | hình trong `hinh/hau_kiem/` | dưới 0,1 phút |
| Hình khóa luận | `python scripts/hinh_khoa_luan.py` (một hình: `--chi 4.9`) | `hinh/khoa_luan/` | — |
| Hình chẩn đoán | `python scripts/hinh_chan_doan.py` | `hinh/` | — |

`e1_e2_cham_oos.py` so SHA-256 của `t1_tin_hieu.csv` và `m1_tin_hieu.csv` với dòng OOS cuối trong `nhat_ky_chay.csv` và
dừng nếu lệch. Các bước E, B và H không phải thử nghiệm OOS mới: chúng chỉ đọc tín hiệu đã sinh ở mục 3.4.

Bảng đối chiếu bảng, biểu đồ trong khóa luận với script nằm ở [README.md](../README.md#reproducing-the-results).

## 4. Test chậm

Mặc định các test chậm bị bỏ qua. Chạy chúng bằng:

```bash
DGP_CHAM=1 MO_HINH_CHAM=1 pytest tests
```
