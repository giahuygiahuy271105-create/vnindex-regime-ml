# Hoàn thiện nhận diện trạng thái thị trường trực tuyến trên thị trường chứng khoán Việt Nam: So sánh mô hình Markov-switching phi Gaussian, Statistical Jump Model và Machine Learning

Mã nguồn khóa luận: nhận diện online trạng thái Bull/Bear của VN-Index bằng Gaussian HMM, Student-t HMM,
Statistical Jump Model và detector ML học nhãn Jump Model với feature giá và biến vĩ mô.

## Cấu trúc
```
vnindex_regime_ml/
├── README.md, CLAUDE.md          quy ước làm việc
├── requirements.txt              gói Python (env conda: thesis)
├── nhat_ky_chay.csv              mỗi lần chạy trên OOS 2016–2025 ghi một dòng
├── nguon_du_lieu.csv             nguồn, ngày tải và SHA-256 của từng tệp dữ liệu gốc
├── quyet_dinh/                   file quyết định (Q001, Q002, ...): đã commit thì không sửa
├── scripts/                      script theo bước của kế hoạch (d1_*, d2_*, ...)
├── tests/                        test chống leakage (pytest)
├── data/raw/                     dữ liệu gốc (không vào git)
├── data/processed/               dữ liệu do script tạo (không vào git)
└── hinh/                         hình do script tạo
```

## Mẫu
- 2005: khởi động feature. 2006–2015: huấn luyện ban đầu và mọi lựa chọn thiết kế. 2016–2025: OOS, chạy một lần.
- Không dùng dữ liệu 2026.

## Chạy
```
conda activate thesis
pytest tests
python scripts/<mã bước>_ten.py
```
Mỗi script ghi `data/processed/bXX_*` và một báo cáo `data/processed/bXX_kiem_dinh.txt`.
Bảng và hình trong khóa luận ghi "Nguồn: Tác giả tính toán". Mỗi lần chạy trên OOS 2016–2025 có một dòng trong
`nhat_ky_chay.csv` (thời điểm, commit, script, chế độ, cấu hình, seed; cột ghi chú có SHA-256 của tệp đầu ra).

## Dữ liệu
Dữ liệu gốc không đưa lên git vì điều khoản phân phối lại của nguồn (TradingView, CafeF, Yahoo Finance).
`nguon_du_lieu.csv` liệt kê từng tệp trong `data/raw/`: nguồn, đường dẫn, ngày tải, SHA-256 và cách lấy.
Sau khi tải, so SHA-256 của tệp với cột `sha256` để chắc là cùng bản đã dùng trong khóa luận.

- Tải bằng script: `d1_tai_cafef_2005_2008.py` (VN-Index 2005–2008), `d3_tai_vi_mo.py` (FRED DGS2, T10Y2Y, VIXCLS;
  Yahoo ^HSI, VND=X), `d1_d3_tai_tradingview_colab.py` (chạy trên Colab: HOSE:VNINDEX, FX_IDC:USDVND).
- Lấy thủ công: lịch sử VNINDEX 2009–2025 của CafeF, dữ liệu HOSE (vốn hóa, thống kê cuối ngày), lợi suất TPCP
  1 năm TVC:VN01Y, lãi suất cơ bản NHNN 2005–2008 (lập từ văn bản; nguồn ghi trong tệp).

Thứ tự chạy (mỗi bước đọc đầu ra của các bước trước trong `data/processed/`):
d1 → d2 → d3 → d4 (panel HOSE, breadth) → d5 → f1 → l1 → t0 → s1 → s2 → mo_phong (s3) → s4_s7 → t1 → m1 → m2
→ e1_e2 → e3_e4 → b1_b3 → h1–h4; hình khóa luận: `hinh_khoa_luan.py`. Các bước chạy trên OOS đi qua
`r1_chay_oos.py`, chỉ chạy khi tag `pre-oos` nằm trong lịch sử HEAD.
