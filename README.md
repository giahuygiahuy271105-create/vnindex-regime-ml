# Hoàn thiện nhận diện trạng thái thị trường trực tuyến trên thị trường chứng khoán Việt Nam: So sánh mô hình Markov-switching phi Gaussian, Statistical Jump Model và Machine Learning

Mã nguồn khóa luận: nhận diện online trạng thái Bull/Bear của VN-Index bằng Gaussian HMM, Student-t HMM,
Statistical Jump Model và detector ML học nhãn Jump Model với feature giá và biến vĩ mô.

## Cấu trúc
```
vnindex_regime_ml/
├── README.md, CLAUDE.md          quy ước làm việc
├── requirements.txt              gói Python (env conda: thesis)
├── nhat_ky_chay.csv              mỗi lần chạy trên OOS 2016–2025 ghi một dòng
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
Bảng và hình trong khóa luận ghi nguồn kèm commit: "Nguồn: tính toán của tác giả, code commit `abc1234`."
