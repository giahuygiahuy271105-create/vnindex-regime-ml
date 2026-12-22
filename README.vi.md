# Nhận diện trạng thái thị trường trực tuyến trên thị trường chứng khoán Việt Nam

**So sánh mô hình Markov-switching phi Gaussian, Statistical Jump Model và Machine Learning trên VN-Index, 2006–2025**

[![Tests](https://github.com/giahuygiahuy271105-create/vnindex-regime-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/giahuygiahuy271105-create/vnindex-regime-ml/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Mã nguồn của khóa luận tốt nghiệp *"Hoàn thiện nhận diện trạng thái thị trường trực tuyến trên thị trường chứng khoán Việt
Nam: So sánh mô hình Markov-switching phi Gaussian, Statistical Jump Model và Machine Learning"* (Bùi Gia Huy, Trường Đại
học Công Thương TP. Hồ Chí Minh, 2026; GVHD: PGS. TS. Trần Phước). English version: [README.md](README.md).

Khóa luận đã bảo vệ ngày 21/12/2026. Trang tóm lược kết quả và biểu đồ tương tác:
https://giahuygiahuy271105-create.github.io/vnindex-regime-ml/

Khóa luận hỏi liệu trạng thái Bear của VN-Index có thể được nhận diện **trực tuyến** (mỗi ngày, chỉ dùng dữ liệu đến ngày
đó) nhanh hơn và ít báo động giả hơn Gaussian HMM hay không, và tín hiệu đó có tạo ra giá trị kinh tế sau phí hay không.
Mọi lựa chọn thiết kế được cố định trên dữ liệu 2006–2015; giai đoạn ngoài mẫu (OOS) 2016–2025 chỉ chạy một lần.

---

## Kết quả chính (OOS 2016–2025, năm đợt Bear)

Câu trả lời ghi đúng mức bằng chứng dùng trong khóa luận: **Có**, **Không**, **Có, ở mức mô tả** hoặc **Chưa đủ bằng chứng**.

| Câu hỏi nghiên cứu | Trả lời | Bằng chứng chính |
|---|---|---|
| **RQ1.1** Student-t HMM có ít báo động giả hơn Gaussian HMM không? | **Không** | 3,43 so với 3,53 báo động giả mỗi năm; nhấp nháy 12,1 so với 12,5 lần mỗi năm. ν ước lượng lớn nên hai mô hình gần trùng nhau. |
| **RQ1.2** Statistical Jump Model thì sao? | **Có, ở mức mô tả** | 1,41 so với 3,53 báo động giả mỗi năm (giảm 60,0%; tỷ số 0,40, khoảng bootstrap 0,20–0,70) với cùng độ trễ trung vị 12 phiên. Cái giá là độ trễ 66 phiên ở đợt 2022. |
| **RQ2.1** Classifier học nhãn Jump Model (tầng 2, phiên bản A) có phát hiện Bear sớm hơn Jump Model trực tuyến không? | **Không** | Nhanh hơn ở 3/5 đợt, tổng cộng 4 phiên; 1,81 báo động giả mỗi năm. |
| **RQ2.2** Thêm độ rộng thị trường (B so với A′) có giúp không? | **Không** | Breadth làm báo động giả tăng từ 1,71 lên 2,32 lần mỗi năm và không giúp báo sớm ở các đợt có nhiều mã nằm sàn. |
| **RQ3** Tín hiệu tầng 2 có tạo giá trị kinh tế sau phí không? | **Chưa đủ bằng chứng** | Sharpe 0,540 so với 0,575 của mua và nắm giữ (p = 0,918 theo bootstrap, 0,905 theo HAC). Mức sụt giảm tối đa −26,1% so với −45,3% (mô tả). Chỉ MA200 có Deflated Sharpe Ratio ≥ 0,95 (0,967). |

<p align="center">
  <img src="hinh/khoa_luan/hinh_4_9_gia_tri_tai_san.png" width="85%" alt="Giá trị tài sản sau phí và mức sụt giảm"><br>
  <em>Giá trị tài sản sau phí và mức sụt giảm của chiến lược tầng 2 (A) so với mua và nắm giữ, OOS 2016–2025 (Biểu đồ 4.9).</em>
</p>

## Phương pháp

<p align="center">
  <img src="hinh/khoa_luan/hinh_3_3_kien_truc_hai_tang.png" width="85%" alt="Kiến trúc khung nhận diện hai tầng"><br>
  <em>Kiến trúc khung nhận diện hai tầng (Hình 3.3).</em>
</p>

- **Nhãn tham chiếu.** Bộ lọc Lunde–Timmermann với ngưỡng 15% / 15% trên VN-Index. Nhãn chỉ dùng để chấm điểm và làm
  biến mục tiêu, không bao giờ làm feature.
- **Tầng 1: detector trực tuyến.** Gaussian HMM (mốc chuẩn), Student-t HMM và Statistical Jump Model (λ = 5/3), đều chạy
  trực tuyến. Mốc so sánh: quy tắc trung bình động (L = 10), quy tắc ngưỡng volatility (p = 50) và MA200 trong backtest.
- **Tầng 2: học máy.** Hồi quy logistic có phạt L1 học trạng thái Jump Model từ feature giá của Jump Model và bảy biến vĩ
  mô ứng viên (lợi suất trái phiếu Mỹ 2 năm, chênh lệch 10 năm – 2 năm, VIX, lợi suất 1 năm của Việt Nam, USD/VND,
  Hang Seng), lọc trên dữ liệu huấn luyện. Phiên bản A huấn luyện từ 2006, A′ từ 2009, B là A′ cộng thêm bảy biến độ
  rộng thị trường tính từ panel cổ phiếu HOSE. Random forest và XGBoost là hai họ ứng viên còn lại.
- **Walk-forward.** Ước lượng lại mỗi 21 phiên (119 mốc); tín hiệu ngày *t*, giao dịch tại giá đóng cửa *t + 1*.
- **Chọn tham số.** λ, L và p được chọn trên dữ liệu mô phỏng từ bốn DGP (MS Gaussian, MS-AR(1), MS-GARCH, GARCH-t)
  ước lượng trên 2006–2015, theo quy tắc 1-SE.
- **Chấm điểm.** Độ trễ phát hiện từng đợt Bear, báo động giả và nhấp nháy mỗi năm, BAC. RQ2 dùng sign test một phía
  trên các đợt.
- **Backtest.** Nắm VN-Index hoặc tiền mặt, phí môi giới 0,15% mỗi chiều cộng thuế bán 0,1%; lãi suất phi rủi ro là lãi
  suất cơ bản của NHNN nối với lợi suất trái phiếu Chính phủ 1 năm. Chênh lệch Sharpe được kiểm định bằng bootstrap khối
  Ledoit–Wolf và sai số chuẩn HAC; Deflated Sharpe Ratio tính mỗi chiến lược có tỷ số Sharpe trong lần chạy backtest là
  một thử nghiệm (M = 9), điều chỉnh theo tương quan trung bình giữa chúng (Q014, Q018).

Công thức, giá trị tham số và hàm thực hiện từng bước nằm trong [`docs/phuong_phap.md`](docs/phuong_phap.md).

## Kiểm soát rò rỉ dữ liệu

Giai đoạn OOS chỉ được chạy sau khi thiết kế được khóa bằng tag git `pre-oos`. `scripts/r1_chay_oos.py` từ chối chạy OOS
nếu tag này không nằm trong lịch sử của `HEAD` hoặc còn thay đổi chưa commit, và mỗi lần chạy OOS ghi một dòng (thời
điểm, commit, script, cấu hình, seed, SHA-256 của tệp đầu ra) vào `nhat_ky_chay.csv`.

| Quy tắc | Test |
|---|---|
| Tín hiệu tại *t* chỉ dùng dữ liệu đến *t*; giao dịch bắt đầu từ *t + 1* | `test_f1` (cắt chuỗi feature giá và vĩ mô), `test_mo_hinh::test_cut_series_hmm_features_jump`, `test_mo_hinh::test_jump_online_matches_explicit_windows`, `test_t1::test_cat_chuoi`, `test_mo_phong::test_cut_chain_heuristics`, `test_b1_b3::test_tre_thuc_thi_t_cong_2` |
| Nhãn tại mốc τ chỉ tính từ dữ liệu đến τ; nhãn chỉ làm biến mục tiêu, không làm feature | `test_l1::test_label_at_tau_stable`, `test_l1::test_label_at_tau_other_filters`, `test_m1::test_cat_chuoi_va_nhan_tai_tau` |
| Chuẩn hóa, lọc biến và chọn siêu tham số chỉ dùng dữ liệu huấn luyện của chính lần ước lượng đó | `test_m1::test_zscore_chi_tren_huan_luyen_va_theo_bien_do`, `test_m1::test_loc_vi_mo_chi_nhan_du_lieu_huan_luyen`, `test_m1::test_fit_predict_khong_co_phien_oos`, `test_d4::test_trong_so_khong_dung_ngay_t_va_tuong_lai` |
| Dữ liệu Mỹ và Hồng Kông ngày *d* chỉ dùng cho phiên Việt Nam *d + 1* | `test_d1_d3::test_tre_1_*`, `test_d1_d3::test_hsi_usdvnd_ngay_d_chi_dung_cho_phien_vn_sau_d`, `test_d1_d3::test_rf_khong_look_ahead` |
| Không dùng xác suất smoothed, đường Viterbi hay chuỗi trạng thái giải trên toàn mẫu để tạo tín hiệu | `test_mo_hinh::test_jump_online_matches_explicit_windows`, `test_t1::test_lt_online_khop_diem_xac_nhan` |
| OOS chỉ chạy từ thiết kế đã khóa và mọi lần chạy đều được ghi nhật ký | `test_r1::test_chot_chan`, `test_r1::test_nhat_ky_danh_dau_code_chua_commit` |

Mọi quyết định thiết kế được ghi trong [`quyet_dinh/`](quyet_dinh) (Q001–Q018 và hai bản rà soát leakage); file quyết định
đã commit thì không sửa. [`quyet_dinh/README.md`](quyet_dinh/README.md) liệt kê các quyết định kèm ngày và thời điểm so
với lần chạy OOS.

## Bắt đầu

```bash
git clone https://github.com/giahuygiahuy271105-create/vnindex-regime-ml.git
cd vnindex-regime-ml
python -m venv .venv && source .venv/bin/activate      # hoặc: conda create -n thesis python=3.11
pip install -r requirements-lock.txt                    # đúng phiên bản dùng cho khóa luận
pytest tests                                            # khoảng 4 phút; test cần dữ liệu sẽ tự bỏ qua
```

Bộ test chạy được khi không có dữ liệu (113 test đạt; test cần `data/` hoặc được đánh dấu chậm sẽ tự bỏ qua).
Đặt `DGP_CHAM=1` hoặc `MO_HINH_CHAM=1` để chạy các test chậm.

## Dữ liệu

Dữ liệu gốc không đưa lên git vì điều khoản phân phối lại của nguồn (TradingView, CafeF, Yahoo Finance).
[`nguon_du_lieu.csv`](nguon_du_lieu.csv) liệt kê từng tệp trong `data/raw/`: nguồn, đường dẫn, ngày tải, SHA-256 và cách
lấy. Sau khi tải, so SHA-256 của tệp với cột `sha256` để chắc là cùng bản đã dùng trong khóa luận.

- **Tải bằng script:** `d1_tai_cafef_2005_2008.py` (VN-Index 2005–2008), `d3_tai_vi_mo.py` (FRED DGS2, T10Y2Y, VIXCLS;
  Yahoo ^HSI, VND=X), `d1_d3_tai_tradingview_colab.py` (chạy trên Colab: HOSE:VNINDEX, FX_IDC:USDVND).
- **Lấy thủ công:** lịch sử VN-Index 2009–2025 của CafeF, dữ liệu HOSE (vốn hóa, thống kê cuối ngày), lợi suất trái phiếu
  Chính phủ 1 năm TVC:VN01Y, lãi suất cơ bản NHNN 2005–2008 (lập từ văn bản; nguồn ghi trong tệp).

## Tái lập kết quả

Hướng dẫn chi tiết từng lệnh, đầu ra và thời gian chạy nằm trong [`docs/tai_lap.md`](docs/tai_lap.md). Tóm tắt: chạy
các script theo thứ tự dưới đây; mỗi bước đọc đầu ra của các bước trước trong `data/processed/`:

```
d1 → d2 → d3 → d4 (panel HOSE, breadth) → d5 → f1 → l1 → t0 → s1 → s2 → mo_phong (s3) → s4_s7
   → m1 --chi-chon → m2 → [pre-oos] → r1 (t1, m1) → e1_e2 → e3_e4 → b1_b3 → h1–h4 ;  Bảng 4.1: bang_4_1_thong_ke_mo_ta.py ;  hình khóa luận: hinh_khoa_luan.py
```

Các bước chạy trên OOS đi qua `python scripts/r1_chay_oos.py`. Mỗi script ghi `data/processed/<bước>_*` và một báo cáo
kiểm tra `data/processed/<bước>_kiem_dinh.txt`.

| Bảng / biểu đồ trong khóa luận | Script | Tệp đầu ra |
|---|---|---|
| Bảng 4.1 Thống kê mô tả | `bang_4_1_thong_ke_mo_ta.py` | `bang_4_1_thong_ke_mo_ta.csv`, `bang_4_1_kiem_dinh.txt` |
| Bảng 4.2 Kiểm tra tiền đề 2006–2015 | `t0_bic_k.py`, `s1_uoc_luong_dgp.py`, `s4_s7_phan_tich.py` | `t0_bic_k.csv`, `s1_kiem_dinh.txt`, `s7_null.csv` |
| Bảng 4.3 Chấm điểm OOS tầng 1 | `e1_e2_cham_oos.py` | `e1_bang4.csv` |
| Bảng 4.4 Độ trễ từng đợt Bear | `e1_e2_cham_oos.py`, `h1_hau_kiem.py` | `e1_bang5_dot.csv`, `h1_nam_san_va_phat_hien.csv` |
| Bảng 4.5 Hiệu quả sau phí | `b1_b3_backtest.py` | `b1_bang7.csv` |
| Bảng 4.6 Deflated Sharpe Ratio | `b1_b3_backtest.py` | `b3_dsr.csv` |
| Bảng B.1 BAC theo tham số (mô phỏng) | `s4_s7_phan_tich.py` | `s4_bang_bac.csv` |
| Bảng B.2 Biến vĩ mô được giữ | `e3_e4_do_nhay.py` | `e4_vi_mo.csv` |
| Biểu đồ 4.1–4.10, B.1–B.3; Hình 2.1, 3.1–3.4, A.1 | `hinh_khoa_luan.py` | `hinh/khoa_luan/` (chú thích trong `chu_thich.md`) |
| Biểu đồ 4.11, B.4–B.9 (hậu kiểm mô tả) | `h2_he_so_logistic.py`, `h3_phan_ra_va_d_t.py`, `h4_mo_hinh_moc_17_12_2021.py` | `hinh/hau_kiem/` |

Trong `hinh_khoa_luan.py`, khóa `PL4.1`–`PL4.3` ứng với Biểu đồ B.1–B.3 của khóa luận và `PLA.1` ứng với Hình A.1.

## Cấu trúc thư mục

```
vnindex-regime-ml/
├── scripts/              mỗi bước một script (d1_*, f1_*, t1_*, m1_*, e1_*, b1_*, h1_* ...) và các module dùng chung
│                         (mo_hinh.py: HMM và Jump Model; metric.py; dgp.py; mo_phong.py; heuristic.py)
├── tests/                bộ test pytest, gồm các test chống leakage ở trên
├── quyet_dinh/           quyết định thiết kế Q001–Q018 và các bản rà soát leakage (đã commit thì không sửa)
├── docs/                 hướng dẫn tái lập (tai_lap.md) và phương pháp kèm vị trí trong code (phuong_phap.md)
├── hinh/                 hình do script tạo (khoa_luan/: hình trong khóa luận; hau_kiem/: hậu kiểm)
├── nguon_du_lieu.csv     nguồn, ngày tải và SHA-256 của dữ liệu gốc
├── nhat_ky_chay.csv      nhật ký mọi lần chạy: commit, cấu hình, seed và SHA-256 của đầu ra
├── CITATION.cff          thông tin trích dẫn (GitHub dùng cho nút "Cite this repository")
├── requirements.txt      thư viện trực tiếp; requirements-lock.txt: đúng phiên bản
├── CLAUDE.md             quy ước làm việc (vai trò, trích dẫn, git, quy tắc chống leakage)
└── data/                 không đưa lên git: raw/ và processed/
```

## Hạn chế

- OOS chỉ có năm đợt Bear; sign test chỉ đạt mức 5% khi detector thắng cả năm đợt.
- Độ trễ, báo động giả và BAC đều đo so với nhãn Lunde–Timmermann (15%, 15%) do khóa luận xây dựng; các bộ lọc khác chỉ
  dùng để kiểm tra độ nhạy.
- Độ trễ ở đợt 2022 phụ thuộc mẫu huấn luyện: Jump Model trễ 66 phiên khi huấn luyện từ 2006 và 8 phiên khi huấn luyện từ
  2009.
- VN-Index là chỉ số giá, không gồm cổ tức, nên lợi suất của các chiến lược nắm cổ phiếu lâu hơn (như mua và nắm giữ) bị
  đánh giá thấp. Kết quả phụ thuộc mức phí giả định, nên được báo cáo theo nhiều mức phí.
- Kiểm tra độ vững của RQ1 chỉ đại diện cho các DGP đã chọn; bản MS-GARCH nhiễu Student-t không hội tụ.

Danh sách đầy đủ, kèm hướng nghiên cứu tiếp theo, ở Bảng 5.2 của khóa luận.

## Khai báo sử dụng AI

Trong quá trình thực hiện khóa luận, tôi có sử dụng công cụ trí tuệ nhân tạo (AI) Claude để hỗ trợ các công việc sau:

- Tìm kiếm nguồn dữ liệu và viết mã tải, xử lý dữ liệu;
- Viết và kiểm thử mã nguồn Python cho việc ước lượng mô hình, chạy backtest và vẽ hình theo thiết kế và tham số do tôi quyết định;
- Tìm kiếm, tóm tắt tài liệu tham khảo; mọi trích dẫn đều được tôi đối chiếu với bản gốc;
- Trình bày lại kết cấu chương mục, rút gọn nội dung;
- Rà soát văn phong, chính tả, dấu câu và đối chiếu số liệu trong bài với kết quả chạy mã.

Các quyết định về câu hỏi nghiên cứu, mô hình, tham số và cách diễn giải kết quả do tôi đưa ra. Tôi cam kết chịu trách
nhiệm về toàn bộ nội dung của khóa luận.

## Trích dẫn

```bibtex
@thesis{bui2026regime,
  author = {Bùi Gia Huy},
  title  = {Hoàn thiện nhận diện trạng thái thị trường trực tuyến trên thị trường chứng khoán Việt Nam:
            So sánh mô hình Markov-switching phi Gaussian, Statistical Jump Model và Machine Learning},
  school = {Trường Đại học Công Thương TP. Hồ Chí Minh},
  type   = {Khóa luận tốt nghiệp},
  year   = {2026},
  url    = {https://github.com/giahuygiahuy271105-create/vnindex-regime-ml}
}
```

Bản PDF khóa luận được đính kèm ở [bản phát hành v1.0.0](https://github.com/giahuygiahuy271105-create/vnindex-regime-ml/releases/tag/v1.0.0).

## Giấy phép

Mã nguồn phát hành theo [giấy phép MIT](LICENSE). Giấy phép không áp dụng cho dữ liệu của bên thứ ba (không có trong repo).
