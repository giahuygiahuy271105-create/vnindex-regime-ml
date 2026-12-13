# Phương pháp và vị trí trong code

Tài liệu này nối từng thành phần của phương pháp trong khóa luận với hàm thực hiện nó. Số phương trình (2.x) theo
Chương 2 của khóa luận; số quyết định (Qxxx) theo [`quyet_dinh/`](../quyet_dinh/README.md). Giá trị tham số ghi ở đây là
giá trị đã dùng trong bản chạy OOS (commit `4b42a8e`).

## 1. Lợi suất và lãi suất phi rủi ro

```math
r_t = 100\,\big(\ln P_t - \ln P_{t-1} - rf_t\big)
```

- Lợi suất logarit (2.1) trừ lãi suất phi rủi ro theo ngày, tính bằng phần trăm. $rf_t$ dùng lợi suất quan sát ở phiên
  $t-1$: lãi suất cơ bản NHNN đến 29/06/2007, lợi suất TPCP 1 năm (TVC:VN01Y) từ 02/07/2007.
- Code: `t1_walk_forward.load_returns`, `d2_rf.py`. Mọi mô hình và Bảng 4.1 đọc lợi suất qua hàm này.
- Năm 2005 chỉ dùng để khởi động feature; mẫu huấn luyện bắt đầu từ phiên đầu năm 2006.

## 2. Nhãn tham chiếu Lunde–Timmermann

- Bộ lọc (2.2) với ngưỡng giảm 15% và ngưỡng tăng 15%: đang Bull, khi $P_t < (1-0{,}15)\,P_{max}$ thì ngày đạt
  $P_{max}$ là đỉnh và thị trường chuyển sang Bear; đang Bear, khi $P_t > (1+0{,}15)\,P_{min}$ thì ngày đạt $P_{min}$ là
  đáy. Pha Bull ngắn hơn 20 phiên nằm giữa hai pha Bear được gộp vào Bear.
- Code: `l1_nhan_lt.py`. Hàm `nhan_tai_moc` tính lại nhãn chỉ từ giá đến mốc τ và bỏ pha cuối chưa xác nhận.
- Vai trò: chỉ dùng để chấm độ trễ, báo động giả, BAC và để chọn ngưỡng tầng 2 trên cửa sổ V. Nhãn không bao giờ là
  feature hay target huấn luyện. Các bộ lọc (20, 20), (10, 10), (20, 15), (20, 10), (15, 10) chỉ dùng cho độ nhạy.

## 3. Tầng 1

### 3.1. Gaussian HMM và Student-t HMM

- Mô hình hai trạng thái (2.4): $r_t = \mu_{s_t} + \sigma_{s_t}\varepsilon_t$. Gaussian HMM có $\varepsilon_t \sim N(0,1)$;
  Student-t HMM có $\varepsilon_t$ là phân phối t chuẩn hóa phương sai 1 với một bậc tự do $\nu \in (2, 40]$ chung cho hai
  trạng thái.
- Ước lượng hợp lý cực đại trực tiếp bằng BFGS; log-likelihood (2.7) tính qua đệ quy tiến của bộ lọc Hamilton
  (2.5)–(2.6). Code: `mo_hinh.fit_hmm`, `mo_hinh.loglik_k2`.
- Điểm khởi đầu: 1 điểm từ dữ liệu (EM → Viterbi, `mo_hinh.start_hmm`) và 4 điểm ngẫu nhiên; khi ước lượng lại, thêm
  tham số của mốc trước (Q009). Tiêu chí hội tụ theo Q006 (`t1_walk_forward.q006_hmm`); mốc không hội tụ dùng tham số
  của mốc hội tụ gần nhất trước đó (`t1_walk_forward.apply_fallback`).
- Bear là trạng thái có $\sigma$ lớn hơn (Q005 mục 3, `mo_hinh.relabel`). Tín hiệu Bear khi xác suất lọc
  $P(s_t = \text{Bear} \mid \mathcal{Y}_t) > 0{,}5$. Không dùng xác suất làm trơn hay Viterbi cho tín hiệu.

### 3.2. Statistical Jump Model

Feature tính từ lợi suất vượt dạng thập phân $x_t = r_t/100$, với EWM đệ quy
$m_t = (1-a)\,m_{t-1} + a\,x_t$, $a = 1 - 0{,}5^{1/h}$ (`mo_hinh.ewm`):

```math
DD_t = \sqrt{\mathrm{EWM}_{10}\big(x_t^2\,\mathbb{1}\{x_t<0\}\big)}, \qquad
\mathrm{Sortino}_{h,t} = \frac{\mathrm{EWM}_h(x_t)}{\sqrt{\mathrm{EWM}_h\big(x_t^2\,\mathbb{1}\{x_t<0\}\big)} + 10^{-6}},
\quad h \in \{20, 60\}
```

- Code: `mo_hinh.jump_features`. Ba feature được z-score bằng trung bình và độ lệch chuẩn của cửa sổ huấn luyện
  (`mo_hinh.zscore_fit`).
- Hàm mục tiêu (2.8):

```math
\min_{\Theta,S}\ \sum_{t=0}^{T-1}\tfrac12\lVert x_t - \theta_{s_t}\rVert_2^2 + \lambda\sum_{t=1}^{T-1}\mathbb{1}\{s_{t-1}\neq s_t\}
```

- Ước lượng theo Thuật toán 3 của Nystrup và cộng sự (2020): 10 khởi đầu k-means++, mỗi
  khởi đầu lặp tối đa 10 lần giữa bước tâm $\Theta$ và bước quy hoạch động (2.9). Code: `mo_hinh.fit_jump`,
  `mo_hinh.dp_path`, `mo_hinh._losses`.
- Bear là trạng thái có độ lệch chuẩn của $r_t$ lớn hơn trên cửa sổ huấn luyện.
- Tín hiệu online (2.10): $d_t = \Delta\ell_t + \mathrm{clip}(d_{t-1}, -\lambda, \lambda)$, Bear khi $d_t > 0$, chạy trên
  cửa sổ nhìn lại dài bằng cửa sổ huấn luyện với $\Theta$ và tham số z-score cố định. Code: `mo_hinh.jump_online`.
- $\lambda = 5/3$, chọn trên mô phỏng ở S4 (`s4_s7_phan_tich.py`, ghi trong `s4_chon_cau_hinh.json`).

### 3.3. Baseline

- MA: Bear khi chỉ số tích lũy từ $r_t$ nằm dưới trung bình 10 phiên gần nhất, kể cả $t$ (`heuristic.ma_signal`).
- Volatility: Bear khi độ lệch chuẩn 20 phiên của $r_t$ vượt phân vị 50 của chính đại lượng đó trên cửa sổ huấn luyện
  (`heuristic.vol_signal`).
- LT online (15%, 15%): trạng thái đã xác nhận tại $t$, không gộp pha ngắn vì việc gộp cần dữ liệu tương lai
  (`t1_walk_forward.lt_online`).
- Trong backtest có thêm MA200 và buy-and-hold (`b1_b3_backtest.py`).

### 3.4. Walk-forward

- Mốc ước lượng lại τ: phiên cuối năm 2015, sau đó mỗi 21 phiên; cửa sổ huấn luyện mở rộng từ phiên đầu năm 2006 đến τ.
  Tham số ước lượng tại τ dùng cho các phiên từ τ+1 đến mốc kế tiếp. Code: `t1_walk_forward.refit_points`,
  `t1_walk_forward.run`.

## 4. Tầng 2

Tại mỗi mốc τ (cùng lịch với tầng 1), `m1_tang2.mot_moc` làm ba bước:

1. $t^*$ = điểm đổi chiều LT (15, 15) cuối cùng đã xác nhận, chỉ dùng giá đến τ. V = 756 phiên cuối tính đến $t^*$;
   C = phần dữ liệu của phiên bản trước V.
2. Trên C: Jump Model (λ của S4) tạo target; lọc biến vĩ mô; z-score; huấn luyện classifier. Trên V: làm mượt xác suất
   và chọn ngưỡng.
3. Ước lượng lại toàn bộ trên dữ liệu của phiên bản đến τ và dự báo các phiên từ τ+1 đến mốc kế tiếp với ngưỡng vừa
   chọn. Target là trạng thái Jump Model tại $t$; feature lấy tại $t$.

| Phiên bản | Bắt đầu | Feature ứng viên |
|---|---|---|
| A | 2006 | 3 feature giá + 7 biến vĩ mô đã lọc |
| A′ | 09/01/2009 | như A |
| B | 09/01/2009 | như A′ + độ rộng thị trường F1–F7 |
| A0 | 2006 | chỉ 3 feature giá |
| A_bo08 | 2006 | như A, bỏ 27/03–15/08/2008 khỏi dữ liệu huấn luyện (độ nhạy) |

- **Lọc vĩ mô** (Q010 mục 4): hồi quy $x_m = a + b\cdot\text{Bear} + e$ trên dữ liệu huấn luyện của lần fit; sai số chuẩn
  HAC Bartlett có làm trắng VAR(1) và bước trễ tự động Newey–West (1994); giữ biến khi $|t| \ge 1{,}96$.
  Code: `m1_tang2.hac_t`, `m1_tang2.loc_vi_mo`.
- **Logistic L1** (2.11)–(2.12): `LogisticRegression(penalty="l1", solver="liblinear")`, với $C = 1/\lambda_{L1}$.
  C chọn một lần cho từng phiên bản trên dữ liệu đến 31/12/2015: CV 5 khối liền nhau, deviance, quy tắc 1-SE nghiêng về
  điều chuẩn mạnh hơn, lưới $C = 10^k$ với $k$ từ −3 đến 2, bước 0,5 (Q010 mục 1, Q013). Phiên bản A có C = 0,1.
  Code: `m1_tang2.make_clf`.
- **Họ classifier** (Q010 mục 2): logistic, random forest (500 cây), XGBoost (tham số mặc định). Họ chính chọn một lần
  trên phiên bản A theo BAC trên V ở ngưỡng 0,5 và quy tắc 1-SE, ưu tiên họ đơn giản hơn: kết quả là logistic.
- **Làm mượt xác suất** (Q011): $s_t = (1-a)\,s_{t-1} + a\,p_t$, $a = 1 - 0{,}5^{1/h}$, $h = 2$, nối liền qua các mốc.
  Code: `m1_tang2.ewm_prob`, `m1_tang2.chon_h`.
- **Quy tắc ngưỡng** (Q002, Q010 mục 3): trên lưới 0,05; 0,10; …; 0,95, chỉ giữ ngưỡng có số báo động giả mỗi năm trên V
  không cao hơn của Jump Model online trên cùng V, rồi chọn ngưỡng có BAC cao nhất (hòa thì gần 0,5); không ngưỡng nào đạt
  thì dùng 0,95 và gắn cờ. Code: `m1_tang2.chon_nguong`.

Các lựa chọn chốt trước OOS nằm trong `m1_chon_truoc_oos.json` (bước `m1_tang2.py --chi-chon`).

## 5. Chấm điểm

Định nghĩa trong `metric.py`, áp dụng trong `e1_e2_cham_oos.py` (Q015):

- **Đợt Bear**: đoạn liên tục các phiên có nhãn LT = 1. Đợt bắt đầu trước 01/01/2016 không tính vào độ trễ (Q007).
- **Độ trễ phát hiện**: số phiên từ ngày đầu đợt đến tín hiệu Bear đầu tiên trong đợt; tín hiệu đã bật từ ngày đỉnh
  thì độ trễ bằng 0. Hết đợt không có tín hiệu là bỏ lỡ.
- **Báo động giả**: lần chuyển tín hiệu 0 → 1 tại $t$ khi nhãn tại $t$ là Bull và không có đợt Bear nào bắt đầu trong
  20 phiên sau $t$. "Mỗi năm" trên OOS = số phiên OOS / 10.
- **Nhấp nháy**: số lần đổi tín hiệu mỗi năm. **BAC** = (TPR + TNR) / 2.
- **RQ2**: sign test chính xác một phía trên độ trễ từng đợt (bỏ lỡ tính là chậm nhất), kèm điều kiện báo động giả
  mỗi năm của bên thách thức không cao hơn. Mức trả lời Có / Không / Chưa đủ bằng chứng theo Q016.

## 6. Backtest và Deflated Sharpe Ratio

Code: `b1_b3_backtest.py` (Q015, Q017, Q018).

- **Vị thế**: Bull thì nắm VN-Index, Bear thì giữ tiền hưởng $rf$. Tín hiệu tại phiên $t$ giao dịch theo giá đóng cửa
  phiên $t+1$, nên vị thế trong phiên $u$ là $P_u = 1 - s_{u-2}$ (`vi_the`).
- **Chi phí**: 0,15% mỗi chiều và thuế 0,1% khi bán, trừ vào phiên có lệnh (`loi_suat_chien_luoc`). Độ nhạy: phí 0;
  0,10%; 0,25%; 0,35% mỗi chiều.
- **Sharpe** (2.13): trung bình chia độ lệch chuẩn của lợi suất vượt $rf$ hằng ngày, nhân $\sqrt{249{,}8}$ (số phiên trung
  bình mỗi năm 2016–2025). **MDD** (2.14) trên giá trị tài sản. **Calmar** = lợi suất vượt trung bình năm hóa / |MDD|,
  chỉ để mô tả.
- **So sánh Sharpe (RQ3)**: khoảng tin cậy studentized bằng circular block bootstrap (M = 499) theo Ledoit và Wolf (2008),
  độ dài khối theo Politis và White (2004); đối chiếu bằng sai số chuẩn HAC qua delta method. Đạt khi chênh lệch dương và
  cả hai p-value dưới 0,05; đọc từng phần theo Holm với k = 3.
- **DSR** (Bailey và López de Prado, 2014): M là số chiến lược có tính Sharpe trong lần chạy backtest (M = 9; Q014,
  Q018). Số thử nghiệm hiệu dụng là $\hat N = \hat\rho + (1-\hat\rho)M$ với $\hat\rho$ là tương quan trung bình của lợi
  suất vượt. Khi đó:

```math
SR_0 = \sqrt{V[SR]}\Big((1-\gamma)\,\Phi^{-1}\big(1-\tfrac{1}{\hat N}\big) + \gamma\,\Phi^{-1}\big(1-\tfrac{1}{\hat N e}\big)\Big),
\qquad DSR = \Phi\!\left(\frac{(SR - SR_0)\sqrt{T-1}}{\sqrt{1 - \hat\gamma_3 SR + \frac{\hat\gamma_4 - 1}{4}SR^2}}\right)
```

  với $\gamma$ là hằng số Euler–Mascheroni, $\hat\gamma_3$, $\hat\gamma_4$ là độ lệch và độ nhọn của lợi suất, Sharpe
  tính theo ngày. Code: `dsr`, `bang_dsr`.

## 7. Mô phỏng

- Bốn DGP ước lượng trên 2006–2015 (`dgp.py`, `s1_uoc_luong_dgp.py`): MS Gaussian (đối chứng), MS-AR(1) Gaussian,
  MS-GARCH(1,1) và GARCH(1,1)-t một trạng thái (null). Bear là trạng thái có độ lệch chuẩn lớn hơn.
- `mo_phong.py` sinh 200 chuỗi hiệu chỉnh và 200 chuỗi kiểm định mỗi DGP (hai dãy seed riêng). Mỗi chuỗi gồm 250 phiên
  khởi động feature, một đoạn huấn luyện dài bằng số phiên 2006–2015 và một đoạn đánh giá dài bằng số phiên 2016–2025.
  Trên từng chuỗi, script ước lượng tầng 1 và heuristic rồi ghi metric.
- `s4_s7_phan_tich.py` chọn λ, L, p trên bộ hiệu chỉnh và kiểm định trên bộ kiểm định (Q008).
