# Online Market Regime Detection on the Vietnamese Stock Market

**Comparing non-Gaussian Markov-switching models, the Statistical Jump Model and machine learning on VN-Index, 2006–2025**

[![Tests](https://github.com/giahuygiahuy271105-create/vnindex-regime-ml/actions/workflows/tests.yml/badge.svg)](https://github.com/giahuygiahuy271105-create/vnindex-regime-ml/actions/workflows/tests.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Code for the undergraduate thesis *"Hoàn thiện nhận diện trạng thái thị trường trực tuyến trên thị trường chứng khoán Việt Nam"*
(Bùi Gia Huy, Ho Chi Minh City University of Industry and Trade, 2026; supervisor: Assoc. Prof. Dr. Trần Phước).
Bản tiếng Việt: [README.vi.md](README.vi.md).

The thesis was defended on 21 December 2026. Project page with the main results and interactive charts:
https://giahuygiahuy271105-create.github.io/vnindex-regime-ml/

The project asks whether a Bear market on VN-Index can be detected **online** (each day, using only data up to that day)
faster and with fewer false alarms than a Gaussian hidden Markov model, and whether the resulting signal has economic value
after trading costs. All design choices were fixed on 2006–2015; the out-of-sample (OOS) period 2016–2025 was run once.

---

## Key results (OOS 2016–2025, five Bear episodes)

Answers are stated at the level of evidence used in the thesis: **Yes**, **No**, **Yes, descriptive only** or **Insufficient evidence**.

| Research question | Answer | Main evidence |
|---|---|---|
| **RQ1.1** Does a Student-t HMM reduce false alarms vs. a Gaussian HMM? | **No** | 3.43 vs 3.53 false alarms per year; flicker 12.1 vs 12.5 per year. The estimated degrees of freedom are large, so the two models nearly coincide. |
| **RQ1.2** Does the Statistical Jump Model? | **Yes, descriptive only** | 1.41 vs 3.53 false alarms per year (−60.0%; ratio 0.40, bootstrap interval 0.20–0.70) with the same median delay (12 sessions). Cost: a 66-session delay in the 2022 episode. |
| **RQ2.1** Does a classifier trained on Jump Model labels (tier 2, version A) detect Bear earlier than the online Jump Model? | **No** | Faster in 3 of 5 episodes, by 4 sessions in total; 1.81 false alarms per year. |
| **RQ2.2** Does adding market breadth help (B vs A′)? | **No** | Breadth raised false alarms from 1.71 to 2.32 per year and did not give earlier detection in episodes with many limit-down stocks. |
| **RQ3** Does the tier-2 signal add economic value after costs? | **Insufficient evidence** | Sharpe 0.540 vs 0.575 for buy-and-hold (p = 0.918 bootstrap, 0.905 HAC). Maximum drawdown −26.1% vs −45.3% (descriptive). Only MA200 reaches a Deflated Sharpe Ratio ≥ 0.95 (0.967). |

<p align="center">
  <img src="hinh/khoa_luan/hinh_4_9_gia_tri_tai_san.png" width="85%" alt="Wealth after costs and drawdown, tier-2 signal vs buy-and-hold"><br>
  <em>Wealth after costs and drawdown of the tier-2 strategy (A) vs buy-and-hold, OOS 2016–2025 (thesis Chart 4.9).</em>
</p>

## Method

<p align="center">
  <img src="hinh/khoa_luan/hinh_3_3_kien_truc_hai_tang.png" width="85%" alt="Two-tier detection framework"><br>
  <em>Two-tier detection framework (thesis Figure 3.3).</em>
</p>

- **Reference label.** Lunde–Timmermann filter with 15% / 15% thresholds on VN-Index. It is used for scoring and as a
  training target, never as a feature.
- **Tier 1: online detectors.** Gaussian HMM (benchmark), Student-t HMM and the Statistical Jump Model (λ = 5/3), all
  run online. Baselines: moving-average rule (L = 10), volatility-threshold rule (p = 50), and MA200 in the backtest.
- **Tier 2: machine learning.** L1-penalised logistic regression learns the Jump Model state from the Jump Model's price
  features and seven candidate macro variables (US 2-year yield, 10y–2y slope, VIX, Vietnamese 1-year yield, USD/VND,
  Hang Seng), screened on training data. Version A is trained from 2006, A′ from 2009, and B adds seven market-breadth
  variables built from the HOSE stock panel to A′. Random forest and XGBoost were the other candidate families.
- **Walk-forward.** Re-estimated every 21 sessions (119 refits); signal at day *t*, trade at the close of *t + 1*.
- **Parameter selection.** λ, L and p were chosen on data simulated from four data-generating processes
  (MS Gaussian, MS-AR(1), MS-GARCH, GARCH-t) estimated on 2006–2015, using the one-standard-error rule.
- **Scoring.** Detection delay per Bear episode, false alarms and flicker per year, balanced accuracy (BAC).
  RQ2 uses a one-sided sign test over episodes.
- **Backtest.** Long/cash on VN-Index with 0.15% brokerage per side plus 0.1% sales tax; the risk-free rate is the
  State Bank base rate spliced with the 1-year government bond yield. Sharpe differences are tested with the
  Ledoit–Wolf block bootstrap and HAC standard errors; the Deflated Sharpe Ratio counts every strategy with a Sharpe
  ratio in the backtest run as a trial (M = 9), adjusted for their average correlation (Q014, Q018).

Formulas, parameter values and the functions that implement each step are in
[`docs/phuong_phap.md`](docs/phuong_phap.md) (Vietnamese).

## Leakage controls

The out-of-sample period was run only after the design was frozen under the git tag `pre-oos`.
`scripts/r1_chay_oos.py` refuses to run OOS jobs unless that tag is in the history of `HEAD` and the working tree is clean,
and every OOS run appends a line (time, commit, script, configuration, seed, SHA-256 of outputs) to `nhat_ky_chay.csv`.

| Rule | Tests |
|---|---|
| The signal at *t* uses data up to *t* only; trading starts at *t + 1* | `test_f1` (truncation of price and macro features), `test_mo_hinh::test_cut_series_hmm_features_jump`, `test_mo_hinh::test_jump_online_matches_explicit_windows`, `test_t1::test_cat_chuoi`, `test_mo_phong::test_cut_chain_heuristics`, `test_b1_b3::test_tre_thuc_thi_t_cong_2` |
| The label at refit date τ uses data up to τ only, and is a target, never a feature | `test_l1::test_label_at_tau_stable`, `test_l1::test_label_at_tau_other_filters`, `test_m1::test_cat_chuoi_va_nhan_tai_tau` |
| Scaling, variable screening and hyper-parameter selection use the training data of that fit only | `test_m1::test_zscore_chi_tren_huan_luyen_va_theo_bien_do`, `test_m1::test_loc_vi_mo_chi_nhan_du_lieu_huan_luyen`, `test_m1::test_fit_predict_khong_co_phien_oos`, `test_d4::test_trong_so_khong_dung_ngay_t_va_tuong_lai` |
| US and Hong Kong data of day *d* are used for the Vietnamese session *d + 1* only | `test_d1_d3::test_tre_1_*`, `test_d1_d3::test_hsi_usdvnd_ngay_d_chi_dung_cho_phien_vn_sau_d`, `test_d1_d3::test_rf_khong_look_ahead` |
| No smoothed probabilities, Viterbi paths or full-sample states in signals | `test_mo_hinh::test_jump_online_matches_explicit_windows`, `test_t1::test_lt_online_khop_diem_xac_nhan` |
| OOS jobs run only from the frozen design, and every run is logged | `test_r1::test_chot_chan`, `test_r1::test_nhat_ky_danh_dau_code_chua_commit` |

Every design decision is recorded in [`quyet_dinh/`](quyet_dinh) (Q001–Q018 plus two leakage reviews); committed
decision files are never edited. [`quyet_dinh/README.md`](quyet_dinh/README.md) lists them with dates and when each was
made relative to the OOS run.

## Getting started

```bash
git clone https://github.com/giahuygiahuy271105-create/vnindex-regime-ml.git
cd vnindex-regime-ml
python -m venv .venv && source .venv/bin/activate      # or: conda create -n thesis python=3.11
pip install -r requirements-lock.txt                    # exact versions used for the thesis
pytest tests                                            # about 4 minutes; tests that need data are skipped
```

The test suite runs without any data (113 tests pass; tests that need `data/` or are marked slow are skipped).
Set `DGP_CHAM=1` or `MO_HINH_CHAM=1` to run the slow tests.

## Data

Raw data are not in the repository because the sources restrict redistribution (TradingView, CafeF, Yahoo Finance).
[`nguon_du_lieu.csv`](nguon_du_lieu.csv) lists every file expected in `data/raw/` with its source, URL, download date,
SHA-256 and how it was obtained. Compare the SHA-256 of each downloaded file with that column to confirm it is the
version used in the thesis.

- **Downloaded by script:** `d1_tai_cafef_2005_2008.py` (VN-Index 2005–2008), `d3_tai_vi_mo.py` (FRED DGS2, T10Y2Y,
  VIXCLS; Yahoo ^HSI, VND=X), `d1_d3_tai_tradingview_colab.py` (run on Colab: HOSE:VNINDEX, FX_IDC:USDVND).
- **Obtained manually:** VN-Index history 2009–2025 from CafeF, HOSE market-cap and end-of-day statistics,
  1-year government bond yield TVC:VN01Y, State Bank base rate 2005–2008 (compiled from official decisions).

## Reproducing the results

A step-by-step guide with every command, its outputs and run times is in [`docs/tai_lap.md`](docs/tai_lap.md)
(Vietnamese). In short, run the scripts in this order; each step reads the outputs of earlier steps from
`data/processed/`:

```
d1 → d2 → d3 → d4 (HOSE panel, breadth) → d5 → f1 → l1 → t0 → s1 → s2 → mo_phong (s3) → s4_s7
   → m1 --chi-chon → m2 → [pre-oos] → r1 (t1, m1) → e1_e2 → e3_e4 → b1_b3 → h1–h4 ;  Table 4.1: bang_4_1_thong_ke_mo_ta.py ;  figures: hinh_khoa_luan.py
```

OOS steps go through `python scripts/r1_chay_oos.py`. Each script writes `data/processed/<step>_*` and a check report
`data/processed/<step>_kiem_dinh.txt`.

| Thesis table / chart | Script | Output |
|---|---|---|
| Table 4.1 descriptive statistics | `bang_4_1_thong_ke_mo_ta.py` | `bang_4_1_thong_ke_mo_ta.csv`, `bang_4_1_kiem_dinh.txt` |
| Table 4.2 checks on 2006–2015 | `t0_bic_k.py`, `s1_uoc_luong_dgp.py`, `s4_s7_phan_tich.py` | `t0_bic_k.csv`, `s1_kiem_dinh.txt`, `s7_null.csv` |
| Table 4.3 OOS scores of tier-1 detectors | `e1_e2_cham_oos.py` | `e1_bang4.csv` |
| Table 4.4 delay per Bear episode | `e1_e2_cham_oos.py`, `h1_hau_kiem.py` | `e1_bang5_dot.csv`, `h1_nam_san_va_phat_hien.csv` |
| Table 4.5 performance after costs | `b1_b3_backtest.py` | `b1_bang7.csv` |
| Table 4.6 Deflated Sharpe Ratio | `b1_b3_backtest.py` | `b3_dsr.csv` |
| Table B.1 BAC by parameter (simulation) | `s4_s7_phan_tich.py` | `s4_bang_bac.csv` |
| Table B.2 macro variables kept | `e3_e4_do_nhay.py` | `e4_vi_mo.csv` |
| Charts 4.1–4.10, B.1–B.3; Figures 2.1, 3.1–3.4, A.1 | `hinh_khoa_luan.py` | `hinh/khoa_luan/` (captions in `chu_thich.md`) |
| Charts 4.11, B.4–B.9 (post-hoc diagnostics) | `h2_he_so_logistic.py`, `h3_phan_ra_va_d_t.py`, `h4_mo_hinh_moc_17_12_2021.py` | `hinh/hau_kiem/` |

In `hinh_khoa_luan.py`, keys `PL4.1`–`PL4.3` correspond to thesis Charts B.1–B.3 and `PLA.1` to Figure A.1.

## Repository structure

```
vnindex-regime-ml/
├── scripts/              one script per step (d1_*, f1_*, t1_*, m1_*, e1_*, b1_*, h1_* ...) and shared modules
│                         (mo_hinh.py: HMM and Jump Model; metric.py; dgp.py; mo_phong.py; heuristic.py)
├── tests/                pytest suite, including the leakage tests above
├── quyet_dinh/           design decisions Q001–Q018 and leakage reviews (never edited once committed)
├── docs/                 reproduction guide (tai_lap.md) and methodology with code locations (phuong_phap.md)
├── hinh/                 figures produced by the scripts (khoa_luan/: thesis figures; hau_kiem/: post-hoc)
├── nguon_du_lieu.csv     data sources, download dates and SHA-256
├── nhat_ky_chay.csv      log of every run: commit, configuration, seed and SHA-256 of the outputs
├── CITATION.cff          citation metadata (used by GitHub's "Cite this repository")
├── requirements.txt      direct dependencies; requirements-lock.txt: exact versions
├── CLAUDE.md             working conventions (roles, citation, git, leakage rules)
└── data/                 not in git: raw/ and processed/
```

## Limitations

- The OOS period contains only five Bear episodes; the sign test reaches 5% only if a detector wins all five.
- Delays, false alarms and BAC are measured against a Lunde–Timmermann (15%, 15%) label built for this thesis; other
  filters are used only as sensitivity checks.
- The 2022 delay depends on the training sample: the Jump Model takes 66 sessions when trained from 2006 and 8 sessions
  when trained from 2009.
- VN-Index is a price index without dividends, which understates the return of strategies that hold the index longer
  (such as buy-and-hold). Results depend on the assumed cost, so several cost levels are reported.
- The robustness check of RQ1 covers only the simulated data-generating processes used; the MS-GARCH version with
  Student-t noise did not converge.

The full list, with directions for further research, is Table 5.2 of the thesis.

## AI use disclosure

The author used the AI tool Claude to help with: finding data sources and writing data download and processing code;
writing and testing Python code for model estimation, backtesting and figures, following designs and parameters decided
by the author; searching and summarising references (every citation was checked against the original); restructuring
and condensing chapters; and proofreading and checking the numbers in the thesis against code outputs. Decisions on the
research questions, models, parameters and interpretation of results were made by the author, who takes responsibility
for the whole content.

## Citation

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

The thesis PDF is attached to [release v1.0.0](https://github.com/giahuygiahuy271105-create/vnindex-regime-ml/releases/tag/v1.0.0).

## License

Code is released under the [MIT License](LICENSE). The license does not cover third-party data, which are not included.
