"""H1 – Hậu kiểm mô tả sau OOS cho mục 4.1.3 và 4.2 (bổ sung 08/12/2026).

Mọi phân tích ở đây được làm SAU khi đã xem kết quả OOS. Chúng không đổi thiết kế, không đổi tham số, không đổi câu trả
lời của RQ nào, và không cộng vào số thử nghiệm M của DSR (không sinh chuỗi lợi suất chiến lược).

  H1a. Độ bất định của báo động giả RQ1 (Q016: RQ1 chỉ mô tả): circular block bootstrap trên chuỗi chỉ báo báo động giả
       hằng ngày của từng cặp mô hình (cùng các ngày được lấy lại cho cả hai mô hình). Độ dài khối theo Politis & White
       (2004), như b1_b3_backtest; độ nhạy với khối 21, 63, 126 phiên. Khoảng phân vị 95%; không báo cáo p-value.
  H1b. ν của Student-t HMM so với excess kurtosis của cửa sổ huấn luyện và tỷ lệ ngày hai HMM cho tín hiệu khác nhau.
  H1c. Jump Model trực tuyến khi cửa sổ huấn luyện bắt đầu từ 2009 thay vì 2006 (cùng λ): độ trễ từng đợt, báo động giả,
       và tâm trạng thái Bear tại mốc dùng cho đợt 2022.
  H1d. Mức đồng thuận giữa tầng 2 (A, logistic) và Jump Model trực tuyến; khoảng cách xác suất đến ngưỡng.
  H1e. Jump Model trực tuyến với λ = 0 (bỏ mức phạt) trên OOS.
  H1f. Biến động ngày kế tiếp sau khi cổ phiếu HOSE đóng cửa ở giá sàn (giá trần), so với cổ phiếu giảm (tăng) gần biên
       nhưng không chạm, theo thiết kế của Kim & Rhee (1997, tr. 890–892); bỏ các ngày chạm biên liên tiếp.
  H1g. Nối với detector, theo từng đợt Bear OOS: ngày "nằm sàn hàng loạt" (F1 >= phân vị 95% của F1 trên OOS) đặt cạnh
       ngày A′ (logistic), B (logistic) và Jump Model trực tuyến phát hiện.
  H1h. Nối với chỉ số trên toàn OOS (OOS chỉ có biên độ ±7%): hồi quy r(t+1) và r(t+1)² của VN-Index theo F1(t) (và F4(t)),
       kiểm soát r(t) hoặc r(t)²; sai số chuẩn HAC Newey–West, độ trễ floor(4 (T/100)^(2/9)).
Chạy: python scripts/h1_hau_kiem.py
Đầu ra: data/processed/h1_*.csv, data/processed/h1_kiem_dinh.txt
"""
from __future__ import annotations

import json
import math
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metric as mt  # noqa: E402
import mo_hinh as m  # noqa: E402
import t1_walk_forward as t1  # noqa: E402
import e1_e2_cham_oos as e  # noqa: E402
from b1_b3_backtest import _bopt_cb, SEED as SEED_B  # noqa: E402
from mo_phong import PROC  # noqa: E402

M_BOOT = 1999
KHOI_NHAY = (21, 63, 126)
OOS = (e.OOS_TU, e.OOS_DEN)
CAP_RQ1 = (("jump", "gauss_hmm"), ("t_hmm", "gauss_hmm"), ("jump", "t_hmm"))


# ------------------------------------------------------------------------------------------------ H1a
def chi_bao_fa(sig, lab):
    fa, _ = mt.false_alarms(np.asarray(sig, int), np.asarray(lab, int), e.WINDOW)
    out = np.zeros(len(sig))
    out[fa] = 1.0
    return out


def cb_bootstrap(Ia, Ib, b, nam, M=M_BOOT, seed=SEED_B):
    rng = np.random.default_rng(seed)
    T = len(Ia)
    n_khoi = int(math.ceil(T / b))
    d, q = np.empty(M), np.full(M, np.nan)
    for i in range(M):
        st = rng.integers(0, T, n_khoi)
        idx = ((st[:, None] + np.arange(b)[None, :]) % T).ravel()[:T]
        a, c = Ia[idx].sum(), Ib[idx].sum()
        d[i] = (a - c) / nam
        if c > 0:
            q[i] = a / c
    return d, q


def h1a(S, lab, phien_nam):
    nam = (len(S) - e.WINDOW) / phien_nam
    I = {c: chi_bao_fa(S[c], lab) for c in ("gauss_hmm", "t_hmm", "jump")}
    rows = []
    for a, b_ in CAP_RQ1:
        b_pw = max(_bopt_cb(I[a]), _bopt_cb(I[b_]))
        for b, loai in [(b_pw, "politis_white")] + [(k, "nhay") for k in KHOI_NHAY]:
            d, q = cb_bootstrap(I[a], I[b_], b, nam)
            rows.append({"cap": f"{a}-{b_}", "khoi": int(b), "loai_khoi": loai, "fa_a": int(I[a].sum()),
                         "fa_b": int(I[b_].sum()), "chenh_nam": (I[a].sum() - I[b_].sum()) / nam,
                         "ty_so": I[a].sum() / I[b_].sum(),
                         "chenh_lo": np.percentile(d, 2.5), "chenh_hi": np.percentile(d, 97.5),
                         "ty_so_lo": np.nanpercentile(q, 2.5), "ty_so_hi": np.nanpercentile(q, 97.5),
                         "ty_le_chenh_duong": float((d >= 0).mean()), "M": M_BOOT})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ H1b
def spearman(a, b):
    """Tương quan hạng Spearman = Pearson trên hạng (không cần scipy)."""
    return float(a.rank().corr(b.rank()))


def h1b(r):
    par = pd.read_csv(PROC / "t1_tham_so.csv", parse_dates=["tau"])
    tp = par[par["mo_hinh"] == "t_hmm"].sort_values("moc").reset_index(drop=True)
    tp["nu"] = tp["tham_so"].map(lambda s: json.loads(s)["nu"])
    tp["kurt_train"] = [float(r.loc[t1.TRAIN_START:tau].kurt()) for tau in tp["tau"]]
    T1 = pd.read_csv(PROC / "t1_tin_hieu.csv", parse_dates=["date"]).set_index("date").loc[OOS[0]:OOS[1]]
    khac = ((T1["gauss_hmm_prob"] > 0.5) != (T1["t_hmm_prob"] > 0.5)).astype(float)
    taus = list(tp["tau"]) + [pd.Timestamp("2100-01-01")]
    tp["ty_le_ngay_khac"] = [float(khac[(khac.index > taus[k]) & (khac.index <= taus[k + 1])].mean())
                            for k in range(len(tp))]
    gp = par[par["mo_hinh"] == "gauss_hmm"].sort_values("moc").reset_index(drop=True)
    tp["kurt_hon_hop_gauss"] = [kurt_hon_hop(json.loads(s)) for s in gp["tham_so"]]
    tp["moc_so"] = np.arange(len(tp))
    return tp[["moc", "tau", "hoi_tu_q006", "nu", "kurt_train", "kurt_hon_hop_gauss", "ty_le_ngay_khac"]]


def kurt_hon_hop(par):
    """Excess kurtosis không điều kiện của hỗn hợp hai phân phối chuẩn theo phân phối dừng của Gaussian HMM đã ước lượng:
    nếu con số này gần excess kurtosis của dữ liệu thì việc đổi trạng thái đã giải thích phần đuôi dày."""
    c, sg, p = (np.asarray(par[k], float) for k in ("c", "sigma", "p"))
    pi = np.array([1 - p[1], 1 - p[0]]) / (2 - p[0] - p[1])
    mu = pi @ c
    d = c - mu
    m2 = pi @ (sg ** 2 + d ** 2)
    m4 = pi @ (3 * sg ** 4 + 6 * sg ** 2 * d ** 2 + d ** 4)
    return float(m4 / m2 ** 2 - 3)


# ------------------------------------------------------------------------------------------------ H1c, H1e
def walk_jump(y, X, dates, lam, train_start, seed=t1.SEED):
    a = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(train_start))))
    taus = t1.refit_points(dates, t1.FIRST_TAU, t1.STEP)
    ends = taus[1:] + [len(y) - 1]
    sig = np.full(len(y), -1)
    info = []
    for k, (tau, end) in enumerate(zip(taus, ends)):
        jf = m.fit_jump(X[a:tau + 1], y[a:tau + 1], lam, n_init=10, seed=seed + 7 * k)
        sig[tau + 1:end + 1] = m.jump_online(X[:end + 1], jf, window=tau - a + 1, start=tau + 1)
        s, yy = jf.states_train, y[a:tau + 1]
        th = jf.theta * jf.sd + jf.mu
        info.append({"moc": k, "tau": dates[tau].date(), "mot_trang_thai": jf.one_state,
                     "ty_le_bear_train": float(s.mean()),
                     "sd_bear_train": float(yy[s == 1].std()) if (s == 1).sum() > 1 else np.nan,
                     "sd_bull_train": float(yy[s == 0].std()) if (s == 0).sum() > 1 else np.nan,
                     "dd10_tam_bear": float(th[1, 0]), "dd10_tam_bull": float(th[0, 0])})
    return pd.Series(sig[taus[0] + 1:], index=dates[taus[0] + 1:]), pd.DataFrame(info)


def cham(sig, lab_full, idx, phien_nam):
    sig = sig.reindex(idx).to_numpy(int)
    lab = lab_full.reindex(idx).to_numpy(int)
    tre = []
    for d in e.dot_bear_oos(lab_full, idx):
        if d["vat_moc"]:
            continue
        t, _ = e.tre_mot_dot(sig, d["bat_dau"], d["ket_thuc"])
        tre.append((str(idx[d["bat_dau"]].date()), t))
    s = mt.summarize(sig, lab, e.WINDOW, phien_nam)
    return tre, s


# ------------------------------------------------------------------------------------------------ H1d
def h1d(S):
    M_ = pd.read_csv(PROC / "m1_tin_hieu.csv", parse_dates=["date"]).set_index("date").loc[OOS[0]:OOS[1]]
    a, j = M_["A_logistic"].astype(int), S["jump"].reindex(M_.index).astype(int)
    kc = (M_["A_logistic_prob"] - M_["A_logistic_nguong"]).abs()
    giong = a == j
    return {"ty_le_ngay_giong": float(giong.mean()), "so_ngay_khac": int((~giong).sum()),
            "kc_trung_vi_ngay_khac": float(kc[~giong].median()), "kc_trung_vi_ngay_giong": float(kc[giong].median()),
            "ty_le_ngay_khac_kc_duoi_0_1": float((kc[~giong] < 0.1).mean())}


# ------------------------------------------------------------------------------------------------ H1f
def h1f(M=999, seed=SEED_B):
    P = pd.read_csv(PROC / "d4_panel_hose.csv.gz", parse_dates=["date"],
                    usecols=["date", "symbol", "ref", "ceiling", "floor", "traded", "ex_right_flag", "at_floor",
                             "at_ceiling", "ret"])
    phien = pd.Index(np.sort(P["date"].unique()))
    P["vt"] = phien.get_indexer(P["date"])
    P = P.sort_values(["symbol", "date"]).reset_index(drop=True)
    g = P.groupby("symbol", sort=False)
    for c in ("ret", "traded", "vt", "ex_right_flag"):
        P[c + "_sau"] = g[c].shift(-1)
    for c in ("at_floor", "at_ceiling"):
        P[c + "_truoc"] = g[c].shift(1)
    ok = (P["traded"] == 1) & (P["ex_right_flag"] == 0) & (P["ref"] > 0) & (P["vt_sau"] == P["vt"] + 1) \
        & (P["ex_right_flag_sau"] == 0) & P["ret_sau"].notna()
    P = P[ok].copy()
    P["gh_duoi"] = P["floor"] / P["ref"] - 1.0
    P["gh_tren"] = P["ceiling"] / P["ref"] - 1.0
    P["v0"] = 1e4 * P["ret"] ** 2
    P["v1"] = 1e4 * P["ret_sau"] ** 2
    P["bien_do"] = np.where(P["date"] < pd.Timestamp("2013-01-15"), "5%", "7%")
    nhom = pd.Series("", index=P.index)
    nhom[(P["at_floor"] == 1) & (P["at_floor_truoc"] != 1)] = "san_cham"
    nhom[(P["at_floor"] == 0) & (P["ret"] <= 0.9 * P["gh_duoi"])] = "san_0.90"
    nhom[(P["at_floor"] == 0) & (P["ret"] > 0.9 * P["gh_duoi"]) & (P["ret"] <= 0.8 * P["gh_duoi"])] = "san_0.80"
    nhom[(P["at_ceiling"] == 1) & (P["at_ceiling_truoc"] != 1)] = "tran_cham"
    nhom[(P["at_ceiling"] == 0) & (P["ret"] >= 0.9 * P["gh_tren"])] = "tran_0.90"
    nhom[(P["at_ceiling"] == 0) & (P["ret"] < 0.9 * P["gh_tren"]) & (P["ret"] >= 0.8 * P["gh_tren"])] = "tran_0.80"
    P["nhom"] = nhom
    E = P[P["nhom"] != ""]
    rows = []
    rng = np.random.default_rng(seed)
    for bd in ("tat_ca", "5%", "7%"):
        Eb = E if bd == "tat_ca" else E[E["bien_do"] == bd]
        for ten, cham_, gan in (("san", "san_cham", "san_0.90"), ("tran", "tran_cham", "tran_0.90")):
            for c in (cham_, gan, cham_.replace("cham", "0.80")):
                x = Eb[Eb["nhom"] == c]
                rows.append({"bien_do": bd, "nhom": c, "n": len(x), "v0_tb": x["v0"].mean(), "v1_tb": x["v1"].mean(),
                             "v1_trung_vi": x["v1"].median(), "ty_le_khong_khop_sau": float((x["traded_sau"] == 0).mean()),
                             "v1_tb_chi_ngay_khop": x.loc[x["traded_sau"] == 1, "v1"].mean()})
            # khoảng tin cậy cho chênh lệch v1 trung bình (chạm – gần biên 0,90), bootstrap theo ngày sự kiện
            x = Eb[Eb["nhom"].isin([cham_, gan])]
            ngay = pd.Index(np.sort(x["date"].unique()))
            gi = ngay.get_indexer(x["date"])
            D = len(ngay)
            h = (x["nhom"] == cham_).to_numpy()
            sh = np.bincount(gi[h], weights=x["v1"].to_numpy()[h], minlength=D)
            nh = np.bincount(gi[h], minlength=D)
            sn = np.bincount(gi[~h], weights=x["v1"].to_numpy()[~h], minlength=D)
            nn = np.bincount(gi[~h], minlength=D)
            w = rng.multinomial(D, np.full(D, 1.0 / D), size=M).astype(float)
            diff = (w @ sh) / (w @ nh) - (w @ sn) / (w @ nn)
            rows.append({"bien_do": bd, "nhom": f"{ten}: cham - 0.90", "n": D,
                         "v1_tb": sh.sum() / nh.sum() - sn.sum() / nn.sum(),
                         "ci_lo": np.nanpercentile(diff, 2.5), "ci_hi": np.nanpercentile(diff, 97.5)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ H1g, H1h
def ols_hac(y, X):
    """OLS và sai số chuẩn HAC Newey–West (Bartlett), độ trễ floor(4 (T/100)^(2/9))."""
    T = len(y)
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ b
    L = int(4 * (T / 100.0) ** (2.0 / 9.0))
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for l in range(1, L + 1):
        w = 1.0 - l / (L + 1.0)
        G = Xu[l:].T @ Xu[:-l]
        S += w * (G + G.T)
    XtXi = np.linalg.inv(X.T @ X)
    V = XtXi @ S @ XtXi
    return b, np.sqrt(np.diag(V)), L


def h1g_h1h(S, lab_full, idx, r):
    Bd = pd.read_csv(PROC / "d4_breadth.csv", parse_dates=["date"]).set_index("date").reindex(idx)
    M_ = pd.read_csv(PROC / "m1_tin_hieu.csv", parse_dates=["date"]).set_index("date").reindex(idx)
    q95 = float(Bd["F1"].quantile(0.95))
    hl = (Bd["F1"] >= q95).to_numpy()
    sig = {"A'": M_["A'_logistic"].to_numpy(int), "B": M_["B_logistic"].to_numpy(int), "Jump": S["jump"].to_numpy(int)}
    rows = []
    for d in e.dot_bear_oos(lab_full, idx):
        if d["vat_moc"]:
            continue
        s, ket = d["bat_dau"], d["ket_thuc"]
        det = {k: (lambda t: None if t is None else s + t)(e.tre_mot_dot(v, s, ket)[0]) for k, v in sig.items()}
        hit = np.flatnonzero(hl[s:ket + 1])
        dau = s + int(hit[0]) if len(hit) else None
        rows.append({"dot": str(idx[s].date()), "nguong_F1_q95": q95,
                     "ngay_nam_san_hang_loat_dau": str(idx[dau].date()) if dau is not None else "",
                     "phien_tu_dau_dot_den_nam_san": (dau - s) if dau is not None else None,
                     **{f"tre_{k}": (v - s) if v is not None else None for k, v in det.items()},
                     **{f"{k}_trong_3_phien_sau_nam_san": bool(v is not None and hl[max(s, v - 3):v + 1].any())
                        for k, v in det.items()},
                     "F1_ngay_A'_phat_hien": float(Bd["F1"].iloc[det["A'"]]) if det["A'"] is not None else None,
                     "F1_max_dau_dot_den_A'": float(Bd["F1"].iloc[s:det["A'"] + 1].max()) if det["A'"] is not None else None})
    G = pd.DataFrame(rows)
    rr = r.reindex(idx).to_numpy(float)
    H = []
    for bien in ("F1", "F4"):
        f = Bd[bien].to_numpy(float)
        ok = ~np.isnan(f[:-1])
        for ten, y, ctrl in (("r(t+1)", rr[1:], rr[:-1]), ("r(t+1)^2", rr[1:] ** 2, rr[:-1] ** 2)):
            X = np.column_stack([np.ones(ok.sum()), f[:-1][ok], ctrl[ok]])
            b, se, L = ols_hac(y[ok], X)
            H.append({"bien": bien, "phu_thuoc": ten, "kiem_soat": "r(t)" if ten == "r(t+1)" else "r(t)^2", "T": int(ok.sum()),
                      "he_so": b[1], "se_hac": se[1], "t_hac": b[1] / se[1], "he_so_kiem_soat": b[2],
                      "t_kiem_soat": b[2] / se[2], "tre_hac": L})
        cao = f[:-1] >= np.nanquantile(f, 0.95)
        H.append({"bien": bien, "phu_thuoc": "mô tả: TB r(t+1) | r(t+1)^2 khi biến >= q95 so với còn lại",
                  "he_so": float(rr[1:][cao].mean()), "se_hac": float(rr[1:][~cao].mean()),
                  "t_hac": float((rr[1:][cao] ** 2).mean()), "he_so_kiem_soat": float((rr[1:][~cao] ** 2).mean()),
                  "T": int(cao.sum())})
    return G, pd.DataFrame(H)


# ------------------------------------------------------------------------------------------------ chạy
def main():
    t0 = time.time()
    S = e.doc_tin_hieu(PROC)
    idx = S.index
    lab_full, _ = e.doc_nhan(PROC, e.NHAN_CHINH)
    lab = lab_full.reindex(idx).to_numpy(int)
    phien_nam = len(idx) / 10.0
    L = [f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | {platform.platform()}",
         "Hậu kiểm mô tả sau OOS; không đổi thiết kế, không đổi câu trả lời RQ, không cộng vào M của DSR.", ""]

    A = h1a(S, lab, phien_nam)
    A.to_csv(PROC / "h1_bootstrap_bao_dong_gia.csv", index=False)
    L.append(f"H1a. Báo động giả RQ1, circular block bootstrap M = {M_BOOT}, seed {SEED_B}, khoảng phân vị 95%")
    for _, x in A.iterrows():
        L.append(f"  {x['cap']:<18} khối {x['khoi']:>3} ({x['loai_khoi']}): {x['fa_a']} vs {x['fa_b']} | chênh/năm "
                 f"{x['chenh_nam']:+.2f} [{x['chenh_lo']:+.2f}; {x['chenh_hi']:+.2f}] | tỷ số {x['ty_so']:.3f} "
                 f"[{x['ty_so_lo']:.3f}; {x['ty_so_hi']:.3f}] | tỷ lệ mẫu lặp chênh >= 0: {x['ty_le_chenh_duong']:.3f}")

    r, _ = t1.load_returns(PROC)
    B = h1b(r)
    B.to_csv(PROC / "h1_nu_kurtosis.csv", index=False)
    Bc = B[B["hoi_tu_q006"]]
    L += ["", "H1b. ν của Student-t HMM theo mốc (chỉ mốc hội tụ cho tương quan)",
          f"  số mốc hội tụ {len(Bc)}/{len(B)} | ν trung vị {Bc['nu'].median():.2f}, min {Bc['nu'].min():.2f}, "
          f"max {Bc['nu'].max():.2f} | số mốc ν < 10: {(Bc['nu'] < 10).sum()}, ν < 20: {(Bc['nu'] < 20).sum()}",
          f"  excess kurtosis cửa sổ huấn luyện: min {B['kurt_train'].min():.3f}, trung vị {B['kurt_train'].median():.3f}, "
          f"max {B['kurt_train'].max():.3f}",
          f"  Spearman(kurtosis, ν) = {spearman(Bc['kurt_train'], Bc['nu']):.3f} | "
          f"Spearman(ν, tỷ lệ ngày khác) = {spearman(Bc['nu'], Bc['ty_le_ngay_khac']):.3f}",
          f"  excess kurtosis của hỗn hợp Gaussian HMM (phân phối dừng): min {B['kurt_hon_hop_gauss'].min():.3f}, trung vị "
          f"{B['kurt_hon_hop_gauss'].median():.3f}, max {B['kurt_hon_hop_gauss'].max():.3f} | tỷ số hỗn hợp / dữ liệu "
          f"trung vị {(B['kurt_hon_hop_gauss'] / B['kurt_train']).median():.3f}",
          f"  Spearman với thứ tự mốc (xu hướng thời gian): kurtosis {spearman(Bc['kurt_train'], Bc['moc'].astype(float)):.3f}, "
          f"ν {spearman(Bc['nu'], Bc['moc'].astype(float)):.3f}",
          f"  tỷ lệ ngày hai HMM khác tín hiệu: trung bình {B['ty_le_ngay_khac'].mean():.4f}, max "
          f"{B['ty_le_ngay_khac'].max():.4f}; khi ν < 20: {Bc.loc[Bc['nu'] < 20, 'ty_le_ngay_khac'].mean():.4f}, "
          f"khi ν >= 20: {Bc.loc[Bc['nu'] >= 20, 'ty_le_ngay_khac'].mean():.4f}"]

    cfg = json.loads((PROC / "s4_chon_cau_hinh.json").read_text(encoding="utf-8"))
    lam = cfg["lambda"]["chon"]
    y = r.to_numpy(float)
    X = m.jump_features(y / 100.0)
    dates = r.index
    BT, BI = [], []
    for ten, lam_, start in (("jump_2006_kiem_tra", lam, t1.TRAIN_START), ("jump_2009", lam, "2009-01-01"),
                             ("jump_lambda0", 0.0, t1.TRAIN_START)):
        sig, info = walk_jump(y, X, dates, lam_, start)
        sig = sig.loc[OOS[0]:OOS[1]]
        tre, s = cham(sig, lab_full, idx, phien_nam)
        BT.append({"bien_the": ten, "lam": lam_, "bat_dau_train": start,
                   **{f"tre_{d}": t for d, t in tre}, "do_tre_trung_vi": s["do_tre_trung_vi"],
                   "false_alarm": s["false_alarm"], "false_alarm_nam": s["false_alarm_nam"],
                   "flicker_nam": s["flicker_nam"], "bac": s["bac"],
                   "trung_t1": float((sig.to_numpy(int) == S["jump"].to_numpy(int)).mean())})
        info["bien_the"] = ten
        BI.append(info)
    BT, BI = pd.DataFrame(BT), pd.concat(BI)
    BT.to_csv(PROC / "h1_jump_bien_the.csv", index=False)
    BI.to_csv(PROC / "h1_jump_tam_moc.csv", index=False)
    L += ["", "H1c, H1e. Jump Model trực tuyến – biến thể hậu kiểm (dòng đầu phải trùng t1_tin_hieu: trung_t1 = 1)"]
    for _, x in BT.iterrows():
        tre = ", ".join(f"{c[4:]}: {x[c]}" for c in BT.columns if c.startswith("tre_"))
        L.append(f"  {x['bien_the']:<20} λ = {x['lam']:.3f}, train từ {x['bat_dau_train']} | trùng t1 {x['trung_t1']:.4f} | "
                 f"trễ {tre} | trung vị {x['do_tre_trung_vi']} | báo động giả {x['false_alarm']} "
                 f"({x['false_alarm_nam']:.2f}/năm) | nhấp nháy {x['flicker_nam']:.2f}/năm | BAC {x['bac']:.3f}")
    d22 = pd.Timestamp("2022-01-07")
    for ten in ("jump_2006_kiem_tra", "jump_2009"):
        x = BI[BI["bien_the"] == ten]
        x = x[pd.to_datetime(x["tau"]) < d22].iloc[-1]
        L.append(f"  mốc dùng cho 07/01/2022 ({ten}, τ = {x['tau']}): tỷ lệ Bear train {x['ty_le_bear_train']:.3f} | "
                 f"σ(r) Bear {x['sd_bear_train']:.3f}, Bull {x['sd_bull_train']:.3f} (%/ngày) | dd10 tâm Bear "
                 f"{x['dd10_tam_bear']:.4f}, Bull {x['dd10_tam_bull']:.4f}")
    i22 = int(np.searchsorted(dates.values, np.datetime64(d22)))
    dd = X[i22:i22 + 67, 0]
    L.append(f"  dd10 thực tế 67 phiên từ 07/01/2022: trung vị {np.median(dd):.4f}, max {dd.max():.4f}; "
             f"σ(r) 67 phiên {y[i22:i22 + 67].std():.3f}")
    mm = pd.read_csv(PROC / "m1_moc.csv", parse_dates=["tau"])
    mm = mm[(mm["ho"] == "logistic") & (mm["tau"] < d22)]
    for pb in ("A", "A'"):
        x = mm[mm["phien_ban"] == pb].iloc[-1]
        L.append(f"  tầng 2 {pb} (τ = {x['tau'].date()}): tỷ lệ Bear của nhãn huấn luyện {x['ty_le_bear_nhan_T']:.3f}")

    Dd = h1d(S)
    L += ["", "H1d. Tầng 2 A (logistic) so với Jump Model trực tuyến trên OOS",
          f"  tỷ lệ ngày cùng tín hiệu {Dd['ty_le_ngay_giong']:.4f} ({Dd['so_ngay_khac']} ngày khác) | |p − ngưỡng| "
          f"trung vị: ngày khác {Dd['kc_trung_vi_ngay_khac']:.3f}, ngày giống {Dd['kc_trung_vi_ngay_giong']:.3f} | "
          f"ngày khác có |p − ngưỡng| < 0,1: {Dd['ty_le_ngay_khac_kc_duoi_0_1']:.3f}"]

    F = h1f()
    F.to_csv(PROC / "h1_cham_bien_hose.csv", index=False)
    L += ["", "H1f. Biến động ngày kế tiếp (r² x 10⁴) sau khi chạm biên, HOSE 2009–2025, bỏ ngày chạm biên liên tiếp, "
              "bỏ ngày giao dịch không hưởng quyền; khoảng tin cậy bootstrap theo ngày sự kiện (M = 999)"]
    for _, x in F.iterrows():
        if "ci_lo" in x and not pd.isna(x.get("ci_lo")):
            L.append(f"  [{x['bien_do']}] {x['nhom']}: chênh v1 {x['v1_tb']:+.2f} [{x['ci_lo']:+.2f}; {x['ci_hi']:+.2f}] "
                     f"| số ngày {x['n']}")
        else:
            L.append(f"  [{x['bien_do']}] {x['nhom']:<10} n {x['n']:>6} | v0 {x['v0_tb']:.2f} | v1 TB {x['v1_tb']:.2f}, "
                     f"trung vị {x['v1_trung_vi']:.2f} | không khớp ngày sau {x['ty_le_khong_khop_sau']:.3f} | "
                     f"v1 TB chỉ ngày khớp {x['v1_tb_chi_ngay_khop']:.2f}")
    G, Hh = h1g_h1h(S, lab_full, idx, r)
    G.to_csv(PROC / "h1_nam_san_va_phat_hien.csv", index=False)
    Hh.to_csv(PROC / "h1_nam_san_va_chi_so.csv", index=False)
    L += ["", f"H1g. Ngày nằm sàn hàng loạt (F1 >= q95 của OOS = {G['nguong_F1_q95'].iloc[0]:.4f}) và ngày phát hiện, theo đợt"]
    for _, x in G.iterrows():
        L.append(f"  đợt {x['dot']}: nằm sàn hàng loạt đầu tiên {x['ngay_nam_san_hang_loat_dau'] or '—'} "
                 f"(phiên {x['phien_tu_dau_dot_den_nam_san']}) | trễ A′ {x['tre_A' + chr(39)]}, B {x['tre_B']}, Jump {x['tre_Jump']} | "
                 f"trong 3 phiên sau nằm sàn: A′ {x['A' + chr(39) + '_trong_3_phien_sau_nam_san']}, "
                 f"B {x['B_trong_3_phien_sau_nam_san']}, Jump {x['Jump_trong_3_phien_sau_nam_san']} | "
                 f"F1 ngày A′ phát hiện {x['F1_ngay_A' + chr(39) + '_phat_hien']:.3f}, F1 max đến A′ {x['F1_max_dau_dot_den_A' + chr(39)]:.3f}")
    L += ["", "H1h. VN-Index OOS: hồi quy theo F(t), HAC Newey–West"]
    for _, x in Hh.iterrows():
        if str(x["phu_thuoc"]).startswith("mô tả"):
            L.append(f"  [{x['bien']}] {x['phu_thuoc']}: TB r(t+1) {x['he_so']:+.3f} vs {x['se_hac']:+.3f} | TB r(t+1)^2 "
                     f"{x['t_hac']:.2f} vs {x['he_so_kiem_soat']:.2f} | số ngày cao {x['T']}")
        else:
            L.append(f"  [{x['bien']}] {x['phu_thuoc']} ~ {x['bien']}(t) + {x['kiem_soat']}: hệ số {x['he_so']:+.3f} "
                     f"(SE {x['se_hac']:.3f}, t {x['t_hac']:+.2f}) | kiểm soát {x['he_so_kiem_soat']:+.3f} "
                     f"(t {x['t_kiem_soat']:+.2f}) | T {x['T']}, trễ HAC {x['tre_hac']}")
    L.append(f"\nThời gian chạy {time.time() - t0:.0f} giây")
    (PROC / "h1_kiem_dinh.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
