"""M1–M3 - Tầng 2: detector ML học nhãn Jump Model (Proposal 5.5; Q002 mục 3–5; Q009; Q010; Q011).

Chạy từ thư mục gốc repo:  python scripts/m1_tang2.py --jobs 8
Đầu vào (chỉ đọc):         data/processed/d1_vnindex.csv, d2_rf.csv, f1_feature.csv, s4_chon_cau_hinh.json
Đầu ra:                    data/processed/m1_tin_hieu.csv      xác suất, ngưỡng, tín hiệu theo ngày 2016–2025 (phiên bản x họ)
                           data/processed/m1_moc.csv           thông tin từng mốc: t*, C, V, ngưỡng, cờ, biến vĩ mô giữ lại
                           data/processed/m1_chon.json         M2 (C của logistic theo phiên bản), M3 (họ chính)
                           data/processed/m1_do_nhay_lambda.csv tín hiệu phiên bản A, họ chính, λ ∈ {5, ..., 500}
                           data/processed/m1_kiem_dinh.txt     log (không có metric OOS: chấm ở bước E)

Tại mỗi mốc τ (cùng lịch với T1: phiên cuối 2015, rồi mỗi 21 phiên):
  1. t* = điểm đổi chiều LT (15, 15) cuối cùng đã xác nhận, chỉ dùng giá <= τ (l1_nhan_lt.nhan_tai_moc).
     V = 756 phiên cuối tính đến t*; C = từ đầu phiên bản đến trước V.
  2. Trên C: Jump Model (λ của S4) -> nhãn; lọc biến vĩ mô bằng HAC; z-score; huấn luyện classifier.
     Trên V: Jump Model online (fit trên C, cửa sổ nhìn lại = độ dài C) làm mốc báo động giả; làm mượt xác suất bằng
     EWM halflife h (Q011; Shu et al. 2024b, tr. 11–12) rồi chọn ngưỡng.
     BAC và báo động giả trên V chấm theo nhãn LT tại τ (Q010 mục 3).
  3. Fit lại Jump Model, lọc biến, z-score, classifier trên toàn bộ dữ liệu của phiên bản đến τ; dự báo τ+1 ... τ kế tiếp
     với ngưỡng vừa chọn; xác suất OOS làm mượt liên tục qua các mốc. Target là trạng thái Jump Model tại t, feature tại t.
     Nhãn không bao giờ là feature.
Phiên bản: A (giá + vĩ mô đã lọc, từ 2006), A' (như A, từ 2009), B (A' + breadth F1–F7, từ 2009), A0 (chỉ giá, từ 2006).
Lọc vĩ mô: hồi quy x_m = a + b·Bear + e; HAC Bartlett, làm trắng sơ bộ VAR(1), bước trễ tự động (Newey & West 1994,
tr. 634–635; Q010 mục 4); giữ nếu |t| >= 1,96.
M2: C của logistic L1 chọn một lần cho từng phiên bản trên dữ liệu đến 31/12/2015 (Q010 mục 1): CV 5 khối liền nhau,
    deviance, 1-SE nghiêng về điều chuẩn mạnh hơn; lưới C = 10^k, k ∈ {−3; −2,5; …; 2}; lọc vĩ mô và z-score trong từng fold.
M3: họ chính chọn một lần trên phiên bản A tại mốc 31/12/2015 theo BAC trên V ở ngưỡng 0,5 và 1-SE theo thứ tự
    logistic < random forest < XGBoost; dùng chung cho mọi phiên bản (Q010 mục 2).
Q011: h ∈ {0, 2, 4, 8} chọn một lần sau M3, tại mốc đầu, phiên bản A, họ chính; dùng chung cho mọi phiên bản và mốc.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import math
import platform
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import l1_nhan_lt as l1  # noqa: E402
import metric as mt  # noqa: E402
import mo_hinh as m  # noqa: E402
import t1_walk_forward as t1  # noqa: E402
from mo_phong import PROC  # noqa: E402

try:
    from xgboost import XGBClassifier
    import xgboost
    XGB_VERSION = xgboost.__version__
except ImportError:                                     # môi trường không có xgboost: chỉ dùng trong test
    XGBClassifier, XGB_VERSION = None, None

V_LEN = 756
SEED = 20160105
FA_WINDOW = 20
THR_GRID = tuple(round(0.05 * k, 2) for k in range(1, 20))
C_GRID = tuple(10.0 ** (k / 2) for k in range(-6, 5))       # 10^-3 ... 10^2, bước 10^0,5
LAM_DO_NHAY = (5.0, 15.0, 50.0, 150.0, 500.0)
GIA = ["dd10", "sortino20", "sortino60"]
VI_MO = ["vm1_dgs2_d", "vm2_slope", "vm3_slope_d", "vm4_vix_dl", "vm5_vn1y_d", "vm6_usdvnd_dl", "vm7_hsi_dl"]
BREADTH = [f"br_F{i}" for i in range(1, 8)]
BIEN_7 = pd.Timestamp("2013-01-15")                          # biên độ ±7% từ 15/01/2013 (D5)
MIN_PHIEN_GIAI_DOAN = 252
HO = ("logistic", "rf", "xgb")
PHIEN_BAN = {"A": ("2006-01-01", GIA + VI_MO, True, False),
             "A'": ("2009-01-09", GIA + VI_MO, True, False),
             "B": ("2009-01-09", GIA + VI_MO + BREADTH, True, True),
             "A0": ("2006-01-01", GIA, False, False),      # (bắt đầu, cột ứng viên, có lọc vĩ mô, có breadth)
             "A_bo08": ("2006-01-01", GIA + VI_MO, True, False)}   # như A, bỏ đoạn biên hẹp 2008 khỏi dữ liệu huấn luyện
BO_08 = ("2008-03-27", "2008-08-15")                   # Q001: độ nhạy bỏ 27/03–15/08/2008 (R3)
THU = {"den": "2015-12-31", "first_tau": "2012-12-31", "tu": "2013-01-01"}   # R0: chạy thử 2013–2015


def chi_so_huan_luyen(dates, a, b, phien_ban):
    """Vị trí các phiên huấn luyện trong [a, b); phiên bản A_bo08 bỏ các phiên 27/03–15/08/2008."""
    idx = np.arange(a, b)
    if phien_ban == "A_bo08":
        d = dates[idx]
        idx = idx[~((d >= pd.Timestamp(BO_08[0])) & (d <= pd.Timestamp(BO_08[1])))]
    return idx


# ------------------------------------------------------------------------------------------------------ HAC
def hac_t(x, bear):
    """t của hệ số b trong x = a + b·bear + e; HAC Bartlett có làm trắng VAR(1), bước trễ tự động (Newey & West 1994,
    tr. 634–635, pt. 2.2). Trả (t, b, m) ; nan nếu không xác định (bear không đổi, phương sai bằng 0)."""
    x = np.asarray(x, float)
    z1 = np.asarray(bear, float)
    T = len(x)
    if T < 10 or z1.std() == 0 or x.std() == 0:
        return np.nan, np.nan, np.nan
    Z = np.column_stack([np.ones(T), z1])
    ZZ = Z.T @ Z
    beta = np.linalg.solve(ZZ, Z.T @ x)
    u = x - Z @ beta
    h = Z * u[:, None]                                     # h_t = Z_t u_t, T x 2
    h0, h1 = h[1:], h[:-1]
    A = (h0.T @ h1) @ np.linalg.inv(h1.T @ h1)            # VAR(1) của h_t
    hd = h0 - h1 @ A.T                                     # h†_t, t = 2..T (T - 1 dòng)
    w = np.array([0.0, 1.0])
    n = int(math.floor(4 * (T / 100) ** (2 / 9)))
    wh = hd @ w
    sig = np.array([(wh[j:] * wh[:len(wh) - j]).sum() / (T - 1) for j in range(n + 1)])
    s1 = 2 * np.sum(np.arange(1, n + 1) * sig[1:])
    s0 = sig[0] + 2 * np.sum(sig[1:])
    if not np.isfinite(s0) or s0 <= 0:
        return np.nan, np.nan, np.nan
    gamma = 1.1447 * ((s1 / s0) ** 2) ** (1 / 3)
    mm = int(math.floor(gamma * T ** (1 / 3)))
    S = hd.T @ hd / (T - 1)
    for j in range(1, mm + 1):
        if j >= len(hd):
            break
        Om = hd[j:].T @ hd[:len(hd) - j] / (T - 1)
        S += (1 - j / (mm + 1)) * (Om + Om.T)
    IA = np.linalg.inv(np.eye(2) - A)
    S = IA @ S @ IA.T
    H = np.linalg.inv(ZZ / T)
    V = H @ S @ H.T
    se = math.sqrt(V[1, 1] / T) if V[1, 1] > 0 else np.nan
    return (beta[1] / se if se and np.isfinite(se) else np.nan), float(beta[1]), mm


def loc_vi_mo(F, idx, bear):
    """Giữ biến vĩ mô có |t_HAC| >= 1,96 trên đúng các phiên idx (dữ liệu huấn luyện của lần fit)."""
    keep, tvals = [], {}
    for c in VI_MO:
        t, _, _ = hac_t(F.loc[idx, c].to_numpy(float), bear)
        tvals[c] = None if not np.isfinite(t) else round(float(t), 3)
        if np.isfinite(t) and abs(t) >= 1.96:
            keep.append(c)
    return keep, tvals


# ------------------------------------------------------------------------------------------------------ z-score
def zscore_fit(F, idx, cols, tau_idx=None, breadth_rule=None):
    """Mean/sd trên dữ liệu huấn luyện idx. Breadth: riêng theo giai đoạn biên ±5% / ±7% (Q001). Khi một giai đoạn có
    < 252 phiên trong idx: breadth_rule quyết định (Q010 mục 6); None -> lỗi. Trả (stats, cờ)."""
    st, co = {}, []
    for c in cols:
        if c in BREADTH:
            for gd, mask in (("5", idx < BIEN_7), ("7", idx >= BIEN_7)):
                sub = idx[mask]
                if len(sub) >= MIN_PHIEN_GIAI_DOAN:
                    x = F.loc[sub, c]
                elif breadth_rule == "tau" and tau_idx is not None:
                    pool = tau_idx[(tau_idx < BIEN_7) if gd == "5" else (tau_idx >= BIEN_7)]
                    x = F.loc[pool, c]
                    co.append(f"{c}_bien{gd}_dung_du_lieu_den_tau")
                elif breadth_rule == "gop":
                    x = F.loc[idx, c]
                    co.append(f"{c}_bien{gd}_dung_thong_ke_gop")
                else:
                    raise ValueError(f"Giai đoạn biên ±{gd}% có {len(sub)} phiên < {MIN_PHIEN_GIAI_DOAN} cho {c}")
                sd = float(x.std())
                st[(c, gd)] = (float(x.mean()), sd if sd > 0 else 1.0)
        else:
            x = F.loc[idx, c]
            sd = float(x.std())
            st[c] = (float(x.mean()), sd if sd > 0 else 1.0)
    return st, sorted(set(co))


def zscore_apply(F, idx, cols, st):
    out = np.empty((len(idx), len(cols)))
    for j, c in enumerate(cols):
        x = F.loc[idx, c].to_numpy(float)
        if c in BREADTH:
            m5, s5 = st[(c, "5")]
            m7, s7 = st[(c, "7")]
            is7 = np.asarray(idx >= BIEN_7)
            out[:, j] = np.where(is7, (x - m7) / s7, (x - m5) / s5)
        else:
            mu, sd = st[c]
            out[:, j] = (x - mu) / sd
    return out


# ------------------------------------------------------------------------------------------------------ classifier
def make_clf(ho, C=None, seed=SEED):
    if ho == "logistic":
        return LogisticRegression(penalty="l1", C=C, solver="liblinear", max_iter=5000, random_state=seed)
    if ho == "rf":
        return RandomForestClassifier(n_estimators=500, max_features="sqrt", min_samples_leaf=1, random_state=seed,
                                      n_jobs=1)
    if ho == "xgb":
        if XGBClassifier is None:
            raise RuntimeError("Chưa cài xgboost")
        return XGBClassifier(random_state=seed, n_jobs=1)
    raise ValueError(ho)


def fit_predict(ho, Xtr, ytr, Xte, C=None, seed=SEED):
    """Xác suất Bear trên Xte; nhãn một lớp -> xác suất hằng bằng lớp đó, cờ True."""
    if len(np.unique(ytr)) < 2:
        return np.full(len(Xte), float(ytr[0])), True
    if len(Xte) == 0:                                    # chế độ --chi-chon: mốc τ0 không có phiên OOS
        return np.empty(0), False
    clf = make_clf(ho, C, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(Xtr, ytr)
        return clf.predict_proba(Xte)[:, 1], False


# ------------------------------------------------------------------------------------------------------ ngưỡng
def fa_nam(sig, lab, phien_nam):
    s = mt.summarize(np.asarray(sig, int), np.asarray(lab, int), window=FA_WINDOW, phien_moi_nam=phien_nam)
    return s["false_alarm_nam"]


def chon_nguong(prob, lab, fa_moc, phien_nam, mot_lop=False):
    """Quy tắc ngưỡng (Proposal 5.5): trong các ngưỡng có báo động giả/năm trên V <= của Jump Model online, chọn BAC cao
    nhất (V không có Bear -> TNR); hòa -> gần 0,5; tín hiệu luôn bật trên V bị loại; không ngưỡng nào đạt -> 0,95 và cờ;
    nhãn trên C một lớp -> 0,5 và cờ. Trả (ngưỡng, cờ)."""
    if mot_lop:
        return 0.5, "nhan_C_mot_lop"
    lab = np.asarray(lab, int)
    co_bear = lab.any()
    best = None
    for thr in THR_GRID:
        sig = (np.asarray(prob) > thr).astype(int)
        if sig.all():
            continue
        if fa_nam(sig, lab, phien_nam) > fa_moc + 1e-12:
            continue
        score = mt.balanced_accuracy(sig, lab) if co_bear else float((sig[lab == 0] == 0).mean())
        cand = (score, -abs(thr - 0.5), thr)
        if best is None or cand[:2] > best[:2]:
            best = cand
    if best is None:
        return 0.95, "khong_nguong_dat"
    return best[2], ""


# ------------------------------------------------------------------------------------------------------ dữ liệu
def load_all(proc=PROC, den=None):
    r, close = t1.load_returns(proc, den)               # R0: bỏ dữ liệu sau `den` ngay khi đọc
    F = pd.read_csv(proc / "f1_feature.csv", parse_dates=["date"]).set_index("date")
    if den is not None:
        F = F.loc[:den]
    F = F.reindex(r.index)
    X = m.jump_features(r.to_numpy(float) / 100.0)
    return r, close, F, X


def phien_moi_nam(dates):
    d = dates[(dates >= pd.Timestamp("2006-01-01")) & (dates <= pd.Timestamp("2015-12-31"))]
    return float(pd.Series(d.year).value_counts().mean())


def lt_tai(close, d_tau):
    """Nhãn LT (15, 15) tại mốc τ đến t* (Series theo ngày) và t*."""
    ip = close.index.get_loc(d_tau)
    lab, ts = l1.nhan_tai_moc(close.to_numpy(float), ip, 0.15, 0.15)
    return pd.Series(lab, index=close.index[:ts + 1]), close.index[ts]


# ------------------------------------------------------------------------------------------------------ một mốc
def mot_moc(ctx, k, tau, end, phien_ban, ho_list, lam, C_by_pb, breadth_rule):
    """Chạy bước 1–3 cho một mốc, một phiên bản; trả (dòng mốc theo họ, xác suất OOS theo họ, ngưỡng theo họ)."""
    r, close, F, X = ctx["r"], ctx["close"], ctx["F"], ctx["X"]
    dates = r.index
    y = r.to_numpy(float)
    start, cols_all, co_loc, _ = PHIEN_BAN[phien_ban]
    a = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(start))))
    lt, tstar = lt_tai(close, dates[tau])
    i_ts = dates.get_loc(tstar)
    v0 = i_ts - V_LEN + 1
    iC, iV, iT = chi_so_huan_luyen(dates, a, v0, phien_ban), np.arange(v0, i_ts + 1), chi_so_huan_luyen(dates, a, tau + 1,
                                                                                                         phien_ban)
    if len(iC) < 252:
        raise RuntimeError(f"Đoạn C quá ngắn tại mốc {k} ({phien_ban}: {len(iC)} phiên)")
    idxC, idxV, idxT = dates[iC], dates[iV], dates[iT]
    lab_V = lt.reindex(idxV).to_numpy(int)

    # Bước 1–2: C và V
    jfC = m.fit_jump(X[iC], y[iC], lam, n_init=10, seed=SEED + 11 * k)
    yC = jfC.states_train
    jm_V = m.jump_online(X[:i_ts + 1], jfC, window=len(iC), start=v0)
    pn = ctx["phien_nam"]
    fa_jm = fa_nam(jm_V, lab_V, pn)
    keepC, tC = loc_vi_mo(F, idxC, yC) if co_loc else ([], {})
    colsC = [c for c in cols_all if c not in VI_MO or c in keepC]
    stC, coC = zscore_fit(F, idxC, colsC, tau_idx=idxT, breadth_rule=breadth_rule)
    XC, XV = zscore_apply(F, idxC, colsC, stC), zscore_apply(F, idxV, colsC, stC)

    # Bước 3: toàn bộ đến τ
    jfT = m.fit_jump(X[iT], y[iT], lam, n_init=10, seed=SEED + 13 * k)
    yT = jfT.states_train
    keepT, tT = loc_vi_mo(F, idxT, yT) if co_loc else ([], {})
    colsT = [c for c in cols_all if c not in VI_MO or c in keepT]
    stT, coT = zscore_fit(F, idxT, colsT, tau_idx=idxT, breadth_rule=breadth_rule)
    idxO = dates[tau + 1:end + 1]
    XT, XO = zscore_apply(F, idxT, colsT, stT), zscore_apply(F, idxO, colsT, stT)

    rows, probs = [], {}
    for ho in ho_list:
        C = C_by_pb.get(phien_ban) if ho == "logistic" else None
        pV, mot_lop = fit_predict(ho, XC, yC, XV, C, SEED + k)
        pO, mot_lopT = fit_predict(ho, XT, yT, XO, C, SEED + k)
        probs[ho] = {"pV": pV, "pO": pO, "mot_lop": mot_lop, "lab_V": lab_V, "fa_jm": fa_jm}
        rows.append({"phien_ban": phien_ban, "ho": ho, "moc": k, "tau": dates[tau].date(), "t_sao": tstar.date(),
                     "C_tu": idxC[0].date(), "C_den": idxC[-1].date(), "V_tu": idxV[0].date(), "V_den": idxV[-1].date(),
                     "nhan_T_mot_lop": mot_lopT, "fa_V_jump": fa_jm,
                     "bac_V_05": mt.balanced_accuracy((pV > 0.5).astype(int), lab_V) if lab_V.any() else np.nan,
                     "tpr_V_05": float(((pV > 0.5)[lab_V == 1]).mean()) if lab_V.any() else np.nan,
                     "tnr_V_05": float(((pV <= 0.5)[lab_V == 0]).mean()), "n1_V": int(lab_V.sum()),
                     "n0_V": int((lab_V == 0).sum()), "vi_mo_C": ";".join(keepC), "vi_mo_T": ";".join(keepT),
                     "t_hac_T": json.dumps(tT), "co_zscore": ";".join(sorted(set(coC + coT))),
                     "ty_le_bear_nhan_T": float(yT.mean()), "doi_nhan_T_nam": float(np.count_nonzero(np.diff(yT)) /
                                                                                     (len(yT) / pn))})
    return rows, probs, idxO


# ------------------------------------------------------------------------------------------------------ làm mượt (Q011)
H_GRID = (0, 2, 4, 8)


def ewm_prob(p, h, init=None):
    """EWM đệ quy trên xác suất: s_t = (1 - a) s_{t-1} + a p_t, a = 1 - 0,5^(1/h); h = 0 -> không làm mượt.
    init: giá trị đã làm mượt của phiên liền trước (nối liền qua các mốc); None -> s_0 = p_0. Chỉ dùng dữ liệu đến t."""
    p = np.asarray(p, float)
    if h == 0 or len(p) == 0:
        return p.copy()
    a = 1.0 - 0.5 ** (1.0 / h)
    out = np.empty_like(p)
    s = p[0] if init is None else (1 - a) * init + a * p[0]
    out[0] = s
    for t in range(1, len(p)):
        s = (1 - a) * s + a * p[t]
        out[t] = s
    return out


def nguong_lam_muot(rec, h, pn):
    """Làm mượt xác suất trên V (khởi đầu tại phiên đầu V) rồi áp quy tắc ngưỡng. Trả (ngưỡng, cờ, BAC, FA)."""
    ps = ewm_prob(rec["pV"], h)
    thr, co = chon_nguong(ps, rec["lab_V"], rec["fa_jm"], pn, rec["mot_lop"])
    sig = (ps > thr).astype(int)
    lab = rec["lab_V"]
    bac = mt.balanced_accuracy(sig, lab) if lab.any() else float((sig[lab == 0] == 0).mean())
    return thr, co, bac, fa_nam(sig, lab, pn)


def chon_h(rec, pn):
    """Q011 mục 2: chọn h trong {0, 2, 4, 8} một lần tại mốc đầu (phiên bản A, họ chính). Ưu tiên các h có ngưỡng đạt
    điều kiện báo động giả, lấy BAC trên V cao nhất; hòa -> h nhỏ hơn. Không h nào đạt -> h có báo động giả nhỏ nhất
    (hòa -> h nhỏ hơn)."""
    res = {h: nguong_lam_muot(rec, h, pn) for h in H_GRID}
    dat = [h for h in H_GRID if res[h][1] == ""]
    if dat:
        h = max(dat, key=lambda x: (round(res[x][2], 12), -x))
    else:
        h = min(H_GRID, key=lambda x: (res[x][3], x))
    return h, {str(k): {"nguong": v[0], "co": v[1], "bac_V": v[2], "fa_V": v[3]} for k, v in res.items()}


def gan_tin_hieu(recs, h, pn):
    """Cho một phiên bản x họ: recs = [(mốc, rec, idxO)] theo thứ tự thời gian. Chọn ngưỡng trên V đã làm mượt ở từng mốc;
    làm mượt xác suất OOS liên tục qua các mốc (Q011 mục 4). Trả (bảng ngày, danh sách (ngưỡng, cờ, BAC, FA) theo mốc)."""
    rows, info, prev = [], [], None
    for k, rec, idxO in sorted(recs, key=lambda x: x[0]):
        thr, co, bac, fa = nguong_lam_muot(rec, h, pn)
        ps = ewm_prob(rec["pO"], h, init=prev)
        if len(ps):
            prev = ps[-1]
        info.append((k, thr, co, bac, fa))
        for d, p_raw, p_s in zip(idxO, rec["pO"], ps):
            rows.append((d, k, p_raw, p_s, thr, int(p_s > thr)))
    return rows, info


# ------------------------------------------------------------------------------------------------------ M2
def chia_fold(n, n_fold=5, e=0):
    """CV khối liền nhau: trả [(train, test)]. e > 0 bỏ khỏi train e phiên trước và e phiên sau khối test (chỉ dùng cho
    kiểm tra độ vững Q013; thiết kế chính e = 0)."""
    out = []
    for te in np.array_split(np.arange(n), n_fold):
        idx = np.arange(n)
        out.append((idx[(idx < te[0] - e) | (idx > te[-1] + e)], te))
    return out


def m2_chon_C(ctx, phien_ban, lam, tau0, breadth_rule, n_fold=5, e=0):
    """C của logistic L1 cho một phiên bản: CV 5 khối liền nhau trên dữ liệu đến τ0; deviance; 1-SE về C nhỏ hơn.
    e: khoảng loại quanh khối test (mặc định 0 = thiết kế đã đăng ký)."""
    r, F, X = ctx["r"], ctx["F"], ctx["X"]
    dates = r.index
    y = r.to_numpy(float)
    start, cols_all, co_loc, _ = PHIEN_BAN[phien_ban]
    a = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(start))))
    iT = chi_so_huan_luyen(dates, a, tau0 + 1, phien_ban)
    idxT = dates[iT]
    jf = m.fit_jump(X[iT], y[iT], lam, n_init=10, seed=SEED)
    lab = jf.states_train
    dev = np.full((n_fold, len(C_GRID)), np.nan)
    for f, (tr, te) in enumerate(chia_fold(len(idxT), n_fold, e)):
        keep, _ = loc_vi_mo(F, idxT[tr], lab[tr]) if co_loc else ([], {})
        cols = [c for c in cols_all if c not in VI_MO or c in keep]
        st, _ = zscore_fit(F, idxT[tr], cols, tau_idx=idxT, breadth_rule=breadth_rule)
        Xtr, Xte = zscore_apply(F, idxT[tr], cols, st), zscore_apply(F, idxT[te], cols, st)
        for j, C in enumerate(C_GRID):
            p, _ = fit_predict("logistic", Xtr, lab[tr], Xte, C)
            p = np.clip(p, 1e-12, 1 - 1e-12)
            dev[f, j] = -2 * np.mean(lab[te] * np.log(p) + (1 - lab[te]) * np.log(1 - p))
    mean, se = dev.mean(axis=0), dev.std(axis=0, ddof=1) / math.sqrt(n_fold)
    jb = int(np.argmin(mean))
    j = min(i for i in range(len(C_GRID)) if mean[i] <= mean[jb] + se[jb])
    return {"phien_ban": phien_ban, "C": C_GRID[j], "C_best": C_GRID[jb], "deviance": mean.round(5).tolist(),
            "se": se.round(5).tolist(), "luoi_C": list(C_GRID), "cham_mep": j in (0, len(C_GRID) - 1), "e": e}


def m3_chon_ho(rows_moc0):
    """Họ chính: trên phiên bản A, mốc đầu, BAC trên V ở ngưỡng 0,5; 1-SE với SE = ½·√(TPR(1−TPR)/n1 + TNR(1−TNR)/n0)
    của họ tốt nhất; chọn họ đơn giản nhất theo thứ tự logistic < rf < xgb."""
    d = {r["ho"]: r for r in rows_moc0}
    best = max(d.values(), key=lambda r: r["bac_V_05"])
    tpr, tnr, n1, n0 = best["tpr_V_05"], best["tnr_V_05"], best["n1_V"], best["n0_V"]
    se = 0.5 * math.sqrt((tpr * (1 - tpr) / n1 if n1 else 0.0) + (tnr * (1 - tnr) / n0 if n0 else 0.0))
    for ho in HO:
        if ho in d and d[ho]["bac_V_05"] >= best["bac_V_05"] - se:
            return {"ho_chinh": ho, "bac_V_05": {h: d[h]["bac_V_05"] for h in d}, "se": se, "ho_tot_nhat": best["ho"]}


# ------------------------------------------------------------------------------------------------------ chạy
_CTX = {}


def _init(proc, den=None):
    r, close, F, X = load_all(proc, den)
    _CTX.update(r=r, close=close, F=F, X=X, phien_nam=phien_moi_nam(r.index))


def _task(job):
    k, tau, end, pb, ho_list, lam, C_by_pb, breadth_rule, tag = job
    rows, probs, idxO = mot_moc(_CTX, k, tau, end, pb, ho_list, lam, C_by_pb, breadth_rule)
    return tag, k, pb, rows, probs, [str(d.date()) for d in idxO]


def _bang_tin_hieu(res, h, pn, ten=lambda pb, ho, tag: f"{pb}_{ho}"):
    """Gom kết quả theo (tag, phiên bản, họ) -> bảng tín hiệu theo ngày và thông tin ngưỡng theo mốc."""
    nhom = {}
    for tag, k, pb, _, probs, idxO in res:
        for ho, rec in probs.items():
            nhom.setdefault((tag, pb, ho), []).append((k, rec, idxO))
    cols, info = {}, []
    for (tag, pb, ho), recs in nhom.items():
        rows, inf = gan_tin_hieu(recs, h, pn)
        c = ten(pb, ho, tag)
        for d, k, p_raw, p_s, thr, sg in rows:
            dd = cols.setdefault(d, {})
            dd[f"{c}_prob_tho"], dd[f"{c}_prob"], dd[f"{c}_nguong"], dd[c], dd[f"{c}_moc"] = p_raw, p_s, thr, sg, k
        info += [{"tag": tag, "phien_ban": pb, "ho": ho, "moc": k, "nguong": thr, "co": co, "bac_V": bac, "fa_V": fa}
                 for k, thr, co, bac, fa in inf]
    S = pd.DataFrame.from_dict(cols, orient="index").sort_index()
    S.index.name = "date"
    return S, pd.DataFrame(info)


def run(proc, jobs, lam, breadth_rule, phien_ban=tuple(PHIEN_BAN), ho_list=HO, do_nhay=True, log=print,
        first_tau=t1.FIRST_TAU, den=None):
    _init(proc, den)
    dates = _CTX["r"].index
    pn = _CTX["phien_nam"]
    taus = t1.refit_points(dates, first_tau)
    ends = taus[1:] + [len(dates) - 1]
    C_by_pb, m2 = {}, {}
    for pb in phien_ban:
        if "logistic" in ho_list:
            m2[pb] = m2_chon_C(_CTX, pb, lam, taus[0], breadth_rule)
            C_by_pb[pb] = m2[pb]["C"]
            log(f"M2 {pb}: C = {m2[pb]['C']:g} (C có deviance nhỏ nhất {m2[pb]['C_best']:g}; chạm mép lưới: "
                f"{m2[pb]['cham_mep']})")
    jobs_list = [(k, tau, end, pb, ho_list, lam, C_by_pb, breadth_rule, "chinh")
                 for k, (tau, end) in enumerate(zip(taus, ends)) for pb in phien_ban]
    with Pool(jobs, initializer=_init, initargs=(proc, den)) as pool:
        res = pool.map(_task, jobs_list) if jobs > 1 else [_task(j) for j in jobs_list]
    rows = pd.DataFrame([r for x in res for r in x[3]])
    m3 = m3_chon_ho(rows[(rows["phien_ban"] == "A") & (rows["moc"] == 0)].to_dict("records")) \
        if "A" in phien_ban else None
    if m3:
        log(f"M3: họ chính = {m3['ho_chinh']} | BAC trên V (ngưỡng 0,5, chưa làm mượt) {m3['bac_V_05']} | "
            f"SE {m3['se']:.4f}")
        rec0 = [x for x in res if x[1] == 0 and x[2] == "A"][0][4][m3["ho_chinh"]]
        h, bang_h = chon_h(rec0, pn)
    else:
        h, bang_h = H_GRID[1], {}
        log("Không chạy phiên bản A: dùng h = 2 chỉ để thử code")
    log(f"Q011: halflife làm mượt h = {h} | theo h: " + "; ".join(
        f"h={k}: ngưỡng {v['nguong']:.2f} {v['co'] or 'đạt'} BAC {v['bac_V']:.3f} FA {v['fa_V']:.2f}"
        for k, v in bang_h.items()))
    S, info = _bang_tin_hieu(res, h, pn)
    M = rows.merge(info.drop(columns="tag"), on=["phien_ban", "ho", "moc"], how="left")
    dn = None
    if do_nhay and m3:
        ho = m3["ho_chinh"]
        jl = [(k, tau, end, "A", (ho,), lam_s, C_by_pb, breadth_rule, lam_s)
              for lam_s in LAM_DO_NHAY for k, (tau, end) in enumerate(zip(taus, ends))]
        with Pool(jobs, initializer=_init, initargs=(proc, den)) as pool:
            res2 = pool.map(_task, jl) if jobs > 1 else [_task(j) for j in jl]
        dn, _ = _bang_tin_hieu(res2, h, pn, ten=lambda pb, ho_, tag: f"A_{ho_}_lam{tag:g}")
        dn = dn[[c for c in dn.columns if not c.endswith(("_prob_tho", "_moc"))]]
        for lam_s in LAM_DO_NHAY:                      # Jump Model online OOS cùng λ (mốc so sánh của H2 khi λ đổi)
            dn[f"jump_lam{lam_s:g}"] = jump_online_oos(_CTX["r"], lam_s, first_tau=first_tau).reindex(dn.index).to_numpy()
    return S, M, {"M2": m2, "M3": m3, "h": h, "bang_h": bang_h}, dn


def jump_online_oos(r, lam, first_tau=t1.FIRST_TAU, train_start=t1.TRAIN_START, step=t1.STEP, seed=t1.SEED):
    """Jump Model online như T1 cho một λ khác (dùng cho bảng độ nhạy H2)."""
    dates = r.index
    y = r.to_numpy(float)
    a = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(train_start))))
    taus = t1.refit_points(dates, first_tau, step)
    ends = taus[1:] + [len(y) - 1]
    X = m.jump_features(y / 100.0)
    sig = np.full(len(y), -1)
    for k, (tau, end) in enumerate(zip(taus, ends)):
        jf = m.fit_jump(X[a:tau + 1], y[a:tau + 1], lam, n_init=10, seed=seed + 7 * k)
        sig[tau + 1:end + 1] = m.jump_online(X[:end + 1], jf, window=tau - a + 1, start=tau + 1)
    return pd.Series(sig[taus[0] + 1:], index=[str(d.date()) for d in dates[taus[0] + 1:]])


CHON_DEN = "2015-12-31"


def chon_mot_lan(proc, lam, breadth_rule, phien_ban=tuple(PHIEN_BAN), ho_list=HO, log=print):
    """M2, M3, h tại mốc τ0 = 31/12/2015 với dữ liệu cắt khi đọc tại 31/12/2015 (không sinh tín hiệu OOS).
    Dùng đúng các hàm và seed như run() ở mốc 0, nên cho cùng lựa chọn."""
    _init(proc, CHON_DEN)
    dates = _CTX["r"].index
    if dates.max() > pd.Timestamp(CHON_DEN):
        raise RuntimeError("chế độ --chi-chon chỉ được dùng dữ liệu đến 31/12/2015")
    tau0 = dates.get_loc(pd.Timestamp(t1.FIRST_TAU))
    pn = _CTX["phien_nam"]
    C_by_pb, m2 = {}, {}
    for pb in phien_ban:
        m2[pb] = m2_chon_C(_CTX, pb, lam, tau0, breadth_rule)
        C_by_pb[pb] = m2[pb]["C"]
        log(f"M2 {pb}: C = {m2[pb]['C']:g} (C có deviance nhỏ nhất {m2[pb]['C_best']:g}; chạm mép lưới: "
            f"{m2[pb]['cham_mep']})")
    rows, probs, _ = mot_moc(_CTX, 0, tau0, tau0, "A", ho_list, lam, C_by_pb, breadth_rule)
    m3 = m3_chon_ho(rows)
    log(f"M3: họ chính = {m3['ho_chinh']} | BAC trên V (ngưỡng 0,5, chưa làm mượt) {m3['bac_V_05']} | SE {m3['se']:.4f}")
    h, bang_h = chon_h(probs[m3["ho_chinh"]], pn)
    log(f"Q011: halflife làm mượt h = {h} | theo h: " + "; ".join(
        f"h={k}: ngưỡng {v['nguong']:.2f} {v['co'] or 'đạt'} BAC {v['bac_V']:.3f} FA {v['fa_V']:.2f}"
        for k, v in bang_h.items()))
    r0 = rows[0]
    log(f"Mốc τ0 {r0['tau']}: t* {r0['t_sao']} | C {r0['C_tu']} -> {r0['C_den']} | V {r0['V_tu']} -> {r0['V_den']} | "
        f"báo động giả/năm của Jump Model online trên V {r0['fa_V_jump']:.2f}")
    return {"tau0": str(dates[tau0].date()), "du_lieu_den": str(dates.max().date()), "M2": m2, "C": C_by_pb,
            "M3": m3, "h": h, "theo_h": bang_h}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--breadth-rule", choices=["tau", "gop"], default=None,
                    help="Q010 mục 6: xử lý giai đoạn biên độ thiếu trong dữ liệu huấn luyện (bắt buộc nếu chạy B)")
    ap.add_argument("--phien-ban", nargs="*", default=None)
    ap.add_argument("--thu", action="store_true", help="R0: chỉ đọc dữ liệu đến 31/12/2015, tín hiệu 2013–2015")
    ap.add_argument("--chay-lai", default=None, help="lý do chạy lại OOS (ghi vào nhật ký)")
    ap.add_argument("--chi-chon", action="store_true",
                    help="chỉ tính M2, M3, h tại 31/12/2015, dữ liệu cắt khi đọc tại 31/12/2015; không sinh tín hiệu")
    args = ap.parse_args(argv)
    import r1_chay_oos as r1
    if args.chi_chon:
        return main_chi_chon(args, r1)
    if not args.thu:
        if XGBClassifier is None:                        # Q010 mục 2: M3 phải so đủ 3 họ
            r1.dung_neu_loi(["thiếu xgboost: chế độ OOS cần đủ 3 họ classifier (cài xgboost==2.1.1 trong env thesis)"])
        r1.dung_neu_loi(r1.kiem_tra_truoc_oos("m1_tang2.py", chay_lai=args.chay_lai))
    # R0: A' và B bắt đầu 2009 nên đoạn C ở các mốc 2013–2015 ngắn hơn 252 phiên -> chỉ chạy thử A, A0, A_bo08
    phien_ban = args.phien_ban or (["A", "A0", "A_bo08"] if args.thu else list(PHIEN_BAN))
    if args.thu:
        first_tau, tu, den, hau_to = THU["first_tau"], THU["tu"], THU["den"], "_thu"
    else:
        first_tau, tu, den, hau_to = t1.FIRST_TAU, "2016-01-01", None, ""
    t0 = time.time()
    cfg = json.loads((PROC / "s4_chon_cau_hinh.json").read_text(encoding="utf-8"))
    lam = cfg["lambda"]["chon"]
    L = [f"M1–M3 - tầng 2{' (CHẠY THỬ R0)' if args.thu else ''} | {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | pandas {pd.__version__}"
         f" | scikit-learn {sklearn.__version__} | xgboost {XGB_VERSION} | {platform.platform()}",
         f"λ = {lam:g} | V = {V_LEN} phiên | phiên bản {phien_ban} | quy tắc breadth {args.breadth_rule} | seed {SEED} | "
         f"mốc đầu {first_tau} | dữ liệu đến {den or '31/12/2025'}", ""]
    print("\n".join(L), flush=True)
    ho_list = HO if XGBClassifier is not None else ("logistic", "rf")
    S, M, chon, dn = run(PROC, args.jobs, lam, args.breadth_rule, tuple(phien_ban), ho_list,
                         log=lambda s: (print(s, flush=True), L.append(s)), first_tau=first_tau, den=den)
    f_s, f_m, f_c, f_d, f_l = (PROC / f"m1{hau_to}_tin_hieu.csv", PROC / f"m1{hau_to}_moc.csv",
                               PROC / f"m1{hau_to}_chon.json", PROC / f"m1{hau_to}_do_nhay_lambda.csv",
                               PROC / f"m1{hau_to}_kiem_dinh.txt")
    S.loc[tu:(den or "2025-12-31")].to_csv(f_s)
    M.to_csv(f_m, index=False)
    f_c.write_text(json.dumps(chon, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    if dn is not None:
        dn.to_csv(f_d)
    L.append("")
    for (pb, ho), g in M.groupby(["phien_ban", "ho"]):
        L.append(f"{pb:>6} {ho:<8}: ngưỡng trung vị {g['nguong'].median():.2f} | mốc không ngưỡng nào đạt (0,95) "
                 f"{int((g['co'] == 'khong_nguong_dat').sum())} | nhãn C một lớp {int((g['co'] == 'nhan_C_mot_lop').sum())}"
                 f" | mốc có z-score breadth theo quy tắc Q010 mục 6: {int((g['co_zscore'].fillna('') != '').sum())}")
    for pb in ("A", "A'", "B", "A_bo08"):
        g = M[(M["phien_ban"] == pb) & (M["ho"] == M["ho"].iloc[0])]
        if len(g):
            cnt = {c: float(np.mean([c in str(s).split(";") for s in g["vi_mo_T"]])) for c in VI_MO}
            L.append(f"Tỷ lệ mốc giữ biến vĩ mô ({pb}, fit đến τ): " + ", ".join(f"{c} {v:.2f}" for c, v in cnt.items()))
    L.append(f"Thời gian chạy: {(time.time() - t0) / 60:.1f} phút")
    f_l.write_text("\n".join(L) + "\n", encoding="utf-8")
    r1.ghi_nhat_ky("m1_tang2.py", "thu" if args.thu else "oos",
                   {"lam": lam, "phien_ban": phien_ban, "breadth_rule": args.breadth_rule, "jobs": args.jobs,
                    "first_tau": first_tau, "h": chon.get("h"), "ho_chinh": (chon.get("M3") or {}).get("ho_chinh"),
                    "chay_lai": args.chay_lai}, SEED, [f_s, f_m, f_c, f_d],
                   dau_vao=[PROC / "d1_vnindex.csv", PROC / "d2_rf.csv", PROC / "f1_feature.csv",
                            PROC / "s4_chon_cau_hinh.json"])
    print("\n".join(L[-10:]))


def main_chi_chon(args, r1):
    if XGBClassifier is None:
        r1.dung_neu_loi(["thiếu xgboost: M3 cần đủ 3 họ classifier (cài xgboost==2.1.1 trong env thesis)"])
    if args.breadth_rule is None:
        r1.dung_neu_loi(["chế độ --chi-chon chạy cả phiên bản B: cần --breadth-rule"])
    t0 = time.time()
    cfg = json.loads((PROC / "s4_chon_cau_hinh.json").read_text(encoding="utf-8"))
    lam = cfg["lambda"]["chon"]
    phien_ban = args.phien_ban or list(PHIEN_BAN)
    L = [f"M2, M3, h - chọn một lần trước OOS | {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"Python {platform.python_version()} | numpy {np.__version__} | scipy {scipy.__version__} | pandas {pd.__version__}"
         f" | scikit-learn {sklearn.__version__} | xgboost {XGB_VERSION} | {platform.platform()}",
         f"λ = {lam:g} | V = {V_LEN} phiên | phiên bản {phien_ban} | quy tắc breadth {args.breadth_rule} | seed {SEED} | "
         f"dữ liệu đến {CHON_DEN}", ""]
    print("\n".join(L), flush=True)
    chon = chon_mot_lan(PROC, lam, args.breadth_rule, tuple(phien_ban), HO,
                        log=lambda s: (print(s, flush=True), L.append(s)))
    L.append(f"Thời gian chạy: {(time.time() - t0) / 60:.1f} phút")
    f_c, f_l = PROC / "m1_chon_truoc_oos.json", PROC / "m1_chon_truoc_oos_kiem_dinh.txt"
    f_c.write_text(json.dumps(chon, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    f_l.write_text("\n".join(L) + "\n", encoding="utf-8")
    r1.ghi_nhat_ky("m1_tang2.py", "chon", {"lam": lam, "phien_ban": phien_ban, "breadth_rule": args.breadth_rule,
                                           "du_lieu_den": CHON_DEN, "h": chon["h"],
                                           "ho_chinh": chon["M3"]["ho_chinh"], "C": chon["C"]}, SEED, [f_c],
                   dau_vao=[PROC / "d1_vnindex.csv", PROC / "d2_rf.csv", PROC / "f1_feature.csv",
                            PROC / "s4_chon_cau_hinh.json"])


if __name__ == "__main__":
    main(sys.argv[1:])
