"""B1–B3 – Backtest, trả lời RQ3 (RQ3.1, RQ3.2) và Deflated Sharpe Ratio
(Proposal 5.6, 6.3; Q014; Q016; kế hoạch B1–B3).

B1 – Chiến lược: Bull thì nắm VN-Index, Bear thì giữ tiền hưởng rf. Tín hiệu tại phiên t, giao dịch theo giá đóng cửa
     phiên t+1: vị thế giữ trong phiên u (đóng cửa u−1 → đóng cửa u) là P_u = 1 − s_{u−2}. Lợi suất phiên t+1 vẫn thuộc vị
     thế cũ. Phí 0,15% mỗi chiều + thuế 0,1% khi bán, trừ vào phiên có lệnh. Vào lệnh đầu tiên tại đóng cửa phiên OOS thứ
     hai; không tất toán cuối kỳ. VN-Index là chỉ số giá (không gồm cổ tức) – nêu ở hạn chế (Huy chốt 03/12/2026).
     MA200: Bear khi giá đóng cửa < trung bình 200 phiên gần nhất kể cả t (Huy chốt 03/12/2026).
     Sharpe: trung bình / độ lệch chuẩn của lợi suất vượt rf hằng ngày × √249,8 (số phiên trung bình mỗi năm 2016–2025).
     Calmar (mô tả, Q017): lợi suất vượt rf trung bình năm hóa / |Max Drawdown| (Shu, Yu & Mulvey 2024a, tr. 15, Bảng 4).
B2 – RQ3.1: A logistic so với buy-and-hold; RQ3.2: A so với MA 10 và so với volatility. Mỗi so sánh:
     C (chính): khoảng tin cậy studentized bằng circular block bootstrap của cặp lợi suất vượt, M = 499; p-value theo
       Ledoit & Wolf (2008, tr. 853–855, pt. 6–9); sai số chuẩn trong mẫu bootstrap theo khối (tr. 854);
       độ dài khối = b̂_opt,CB lớn nhất trên 4 chuỗi mô-men (r_i, r_n, r_i², r_n²) theo Politis & White (2004, tr. 58–60,
       pt. 8, 11–14; M = 2m̂ theo tr. 59).
     A (đối chiếu): sai số chuẩn HAC bằng delta method (Ledoit & Wolf 2008, tr. 851–853, pt. 1–5): kernel Bartlett,
       làm trắng VAR(1), bước trễ tự động Newey & West (1994, tr. 634–635) với w = ∇f, hiệu chỉnh T/(T − 4).
     Đạt: Δ > 0, p_C và p_A cùng dưới 0,05. RQ3 trả lời CÓ khi cả 3 so sánh đạt (quy tắc giao). Không thì đọc từng phần theo
     Holm k = 3 trên p_C (ngưỡng 0,05/3; 0,05/2; 0,05), mỗi bước cũng đòi Δ > 0 và p_A dưới cùng ngưỡng.
     Mức trả lời (Q016): so sánh không đạt là CHƯA ĐỦ BẰNG CHỨNG (không bác bỏ H0), không phải KHÔNG.
B3 – DSR (Bailey & López de Prado 2014, tr. 98, pt. 1–2; tr. 104–105, Phụ lục C) cho mọi chiến lược ở phí chính:
     M = số chiến lược có tính Sharpe trong lần chạy này (Q014); N̂ = ρ̂ + (1 − ρ̂)M, ρ̂ = tương quan trung bình của
     lợi suất vượt; V[SR_n] = phương sai Sharpe hằng ngày giữa các chiến lược. Báo cáo kèm bản chỉ đếm 4 chiến lược RQ3.
     Độ nhạy: phí 0; 0,10%; 0,25%; 0,35% mỗi chiều; rf = 0.
Chạy: python scripts/b1_b3_backtest.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_e2_cham_oos as e  # noqa: E402
import metric as mt  # noqa: E402
from mo_phong import PROC  # noqa: E402

GOC = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HINH = GOC / "hinh"
PHI, THUE = 0.0015, 0.001
PHI_NHAY = (0.0, 0.0010, 0.0025, 0.0035)
M_BOOT = 499
SEED = 20160301
CHINH = "A_logistic"
SO_SANH = {"RQ3.1": ("A_logistic", "buy_hold"), "RQ3.2_ma": ("A_logistic", "ma"), "RQ3.2_vol": ("A_logistic", "vol")}
CHIEN_LUOC = ("A_logistic", "buy_hold", "ma", "vol", "ma200", "gauss_hmm", "t_hmm", "jump", "lt_online")
RQ3 = ("A_logistic", "buy_hold", "ma", "vol")
TEN = {"A_logistic": "Tầng 2 (A, logistic)", "buy_hold": "Buy-and-hold", "ma": "MA 10", "vol": "Volatility",
       "ma200": "MA200", "gauss_hmm": "Gaussian HMM", "t_hmm": "Student-t HMM", "jump": "Jump Model online",
       "lt_online": "LT online"}


# ------------------------------------------------------------------------------------------------------ B1
def vi_the(s):
    """Tín hiệu Bear s_t (1/0) → vị thế cổ phiếu P_u = 1 − s_{u−2}; hai phiên đầu chưa có vị thế (NaN)."""
    s = pd.Series(s).astype(float)
    return 1.0 - s.shift(2)


def loi_suat_chien_luoc(P, R, rf, phi=PHI, thue=THUE):
    """Lợi suất ròng phiên u: (1 + P_u R_u + (1 − P_u) rf_u)(1 − chi phí lệnh đặt tại đóng cửa u) − 1.
    Lệnh tại đóng cửa u khi P_{u+1} ≠ P_u: mua tốn phi, bán tốn phi + thue. Phiên đầu có vị thế: lệnh vào từ tiền mặt."""
    P = pd.Series(np.asarray(P, float), index=R.index)
    tho = P * R + (1 - P) * rf
    sau = P.shift(-1)
    truoc_dau = P.notna() & P.shift(1).isna()                   # lệnh vào đầu tiên đặt tại đóng cửa phiên trước
    phi_vao = pd.Series(0.0, index=R.index)
    phi_vao[truoc_dau & (P == 1)] = phi
    mua = (sau == 1) & (P == 0)
    ban = (sau == 0) & (P == 1)
    cp = mua * phi + ban * (phi + thue)
    ret = (1 + tho) * (1 - cp) * (1 - phi_vao) - 1
    return ret[P.notna()], int(mua.sum() + ban.sum() + (truoc_dau & (P == 1)).sum())


def chi_so(ret, rf, phien_nam):
    ex = ret - rf.reindex(ret.index)
    w = (1 + ret).cumprod()
    dd = w / w.cummax() - 1
    nam = len(ret) / phien_nam
    return {"sharpe_nam": float(ex.mean() / ex.std(ddof=1) * math.sqrt(phien_nam)),
            "loi_suat_nam": float(w.iloc[-1] ** (1 / nam) - 1), "bien_dong_nam": float(ret.std(ddof=1) * math.sqrt(phien_nam)),
            "max_drawdown": float(dd.min()), "tai_san_cuoi": float(w.iloc[-1]),
            "calmar": float(ex.mean() * phien_nam / abs(dd.min())) if dd.min() < 0 else float("nan")}


# ------------------------------------------------------------------------------------------------------ B2: Ledoit–Wolf
def _f(v):
    a, b, c, d = v
    return a / math.sqrt(c - a * a) - b / math.sqrt(d - b * b)


def _grad(v):
    a, b, c, d = v
    return np.array([c / (c - a * a) ** 1.5, -d / (d - b * b) ** 1.5, -0.5 * a / (c - a * a) ** 1.5,
                     0.5 * b / (d - b * b) ** 1.5])


def _y(ri, rn):
    Y = np.column_stack([ri, rn, ri ** 2, rn ** 2])
    v = Y.mean(0)
    return Y - v, v


def psi_hac(Y, w):
    """Ψ̂ của trung bình các cột Y (đã trừ trung bình): VAR(1) làm trắng, Bartlett, bước trễ Newey–West (1994) với trọng số
    w, tô màu lại, hiệu chỉnh T/(T − 4) (Ledoit & Wolf 2008, tr. 852)."""
    T, p = Y.shape
    A = np.linalg.lstsq(Y[:-1], Y[1:], rcond=None)[0].T
    E = Y[1:] - Y[:-1] @ A.T
    n = int(math.floor(4 * (T / 100) ** (2 / 9)))
    Te = len(E)
    G = [E[j:].T @ E[:Te - j] / Te for j in range(n + 1)]
    sig = np.array([w @ Gj @ w for Gj in G])
    s1 = 2 * np.sum(np.arange(1, n + 1) * sig[1:])
    s0 = sig[0] + 2 * np.sum(sig[1:])
    m = int(math.floor(1.1447 * ((s1 / s0) ** 2) ** (1 / 3) * T ** (1 / 3))) if s0 > 0 else 0
    S = E.T @ E / Te
    for j in range(1, min(m, Te - 1) + 1):
        Gj = E[j:].T @ E[:Te - j] / Te
        S += (1 - j / (m + 1)) * (Gj + Gj.T)
    B = np.linalg.inv(np.eye(p) - A)
    return B @ S @ B.T * T / (T - 4)


def se_delta(ri, rn):
    Y, v = _y(ri, rn)
    g = _grad(v)
    return math.sqrt(max(g @ psi_hac(Y, g) @ g, 0.0) / len(ri)), _f(v)


def _bopt_cb(x):
    """b̂_opt,CB của Politis & White (2004, tr. 58–60): flat-top lag-window, M = 2m̂ (tr. 59, chú thích c: c = 2,
    K_N = max(5, √log10 N))."""
    x = np.asarray(x, float)
    N = len(x)
    xc = x - x.mean()
    R0 = xc @ xc / N
    kmax = min(N - 1, int(10 * math.sqrt(N)))
    R = np.array([xc[:N - k] @ xc[k:] / N for k in range(kmax + 1)])
    rho = R / R0
    c, KN = 2.0, max(5, int(math.ceil(math.sqrt(math.log10(N)))))
    nguong = c * math.sqrt(math.log10(N) / N)
    m = kmax - KN
    for mm in range(1, kmax - KN + 1):
        if np.all(np.abs(rho[mm + 1:mm + KN + 1]) < nguong):
            m = mm
            break
    M = min(2 * m, kmax)
    k = np.arange(-M, M + 1)
    t = np.abs(k) / M if M > 0 else np.zeros_like(k, float)
    lam = np.where(t <= 0.5, 1.0, np.where(t <= 1, 2 * (1 - t), 0.0))
    Rk = R[np.abs(k)]
    G = np.sum(lam * np.abs(k) * Rk)
    g0 = np.sum(lam * Rk)
    D = 4 / 3 * g0 ** 2
    if D <= 0 or G == 0:
        return 1
    return max(1, int(round((2 * G * G / D) ** (1 / 3) * N ** (1 / 3))))


def do_dai_khoi(ri, rn):
    return max(_bopt_cb(s) for s in (ri, rn, ri ** 2, rn ** 2))


def lw_bootstrap(ri, rn, b, M=M_BOOT, seed=SEED):
    """p-value hai phía của H0: Δ = 0 bằng studentized circular block bootstrap (Ledoit & Wolf 2008, tr. 853–855)."""
    ri, rn = np.asarray(ri, float), np.asarray(rn, float)
    T = len(ri)
    se, D = se_delta(ri, rn)
    if se <= 0 or abs(D) < 1e-15:                       # hai chuỗi cùng Sharpe: không có bằng chứng khác biệt
        return 1.0, D, se
    d = abs(D) / se
    rng = np.random.default_rng(seed)
    l = T // b
    n_khoi = int(math.ceil(T / b))
    dem = 0
    for _ in range(M):
        st = rng.integers(0, T, n_khoi)
        idx = (st[:, None] + np.arange(b)[None, :]).ravel() % T
        idx = idx[:T]
        Yb, vb = _y(ri[idx], rn[idx])
        Db = _f(vb)
        zeta = Yb[:l * b].reshape(l, b, 4).sum(1) / math.sqrt(b)
        Psi = zeta.T @ zeta / l
        gb = _grad(vb)
        seb = math.sqrt(max(gb @ Psi @ gb, 0.0) / T)
        dem += (abs(Db - D) / seb >= d) if seb > 0 else 1
    return (dem + 1) / (M + 1), D, se


def kiem_dinh_h3(EX, pn, b_co_dinh=None):
    rows = []
    for ten, (i, n) in SO_SANH.items():
        ri, rn = EX[i].to_numpy(), EX[n].to_numpy()
        b = b_co_dinh or do_dai_khoi(ri, rn)
        pC, D, se = lw_bootstrap(ri, rn, b)
        pA = float(2 * stats.norm.sf(abs(D) / se))
        rows.append({"so_sanh": ten, "chien_luoc": i, "moc": n, "delta_sharpe_ngay": D,
                     "delta_sharpe_nam": D * math.sqrt(pn), "se_hac": se, "khoi_b": b,
                     "p_C": pC, "p_A": pA, "dat_005": bool(D > 0 and pC < 0.05 and pA < 0.05)})
    K = pd.DataFrame(rows)
    K["dat_holm"] = False
    for j, (ix, r) in enumerate(K.sort_values("p_C").iterrows()):
        thr = 0.05 / (len(K) - j)
        if r["delta_sharpe_ngay"] > 0 and r["p_C"] <= thr and r["p_A"] <= thr:
            K.loc[ix, "dat_holm"] = True
        else:
            break
    return K, bool(K["dat_005"].all())


# ------------------------------------------------------------------------------------------------------ B3: DSR
def dsr(sr, T, g3, g4, var_sr, N):
    """Deflated Sharpe Ratio (Bailey & López de Prado 2014, tr. 98, pt. 2); sr, var_sr không năm hóa; g4 là kurtosis."""
    em = 0.5772156649
    sr0 = math.sqrt(var_sr) * ((1 - em) * stats.norm.ppf(1 - 1 / N) + em * stats.norm.ppf(1 - 1 / (N * math.e)))
    z = (sr - sr0) * math.sqrt(T - 1) / math.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(z)), sr0


def bang_dsr(EX, ten_ds):
    X = EX[list(ten_ds)]
    sr = X.mean() / X.std(ddof=1)
    C = X.corr().to_numpy()
    Mn = len(ten_ds)
    rho = (C.sum() - Mn) / (Mn * (Mn - 1))
    N = rho + (1 - rho) * Mn
    rows = []
    for c in ten_ds:
        x = X[c]
        d, sr0 = dsr(sr[c], len(x), float(stats.skew(x)), float(stats.kurtosis(x, fisher=False)), float(sr.var(ddof=1)), N)
        rows.append({"chien_luoc": c, "sharpe_ngay": float(sr[c]), "sr0_ngay": sr0, "dsr": d})
    return pd.DataFrame(rows), {"M": Mn, "rho": float(rho), "N_hat": float(N), "var_sr": float(sr.var(ddof=1))}


# ------------------------------------------------------------------------------------------------------ chạy
def tin_hieu(proc, idx):
    R = e.run(proc, kiem_sha=False)["S"].reindex(idx)
    close = pd.read_csv(proc / "d1_vnindex.csv", parse_dates=["date"]).set_index("date")["close"]
    ma200 = (close < close.rolling(200).mean()).astype(int).reindex(idx)
    S = {c: R[c] for c in CHIEN_LUOC if c in R.columns}
    S["ma200"] = ma200
    S["buy_hold"] = pd.Series(0, index=idx)
    return pd.DataFrame(S)[list(CHIEN_LUOC)]


def backtest(S, R, rf, phi=PHI):
    out, n_lenh = {}, {}
    for c in S.columns:
        ret, k = loi_suat_chien_luoc(vi_the(S[c].to_numpy()), R, rf, phi=phi, thue=THUE)
        out[c], n_lenh[c] = ret, k
    return pd.DataFrame(out), n_lenh


def run(proc, kiem_sha=True):
    proc = Path(proc)
    if kiem_sha:
        loi = e.kiem_tra_sha(proc, GOC)
        if loi:
            import r1_chay_oos as r1
            r1.dung_neu_loi(loi)
    v = pd.read_csv(proc / "d1_vnindex.csv", parse_dates=["date"]).set_index("date")["close"]
    rf_all = pd.read_csv(proc / "d2_rf.csv", parse_dates=["date"]).set_index("date")["rf"]
    idx = v.loc[e.OOS_TU:e.OOS_DEN].index
    R = v.pct_change().reindex(idx)
    rf = rf_all.reindex(idx)
    if R.isna().any() or rf.isna().any():
        raise ValueError("thiếu lợi suất hoặc rf trong OOS")
    pn = len(idx) / 10.0
    S = tin_hieu(proc, idx)
    RET, n_lenh = backtest(S, R, rf)
    EX = RET.sub(rf.reindex(RET.index), axis=0)
    B7 = pd.DataFrame({c: {**chi_so(RET[c], rf, pn), "so_lenh": n_lenh[c]} for c in RET.columns}).T
    K, h3 = kiem_dinh_h3(EX, pn)
    D_all, info_all = bang_dsr(EX, CHIEN_LUOC)
    D_rq3, info_rq3 = bang_dsr(EX, RQ3)
    nhay = []
    for phi in PHI_NHAY:
        RETp, _ = backtest(S, R, rf, phi=phi)
        for c in RETp.columns:
            nhay.append({"phi_moi_chieu": phi, "rf": "thuc", "chien_luoc": c, **chi_so(RETp[c], rf, pn)})
    RET0, _ = backtest(S, R, pd.Series(0.0, index=idx))
    for c in RET0.columns:
        nhay.append({"phi_moi_chieu": PHI, "rf": "bang_0", "chien_luoc": c,
                     **chi_so(RET0[c], pd.Series(0.0, index=idx), pn)})
    return {"S": S, "RET": RET, "EX": EX, "B7": B7, "K": K, "H3": h3, "DSR": D_all, "DSR_info": info_all,
            "DSR_rq3": D_rq3, "DSR_rq3_info": info_rq3, "NHAY": pd.DataFrame(nhay), "pn": pn}


def ve_hinh3(RET):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    HINH.mkdir(exist_ok=True)
    mau = {"A_logistic": "#257de0", "buy_hold": "#191919", "ma": "#f2a600", "vol": "#ee7fac", "jump": "#00b894",
           "lt_online": "#9c9c9c"}
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [2.3, 1], "hspace": .08})
    for c, m in mau.items():
        w = (1 + RET[c]).cumprod()
        lw = 2.2 if c in ("A_logistic", "buy_hold") else 1.3
        ax[0].plot(w.index, w, color=m, lw=lw, label=TEN[c])
        ax[0].annotate(f"{w.iloc[-1]:.2f}", (w.index[-1], w.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                       fontsize=8, color=m, va="center")
        if c in ("A_logistic", "buy_hold"):
            ax[1].plot(w.index, w / w.cummax() - 1, color=m, lw=1.4)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("Giá trị tài sản (1 = đầu 2016, log)")
    ax[0].legend(frameon=False, fontsize=8.5, ncol=2, loc="upper left")
    ax[0].set_title("Hình 3 – Giá trị tài sản sau phí, OOS 2016–2025 (tín hiệu t, giao dịch đóng cửa t+1)", loc="left", fontsize=11)
    ax[1].set_ylabel("Drawdown\n(A và buy-and-hold)")
    ax[1].xaxis.set_major_locator(mdates.YearLocator())
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    p = HINH / "b1_gia_tri_tai_san.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def main(argv=None):
    argparse.ArgumentParser().parse_args(argv)
    import r1_chay_oos as r1
    t0 = time.time()
    X = run(PROC)
    f = {k: PROC / v for k, v in (("b7", "b1_bang7.csv"), ("ret", "b1_loi_suat.csv"), ("k", "b2_h3.csv"),
                                    ("dsr", "b3_dsr.csv"), ("nh", "b3_do_nhay.csv"), ("l", "b1_b3_kiem_dinh.txt"))}
    X["B7"].to_csv(f["b7"])
    X["RET"].to_csv(f["ret"])
    X["K"].to_csv(f["k"], index=False)
    pd.concat([X["DSR"].assign(tap="tat_ca"), X["DSR_rq3"].assign(tap="rq3")]).to_csv(f["dsr"], index=False)
    X["NHAY"].to_csv(f["nh"], index=False)
    hinh = ve_hinh3(X["RET"])
    K = X["K"]
    L = [f"B1–B3 | {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | {platform.platform()}",
         f"OOS {X['RET'].index[0].date()} → {X['RET'].index[-1].date()} | phí {PHI:.2%}/chiều + thuế bán {THUE:.1%} | "
         f"phiên/năm {X['pn']:.1f} | bootstrap M = {M_BOOT}, seed {SEED}", "",
         "B1 – Bảng 7 (sau phí):", X["B7"].astype(float).round(3).to_string(), "",
         "B2 – RQ3 (Δ = Sharpe chiến lược − Sharpe mốc; p hai phía):"]
    for _, r in K.iterrows():
        L.append(f"  {r['so_sanh']}: Δ năm hóa {r['delta_sharpe_nam']:+.3f} | khối b = {r['khoi_b']} | p_C = {r['p_C']:.4f} | "
                 f"p_A = {r['p_A']:.4f} | đạt ở 0,05: {'có' if r['dat_005'] else 'không'} | đạt sau Holm: "
                 f"{'có' if r['dat_holm'] else 'không'} | trả lời: {'CÓ' if r['dat_holm'] else 'CHƯA ĐỦ BẰNG CHỨNG'}")
    L += [f"  TRẢ LỜI RQ3 (quy tắc giao): {'CÓ' if X['H3'] else 'CHƯA ĐỦ BẰNG CHỨNG'}", "",
          f"B3 – DSR (tất cả: M = {X['DSR_info']['M']}, ρ̂ = {X['DSR_info']['rho']:.3f}, N̂ = {X['DSR_info']['N_hat']:.2f}; "
          f"chỉ RQ3: M = {X['DSR_rq3_info']['M']}, N̂ = {X['DSR_rq3_info']['N_hat']:.2f}):",
          X["DSR"].round(4).to_string(index=False), "", "Chỉ RQ3:", X["DSR_rq3"].round(4).to_string(index=False), "",
          "Độ nhạy phí và rf: b3_do_nhay.csv", f"Hình: {hinh.relative_to(GOC)}",
          f"Thời gian chạy: {time.time() - t0:.1f} giây"]
    f["l"].write_text("\n".join(L) + "\n", encoding="utf-8")
    r1.ghi_nhat_ky("b1_b3_backtest.py", "backtest", {"phi": PHI, "thue": THUE, "chien_luoc": CHIEN_LUOC,
                                                      "M_boot": M_BOOT, "phi_nhay": PHI_NHAY}, SEED,
                   [f["ret"], f["b7"], f["k"], f["dsr"]],
                   ghi_chu_them=f"{len(CHIEN_LUOC)} chiến lược có Sharpe ở phí chính (Q014)",
                   dau_vao=[PROC / "t1_tin_hieu.csv", PROC / "m1_tin_hieu.csv", PROC / "d1_vnindex.csv", PROC / "d2_rf.csv"])
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
