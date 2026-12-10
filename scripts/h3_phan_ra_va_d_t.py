"""H3 – Hậu kiểm mô tả sau OOS: phân rã log-odds của tầng 2, đường bằng chứng d_t của Jump Model và xác suất – ngưỡng trên
OOS (bổ sung 10/12/2026).

Mọi phân tích ở đây được làm SAU khi đã xem kết quả OOS. Chúng không đổi thiết kế, không đổi tham số, không đổi câu trả lời
của RQ nào, và không cộng vào số thử nghiệm M của DSR (không sinh chuỗi lợi suất chiến lược).

  H3a. Phân rã log-odds của phiên bản A (logistic): với mỗi phiên OOS, đóng góp β_j·x_j(t) của từng feature theo mô hình của
       mốc đang dùng (bước 3 của m1_tang2.mot_moc) và hệ số chặn. Kiểm tra tái lập với m1_tin_hieu.csv (≤ 1e-9).
  H3b. Đường bằng chứng d_t của Jump Model trực tuyến theo (2.10), cửa sổ huấn luyện từ 2006 (chính) và từ 2009 (như H1c),
       tính đúng như mo_hinh.jump_online nhưng giữ giá trị d_t. Kiểm tra: dấu của d_t (2006) trùng cột jump của
       t1_tin_hieu.csv ở mọi phiên.
  H3c. Hình: phân rã log-odds và d_t quanh đợt Bear 2022 (01/11/2021–31/05/2022); xác suất làm mượt, ngưỡng θ và tín hiệu
       của A và B trên toàn OOS (đọc m1_tin_hieu.csv, m1_moc.csv, không chạy lại).
Chạy: python scripts/h3_phan_ra_va_d_t.py --jobs 8
Đầu ra: data/processed/h3_dong_gop_logodds_A.csv, data/processed/h3_jump_d_t.csv, data/processed/h3_kiem_dinh.txt,
        hinh/hau_kiem/h3_*.png; một dòng nhat_ky_chay.csv.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np
import pandas as pd
import sklearn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m1_tang2 as M  # noqa: E402
import mo_hinh as m  # noqa: E402
import r1_chay_oos as r1  # noqa: E402
import t1_walk_forward as t1  # noqa: E402
from mo_phong import PROC  # noqa: E402

RA = r1.GOC / "hinh" / "hau_kiem"
DUNG_SAI = 1e-9
BAT_DAU = ("2006-01-01", "2009-01-01")
W0, W1 = "2021-11-01", "2022-05-31"          # cửa sổ hình quanh đợt Bear 2022
DOT_2022 = pd.Timestamp("2022-01-07")         # phiên Bear đầu tiên theo LT (15, 15)


def logit_job(job):
    k, tau, end, pb, lam, C = job
    ctx = M._CTX
    r, F, X = ctx["r"], ctx["F"], ctx["X"]
    dates = r.index
    y = r.to_numpy(float)
    start, cols_all, co_loc, _ = M.PHIEN_BAN[pb]
    a = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(start))))
    iT = M.chi_so_huan_luyen(dates, a, tau + 1, pb)
    idxT = dates[iT]
    jfT = m.fit_jump(X[iT], y[iT], lam, n_init=10, seed=M.SEED + 13 * k)
    yT = jfT.states_train
    keepT, _ = M.loc_vi_mo(F, idxT, yT) if co_loc else ([], {})
    colsT = [c for c in cols_all if c not in M.VI_MO or c in keepT]
    stT, _ = M.zscore_fit(F, idxT, colsT, tau_idx=idxT, breadth_rule="tau")
    idxO = dates[tau + 1:end + 1]
    XT, XO = M.zscore_apply(F, idxT, colsT, stT), M.zscore_apply(F, idxO, colsT, stT)
    clf = M.make_clf("logistic", C, M.SEED + k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(XT, yT)
    out = pd.DataFrame(XO * clf.coef_[0], index=idxO, columns=colsT)
    out["chan"] = clf.intercept_[0]
    out["p"] = clf.predict_proba(XO)[:, 1] if len(XO) else []
    out["moc"] = k
    return out


def d_online(X_raw, fit, window, start):
    """Như mo_hinh.jump_online nhưng trả d_t của (2.10) thay vì 1{d_t > 0}; kèm Δℓ_t."""
    Xz = (np.asarray(X_raw, float) - fit.mu) / fit.sd
    L = m._losses(Xz, fit.theta)
    dL = L[:, 0] - L[:, 1]
    ends = np.arange(start, len(dL))
    begins = np.maximum(ends - window + 1, 0)
    D = dL[begins].copy()
    for step in range(1, window):
        pos = begins + step
        act = pos <= ends
        if not act.any():
            break
        D[act] = dL[pos[act]] + np.clip(D[act], -fit.lam, fit.lam)
    return D, dL[start:]


def jump_job(job):
    k, tau, end, bat_dau, lam = job
    r = M._CTX["r"]
    dates = r.index
    y = r.to_numpy(float)
    X = m.jump_features(y / 100.0)
    a = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(bat_dau))))
    jf = m.fit_jump(X[a:tau + 1], y[a:tau + 1], lam, n_init=10, seed=t1.SEED + 7 * k)
    D, dl = d_online(X[:end + 1], jf, window=tau - a + 1, start=tau + 1)
    return pd.DataFrame({"d": D, "dl": dl, "moc": k, "bat_dau": bat_dau[:4]}, index=dates[tau + 1:end + 1])


# ------------------------------------------------------------------------------------------------------ hình
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 8.5, "savefig.dpi": 220,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#191919",
                         "legend.frameon": False})
    return plt


def _vn(nd=None):
    from matplotlib.ticker import FuncFormatter
    return FuncFormatter(lambda v, _: (f"{v:g}" if nd is None else f"{v:.{nd}f}").replace("-", "−").replace(".", ","))


def _nghin():
    from matplotlib.ticker import FuncFormatter
    return FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "."))


class Truc:
    """Trục hoành theo số thứ tự phiên trong cửa sổ (không để trống ngày nghỉ), nhãn theo tháng."""

    def __init__(self, idx):
        self.idx = idx
        self.pos = pd.Series(np.arange(len(idx)), index=idx)

    def x(self, ser):
        return self.pos.reindex(ser.index).to_numpy()

    def p(self, d):
        return self.pos[pd.Timestamp(d)]

    def thang(self, ax):
        t = [i for i in range(len(self.idx)) if i == 0 or self.idx[i].month != self.idx[i - 1].month]
        ax.set_xticks(t, [self.idx[i].strftime("%m/%Y") for i in t])
        ax.set_xlim(-1, len(self.idx))

    def nen_bear(self, ax):
        ax.axvspan(self.p(DOT_2022) - 0.5, len(self.idx), color="#e6e6e6", lw=0, zorder=0)


def ngay_phat_hien(sig, idx):
    s = sig.reindex(idx[idx >= DOT_2022])
    d = s[s == 1].index[0]
    return d, int(idx[idx >= DOT_2022].get_loc(d))


def hinh_phan_ra(Lg, S, close, phat_hien):
    plt = _plt()
    c = close.loc[W0:W1]
    T = Truc(c.index)
    w = Lg.loc[W0:W1]
    comp = {"DD (halflife 10)": w["dd10"], "Sortino (halflife 20 và 60)": w["sortino20"] + w["sortino60"],
            "Biến vĩ mô": w[[x for x in w.columns if x in M.VI_MO]].sum(axis=1), "Hệ số chặn": w["chan"]}
    mau = {"DD (halflife 10)": "#e0524d", "Sortino (halflife 20 và 60)": "#257de0", "Biến vĩ mô": "#2e9e5b",
           "Hệ số chặn": "#9c9c9c"}
    fig, ax = plt.subplots(3, 1, figsize=(11, 7.0), sharex=True, gridspec_kw={"height_ratios": [0.8, 1.6, 1.0],
                                                                              "hspace": 0.12})
    ax[0].plot(T.x(c), c, color="#191919", lw=1.0)
    ax[0].set_ylabel("VN-Index")
    ax[0].yaxis.set_major_formatter(_nghin())
    x = T.x(w)
    pos, neg = np.zeros(len(w)), np.zeros(len(w))
    for k, v in comp.items():
        v = v.to_numpy()
        ax[1].bar(x, np.clip(v, 0, None), bottom=pos, width=0.9, color=mau[k], lw=0, label=k)
        ax[1].bar(x, np.clip(v, None, 0), bottom=neg, width=0.9, color=mau[k], lw=0)
        pos += np.clip(v, 0, None)
        neg += np.clip(v, None, 0)
    ax[1].plot(x, sum(comp.values()), color="#191919", lw=1.2, label="Tổng log-odds")
    ax[1].axhline(0, color="#666666", lw=0.7)
    ax[1].set_ylabel("Đóng góp vào log-odds")
    ax[1].yaxis.set_major_formatter(_vn())
    ax[1].legend(loc="upper left", ncol=2, fontsize=7.6)
    s = S.loc[W0:W1]
    ax[2].plot(T.x(s), s["A_logistic_prob_tho"], color="#9cc3ef", lw=0.9, label="p(t)")
    ax[2].plot(T.x(s), s["A_logistic_prob"], color="#257de0", lw=1.5, label=r"$\tilde{p}(t)$ đã làm mượt")
    ax[2].step(T.x(s), s["A_logistic_nguong"], where="post", color="#b4531c", lw=1.1, ls="--", label="Ngưỡng θ của mốc")
    ax[2].set_ylim(0, 1.02)
    ax[2].set_ylabel("Xác suất Bear")
    ax[2].yaxis.set_major_formatter(_vn(1))
    ax[2].legend(loc="upper left", ncol=3, fontsize=7.6)
    d, tre = phat_hien
    for a in ax:
        T.nen_bear(a)
        a.axvline(T.p(d), color="#257de0", lw=1.1, zorder=3)
    ax[0].text(T.p(d) + 1, c.max(), f"A phát hiện {d:%d/%m}\n(trễ {tre} phiên)", fontsize=7.4, color="#257de0", va="top")
    ax[0].text(T.p(DOT_2022) + 1, c.min(), f"Bear theo LT từ {DOT_2022:%d/%m/%Y}", fontsize=7.4, color="#666666",
               va="bottom")
    T.thang(ax[2])
    p = RA / "h3_phan_ra_logodds_A_2022.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def hinh_d_t(Jg, close, lam, phat_hien):
    plt = _plt()
    c = close.loc[W0:W1]
    T = Truc(c.index)
    j6 = Jg[Jg.bat_dau == "2006"].loc[W0:W1, "d"]
    j9 = Jg[Jg.bat_dau == "2009"].loc[W0:W1, "d"]
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.5], "hspace": 0.12})
    ax[0].plot(T.x(c), c, color="#191919", lw=1.0)
    ax[0].set_ylabel("VN-Index")
    ax[0].yaxis.set_major_formatter(_nghin())
    T.nen_bear(ax[0])
    T.nen_bear(ax[1])
    ax[1].axhspan(-lam, lam, color="#f47230", alpha=0.12, lw=0, zorder=1)
    ax[1].axhline(0, color="#666666", lw=0.8)
    ax[1].plot(T.x(j6), j6, color="#f47230", lw=1.5, label="Mẫu huấn luyện từ 2006 (chính)")
    ax[1].plot(T.x(j9), j9, color="#1f5fae", lw=1.2, ls="--", label="Mẫu huấn luyện từ 2009 (như H1c)")
    (d6, t6), (d9, t9) = phat_hien["2006"], phat_hien["2009"]
    for a in ax:
        a.axvline(T.p(d9), color="#1f5fae", lw=1.1, ls="--", zorder=3)
        a.axvline(T.p(d6), color="#f47230", lw=1.1, zorder=3)
    ax[1].set_ylabel(r"$d_t$ theo (2.10)")
    ax[1].yaxis.set_major_formatter(_vn())
    ax[1].text(1, lam + 0.25, "±λ = ±5/3", fontsize=7.6, color="#b4531c", va="bottom")
    ax[1].text(1, 0.25, "Bear khi d_t > 0", fontsize=7.6, color="#666666", va="bottom")
    ax[1].text(T.p(DOT_2022) + 22, j6.max() + 2.4, f"Nền xám: Bear theo LT từ {DOT_2022:%d/%m/%Y}", fontsize=7.4,
               color="#666666", va="top")
    ax[0].text(T.p(d9) + 1, c.min(), f"phát hiện {d9:%d/%m}\n(trễ {t9} phiên)", fontsize=7.4, color="#1f5fae",
               va="bottom")
    ax[0].text(T.p(d6) + 1, c.max(), f"phát hiện {d6:%d/%m}\n(trễ {t6} phiên)", fontsize=7.4, color="#b4531c", va="top")
    ax[1].legend(loc="lower right", fontsize=7.8)
    T.thang(ax[1])
    p = RA / "h3_jump_d_t_2022.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def hinh_xac_suat_oos(S, E, moc_B):
    plt = _plt()
    from matplotlib.lines import Line2D
    x = np.arange(len(S))
    pos = lambda d: S.index.searchsorted(pd.Timestamp(d))  # noqa: E731
    het_29 = S.index[moc_B <= 28][-1]
    fig, axs = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, gridspec_kw={"hspace": 0.18})
    for ax, pb, td in zip(axs, ("A", "B"), ("Phiên bản A (detector chính)", "Phiên bản B (thêm breadth)")):
        for _, e in E.iterrows():
            ax.axvspan(max(pos(e["ngay_bear_dau_tien"]), 0) - 0.5, pos(e["day"]) + 0.5, color="#e6e6e6", lw=0, zorder=0)
        if pb == "B":
            ax.fill_between([-0.5, pos(het_29) + 0.5], 1.07, 1.19, color="#fac775", lw=0)
            ax.text(4, 1.13, "29 mốc đầu: z-score breadth theo quy tắc thay thế (A.6)", fontsize=7.0, color="#633806",
                    va="center")
        sig = S[f"{pb}_logistic"].to_numpy()
        ax.fill_between(x, -0.13, -0.05, where=sig == 1, color="#257de0", lw=0, step="mid")
        ax.plot(x, S[f"{pb}_logistic_prob"], color="#257de0", lw=0.8)
        ax.step(x, S[f"{pb}_logistic_nguong"], where="post", color="#b4531c", lw=0.9, ls="--")
        ax.set_ylim(-0.15, 1.2)
        ax.set_yticks([0, 0.5, 1])
        ax.yaxis.set_major_formatter(_vn(1))
        ax.set_title(td, loc="left", fontsize=8.8, weight="bold", color="#191919")
        ax.set_ylabel("Xác suất Bear")
    nam = S.index.year
    t = [i for i in range(len(S)) if i == 0 or nam[i] != nam[i - 1]]
    axs[1].set_xticks(t, [str(nam[i]) for i in t])
    axs[1].set_xlim(-1, len(S))
    h = [Line2D([], [], color="#257de0", lw=1.2, label=r"$\tilde{p}(t)$ đã làm mượt"),
         Line2D([], [], color="#b4531c", lw=1.0, ls="--", label="Ngưỡng θ theo mốc"),
         plt.Rectangle((0, 0), 1, 1, color="#257de0", label="Tín hiệu Bear (dải dưới)"),
         plt.Rectangle((0, 0), 1, 1, color="#e6e6e6", label="Bear theo LT (15%, 15%)")]
    axs[0].legend(handles=h, loc="upper center", ncol=4, fontsize=7.6, bbox_to_anchor=(0.5, 1.30))
    p = RA / "h3_xac_suat_nguong_oos.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


# ------------------------------------------------------------------------------------------------------ chạy
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=8)
    args = ap.parse_args(argv)
    t0 = time.time()
    lam = json.loads((PROC / "s4_chon_cau_hinh.json").read_text(encoding="utf-8"))["lambda"]["chon"]
    C = json.loads((PROC / "m1_chon.json").read_text(encoding="utf-8"))["M2"]["A"]["C"]
    M._init(PROC)
    dates = M._CTX["r"].index
    taus = t1.refit_points(dates, t1.FIRST_TAU)
    ends = taus[1:] + [len(dates) - 1]
    jl = [(k, tau, end, "A", lam, C) for k, (tau, end) in enumerate(zip(taus, ends))]
    jj = [(k, tau, end, b, lam) for k, (tau, end) in enumerate(zip(taus, ends)) for b in BAT_DAU]
    with Pool(args.jobs, initializer=M._init, initargs=(PROC,)) as pool:
        Lg = pd.concat(pool.map(logit_job, jl)).sort_index()
        Jg = pd.concat(pool.map(jump_job, jj)).sort_index()
    S = pd.read_csv(PROC / "m1_tin_hieu.csv", index_col=0, parse_dates=True)
    T1 = pd.read_csv(PROC / "t1_tin_hieu.csv", index_col=0, parse_dates=True)
    lech = float(np.abs(S.loc[Lg.index, "A_logistic_prob_tho"].to_numpy() - Lg["p"].to_numpy()).max())
    j6 = Jg[Jg.bat_dau == "2006"]
    khop = float(((j6.d > 0).astype(int).to_numpy() == T1.loc[j6.index, "jump"].to_numpy()).mean())
    if lech > DUNG_SAI or khop < 1.0:
        r1.dung_neu_loi([f"không tái lập: lệch p {lech:.1e}, tỷ lệ khớp tín hiệu Jump Model {khop:.4f}"])
    f1, f2 = PROC / "h3_dong_gop_logodds_A.csv", PROC / "h3_jump_d_t.csv"
    Lg.to_csv(f1)
    Jg.to_csv(f2)
    idx = dates
    ph = {"A": ngay_phat_hien(S["A_logistic"], idx),
          "2006": ngay_phat_hien((j6.d > 0).astype(int), idx),
          "2009": ngay_phat_hien((Jg[Jg.bat_dau == "2009"].d > 0).astype(int), idx)}
    close = M._CTX["close"]
    E = pd.read_csv(PROC / "l1_bang_dot_bear.csv")
    E = E[(E.bo_loc == "lt15_15") & (pd.to_datetime(E["day"]) >= "2016-01-01")]
    RA.mkdir(parents=True, exist_ok=True)
    hinh = [hinh_phan_ra(Lg, S, close, ph["A"]), hinh_d_t(Jg, close, lam, ph),
            hinh_xac_suat_oos(S, E, S["B_logistic_moc"])]
    w = Lg.loc[DOT_2022:ph["A"][0] - pd.Timedelta(days=1)]
    moc = pd.read_csv(PROC / "m1_moc.csv")
    b29 = moc[(moc.phien_ban == "B") & (moc.ho == "logistic") & (moc.moc <= 28)]["nguong"].round(2).value_counts()
    L = [f"H3 – phân rã log-odds, d_t của Jump Model, xác suất – ngưỡng OOS | {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | "
         f"scikit-learn {sklearn.__version__} | {platform.platform()}",
         "Hậu kiểm mô tả sau OOS; không đổi thiết kế, không đổi câu trả lời RQ, không cộng vào M của DSR.",
         f"λ = {lam:g} | C (A) = {C:g}", "",
         f"Tái lập: lệch p của A so với m1_tin_hieu.csv {lech:.1e}; dấu d_t (2006) khớp t1_tin_hieu.csv {khop:.0%}", "",
         f"Đợt Bear LT bắt đầu {DOT_2022.date()}: A phát hiện {ph['A'][0].date()} (trễ {ph['A'][1]} phiên); Jump Model "
         f"mẫu 2006 {ph['2006'][0].date()} (trễ {ph['2006'][1]}); mẫu 2009 {ph['2009'][0].date()} (trễ {ph['2009'][1]})",
         f"Đóng góp trung bình vào log-odds của A từ {DOT_2022.date()} đến trước ngày phát hiện: "
         f"DD {w['dd10'].mean():+.2f}; Sortino 20 và 60 {(w['sortino20'] + w['sortino60']).mean():+.2f}; "
         f"vĩ mô {w[[c for c in w.columns if c in M.VI_MO]].sum(axis=1).mean():+.2f}; hệ số chặn {w['chan'].mean():+.2f}",
         "A, 10/01–15/02/2022 (p thô, p làm mượt, θ):"]
    for d, x in S.loc["2022-01-10":"2022-02-15", ["A_logistic_prob_tho", "A_logistic_prob", "A_logistic_nguong"]].iterrows():
        L.append(f"  {d.date()}  {x.iloc[0]:.3f}  {x.iloc[1]:.3f}  {x.iloc[2]:.2f}")
    L += ["", "Ngưỡng θ của B (logistic) ở 29 mốc đầu: " + ", ".join(f"{k:g}: {v} mốc" for k, v in b29.items()),
          f"Thời gian chạy: {(time.time() - t0) / 60:.1f} phút"]
    f_l = PROC / "h3_kiem_dinh.txt"
    f_l.write_text("\n".join(L) + "\n", encoding="utf-8")
    r1.ghi_nhat_ky("h3_phan_ra_va_d_t.py", "hau_kiem", {"lam": lam, "C_A": C, "bat_dau_jump": list(BAT_DAU),
                                                       "cua_so_hinh": [W0, W1], "breadth_rule": "tau"},
                   M.SEED, [f1, f2, f_l, *hinh], ghi_chu_them="Hậu kiểm mô tả sau OOS, không đổi thiết kế hay câu trả lời RQ",
                   dau_vao=[PROC / "m1_tin_hieu.csv", PROC / "t1_tin_hieu.csv", PROC / "m1_moc.csv",
                            PROC / "m1_chon.json", PROC / "s4_chon_cau_hinh.json", PROC / "f1_feature.csv",
                            PROC / "l1_bang_dot_bear.csv"])
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
