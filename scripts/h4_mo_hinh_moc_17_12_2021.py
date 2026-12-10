"""H4 – Hậu kiểm mô tả sau OOS: mô hình tại mốc ước lượng lại 17/12/2021, mốc dùng cho đầu đợt Bear 2022
(bổ sung 10/12/2026).

Mọi phân tích ở đây được làm SAU khi đã xem kết quả OOS. Chúng không đổi thiết kế, không đổi tham số, không đổi câu trả lời
của RQ nào, và không cộng vào số thử nghiệm M của DSR (không sinh chuỗi lợi suất chiến lược).

  H4a. Jump Model fit trên cửa sổ từ 2006 (chính) và từ 2009 (như H1c) tại mốc 17/12/2021: phiên huấn luyện theo nhãn,
       tâm cụm (đơn vị gốc của feature) và vị trí các phiên 07/01–15/04/2022 trong không gian DD – Sortino (halflife 20).
  H4b. Hồi quy logistic L1 phiên bản A tại cùng mốc (bước 3 của m1_tang2.mot_moc): mỗi phiên được biểu diễn bằng hai thành
       phần của log-odds, phần của ba feature giá và phần của biến vĩ mô; biên quyết định p = 0,5 và p = θ là đường thẳng.
       Kiểm tra tái lập với m1_tin_hieu.csv (≤ 1e-9).
Chạy: python scripts/h4_mo_hinh_moc_17_12_2021.py
Đầu ra: data/processed/h4_kiem_dinh.txt, hinh/hau_kiem/h4_*.png; một dòng nhat_ky_chay.csv.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
import warnings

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
MOC = pd.Timestamp("2021-12-17")
DUNG_SAI = 1e-9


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


so2 = lambda x: f"{x:.2f}".replace(".", ",").replace("-", "−")  # noqa: E731
BULL, BEAR = "#8fb8e8", "#f47230"


def hinh_khong_gian(o):
    plt = _plt()
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
    X22 = o["X2022"]
    for ax, b, td in zip(axs, ("2006", "2009"), ("(a) Mẫu huấn luyện từ 2006 (chính)", "(b) Mẫu huấn luyện từ 2009 (như H1c)")):
        d = o[b]
        X, s, th = d["X"], d["s"], d["theta"]
        for lab, mau, ten in ((0, BULL, "Phiên gán Bull"), (1, BEAR, "Phiên gán Bear")):
            mk = s == lab
            ax.scatter(X[mk, 0] * 100, X[mk, 1], s=3, color=mau, alpha=0.35, lw=0, label=ten, rasterized=True)
        ax.plot(X22[:, 0] * 100, X22[:, 1], color="#191919", lw=0.7, alpha=0.7)
        ax.scatter(X22[:, 0] * 100, X22[:, 1], s=9, color="#191919", zorder=4, label="07/01–15/04/2022")
        for kk, mau, ten in ((0, "#1f5fae", "Tâm Bull"), (1, "#b4531c", "Tâm Bear")):
            ax.scatter(th[kk, 0] * 100, th[kk, 1], s=170, marker="X", color=mau, edgecolor="white", lw=1.2, zorder=5,
                       label=ten)
        ax.set_title(f"{td}\nσ của trạng thái Bear trên mẫu huấn luyện: {so2(d['sd_bear'])}%/ngày", loc="left",
                     fontsize=8.8, color="#191919", weight="bold")
        ax.set_xlabel("DD (halflife 10), %/ngày")
        ax.xaxis.set_major_formatter(_vn(1))
        ax.yaxis.set_major_formatter(_vn(1))
    xmax = max(o[b]["X"][:, 0].max() for b in ("2006", "2009")) * 100
    ymin = min(o[b]["X"][:, 1].min() for b in ("2006", "2009"))
    ymax = max(o[b]["X"][:, 1].max() for b in ("2006", "2009"))
    axs[0].set_xlim(0, xmax * 1.05)
    axs[0].set_ylim(ymin - 0.07, ymax + 0.08)
    axs[0].set_ylabel("Sortino (halflife 20)")
    axs[1].legend(loc="upper right", fontsize=7.6)
    fig.text(0.5, -0.04, f"Mốc ước lượng lại {MOC:%d/%m/%Y}, λ = 5/3. Hình chiếu hai trong ba feature; khoảng cách trong "
             "(2.8) tính trên cả ba feature đã chuẩn hóa.", ha="center", fontsize=7.3, color="#666666", style="italic")
    p = RA / "h4_khong_gian_feature_jump.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def hinh_bien(o):
    plt = _plt()
    L = o["logit"]
    b0, th = L["b0"], L["theta"]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for lab, mau, ten in ((0, BULL, "Phiên huấn luyện, nhãn Bull"), (1, BEAR, "Phiên huấn luyện, nhãn Bear")):
        mk = L["yT"] == lab
        ax.scatter(L["eg_T"][mk], L["ev_T"][mk], s=3, color=mau, alpha=0.35, lw=0, label=ten, rasterized=True)
    yy = np.array([-2.2, 2.2])
    for p_, ls, ten in ((0.5, ":", "p = 0,5"), (th, "--", f"p = θ = {th:.2f}".replace(".", ","))):
        ax.plot(np.log(p_ / (1 - p_)) - b0 - yy, yy, color="#191919", lw=1.1, ls=ls, label=f"Biên {ten}")
    io, eg, ev = L["idxO"], L["eg_O"], L["ev_O"]
    ax.plot(eg, ev, color="#191919", lw=0.7, alpha=0.6)
    ax.scatter(eg, ev, s=14, color="#191919", zorder=4, label=f"Phiên OOS của mốc ({io[0]:%d/%m/%Y}–{io[-1]:%d/%m/%Y})")
    for i, d in enumerate(io):
        if d in (pd.Timestamp("2022-01-17"), pd.Timestamp("2022-01-18")):
            ax.annotate(f"{d:%d/%m}: p = {so2(L['p_O'][i])}, p̃ = {so2(L['pt_O'][i])}", (eg[i], ev[i]),
                        xytext=(12, 14 if d.day == 18 else -16), textcoords="offset points", fontsize=7.4,
                        color="#191919", bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.9),
                        arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6))
    ax.set_xlim(-22, 14)
    ax.set_ylim(-2.2, 2.2)
    ax.set_xlabel("Đóng góp của ba feature giá vào log-odds")
    ax.set_ylabel("Đóng góp của biến vĩ mô")
    ax.xaxis.set_major_formatter(_vn())
    ax.yaxis.set_major_formatter(_vn(1))
    ax.text(-21.5, 2.0, "Bull", fontsize=9, color="#1f5fae", weight="bold", va="top")
    ax.text(13.5, 2.0, "Bear", fontsize=9, color="#b4531c", weight="bold", va="top", ha="right")
    ax.legend(loc="lower right", fontsize=7.5)
    fig.text(0.5, -0.03, f"Phiên bản A, mốc {MOC:%d/%m/%Y}. Biên quyết định là đường thẳng: phần giá + phần vĩ mô + β0 = "
             f"logit(p), với β0 = {so2(b0)}. Tín hiệu thực tế so p̃ (đã làm mượt) với θ.", ha="center", fontsize=7.3,
             color="#666666", style="italic")
    p = RA / "h4_bien_quyet_dinh_logistic.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    t0 = time.time()
    lam = json.loads((PROC / "s4_chon_cau_hinh.json").read_text(encoding="utf-8"))["lambda"]["chon"]
    C = json.loads((PROC / "m1_chon.json").read_text(encoding="utf-8"))["M2"]["A"]["C"]
    M._init(PROC)
    ctx = M._CTX
    r, F, Xc = ctx["r"], ctx["F"], ctx["X"]
    dates = r.index
    y = r.to_numpy(float)
    taus = t1.refit_points(dates, t1.FIRST_TAU)
    ends = taus[1:] + [len(dates) - 1]
    k = [i for i, t in enumerate(taus) if dates[t] == MOC][0]
    tau, end = taus[k], ends[k]
    o = {}
    Xj = m.jump_features(y / 100.0)
    for b in ("2006-01-01", "2009-01-01"):
        a = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(b))))
        jf = m.fit_jump(Xj[a:tau + 1], y[a:tau + 1], lam, n_init=10, seed=t1.SEED + 7 * k)
        o[b[:4]] = {"X": Xj[a:tau + 1], "s": jf.states_train, "theta": jf.theta * jf.sd + jf.mu,
                    "sd_bear": float(y[a:tau + 1][jf.states_train == 1].std())}
    w = (dates >= "2022-01-07") & (dates <= "2022-04-15")
    o["X2022"] = Xj[w]
    start, cols_all, _, _ = M.PHIEN_BAN["A"]
    a = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(start))))
    iT = M.chi_so_huan_luyen(dates, a, tau + 1, "A")
    idxT = dates[iT]
    yT = m.fit_jump(Xc[iT], y[iT], lam, n_init=10, seed=M.SEED + 13 * k).states_train
    keepT, _ = M.loc_vi_mo(F, idxT, yT)
    colsT = [c for c in cols_all if c not in M.VI_MO or c in keepT]
    stT, _ = M.zscore_fit(F, idxT, colsT, tau_idx=idxT, breadth_rule="tau")
    idxO = dates[tau + 1:end + 1]
    XT, XO = M.zscore_apply(F, idxT, colsT, stT), M.zscore_apply(F, idxO, colsT, stT)
    clf = M.make_clf("logistic", C, M.SEED + k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(XT, yT)
    b, gia = clf.coef_[0], np.array([c in M.GIA for c in colsT])
    S = pd.read_csv(PROC / "m1_tin_hieu.csv", index_col=0, parse_dates=True)
    pO = clf.predict_proba(XO)[:, 1]
    lech = float(np.abs(S.loc[idxO, "A_logistic_prob_tho"].to_numpy() - pO).max())
    if lech > DUNG_SAI:
        r1.dung_neu_loi([f"không tái lập được xác suất OOS của A tại mốc {MOC.date()}: sai lệch {lech:.1e}"])
    o["logit"] = {"b0": float(clf.intercept_[0]), "yT": yT, "eg_T": XT[:, gia] @ b[gia], "ev_T": XT[:, ~gia] @ b[~gia],
                  "eg_O": XO[:, gia] @ b[gia], "ev_O": XO[:, ~gia] @ b[~gia], "idxO": idxO, "p_O": pO,
                  "theta": float(S.loc[idxO, "A_logistic_nguong"].iloc[0]), "pt_O": S.loc[idxO, "A_logistic_prob"].to_numpy()}
    RA.mkdir(parents=True, exist_ok=True)
    hinh = [hinh_khong_gian(o), hinh_bien(o)]
    L = [f"H4 – mô hình tại mốc {MOC.date()} | {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | "
         f"scikit-learn {sklearn.__version__} | {platform.platform()}",
         "Hậu kiểm mô tả sau OOS; không đổi thiết kế, không đổi câu trả lời RQ, không cộng vào M của DSR.",
         f"λ = {lam:g} | C (A) = {C:g} | mốc thứ {k}, phiên OOS {idxO[0].date()} → {idxO[-1].date()}", "",
         f"Tái lập xác suất OOS của A: sai lệch {lech:.1e}", ""]
    for bd in ("2006", "2009"):
        th = o[bd]["theta"]
        L.append(f"Jump Model mẫu từ {bd}: σ trạng thái Bear {o[bd]['sd_bear']:.2f}%/ngày | tâm Bull DD {th[0, 0] * 100:.2f}, "
                 f"Sortino20 {th[0, 1]:+.3f} | tâm Bear DD {th[1, 0] * 100:.2f}, Sortino20 {th[1, 1]:+.3f}")
    L += ["", f"Logistic A: cột {colsT}; β0 {o['logit']['b0']:+.3f}; θ của mốc {o['logit']['theta']:.2f}",
          f"Thời gian chạy: {(time.time() - t0) / 60:.1f} phút"]
    f_l = PROC / "h4_kiem_dinh.txt"
    f_l.write_text("\n".join(L) + "\n", encoding="utf-8")
    r1.ghi_nhat_ky("h4_mo_hinh_moc_17_12_2021.py", "hau_kiem", {"lam": lam, "C_A": C, "moc": str(MOC.date()),
                                                               "bat_dau_jump": ["2006-01-01", "2009-01-01"]},
                   M.SEED, [f_l, *hinh], ghi_chu_them="Hậu kiểm mô tả sau OOS, không đổi thiết kế hay câu trả lời RQ",
                   dau_vao=[PROC / "m1_tin_hieu.csv", PROC / "m1_chon.json", PROC / "s4_chon_cau_hinh.json",
                            PROC / "f1_feature.csv"])
    print("\n".join(L))


if __name__ == "__main__":
    main()
