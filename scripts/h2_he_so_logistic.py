"""H2 – Hậu kiểm mô tả sau OOS: hệ số hồi quy logistic L1 tại 119 mốc và đường điều chuẩn C (bổ sung 10/12/2026).

Mọi phân tích ở đây được làm SAU khi đã xem kết quả OOS. Chúng không đổi thiết kế, không đổi tham số, không đổi câu trả lời
của RQ nào, và không cộng vào số thử nghiệm M của DSR (không sinh chuỗi lợi suất chiến lược).

  H2a. Chạy lại đúng bước 3 của m1_tang2.mot_moc (fit Jump Model, lọc vĩ mô, z-score và logistic L1 trên toàn bộ dữ liệu
       đến τ) cho phiên bản A, A′ và B, họ logistic, với λ của S4 và C của M2; lưu hệ số và hệ số chặn của từng mốc.
       Kiểm tra tái lập: xác suất OOS phải trùng cột *_logistic_prob_tho của m1_tin_hieu.csv (sai lệch ≤ 1e-9).
  H2b. Đường điều chuẩn: deviance kiểm định chéo theo C (± SE) của M2, đọc từ m1_chon.json, không chạy lại.
Chạy: python scripts/h2_he_so_logistic.py --jobs 8
Đầu ra: data/processed/h2_he_so_logistic.csv, data/processed/h2_kiem_dinh.txt,
        hinh/hau_kiem/h2_he_so_logistic.png, hinh/hau_kiem/h2_dieu_chuan_C.png; một dòng nhat_ky_chay.csv.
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
PHIEN_BAN = ("A", "A'", "B")
DUNG_SAI = 1e-9


def buoc3(job):
    """Bước 3 của m1_tang2.mot_moc cho họ logistic: trả (phiên bản, mốc, τ, hệ số, hệ số chặn, ngày OOS, p OOS)."""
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
    if len(np.unique(yT)) < 2:
        return pb, k, str(dates[tau].date()), {}, None, list(idxO), np.full(len(idxO), float(yT[0]))
    clf = M.make_clf("logistic", C, M.SEED + k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(XT, yT)
    pO = clf.predict_proba(XO)[:, 1] if len(XO) else np.empty(0)
    return pb, k, str(dates[tau].date()), dict(zip(colsT, clf.coef_[0].tolist())), float(clf.intercept_[0]), list(idxO), pO


# ------------------------------------------------------------------------------------------------------ hình
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": ["Inter", "DejaVu Sans"], "font.size": 8.5, "savefig.dpi": 220,
                         "hatch.color": "#c4c4c4", "hatch.linewidth": 0.6, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#666666", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.labelcolor": "#191919", "legend.frameon": False})
    return plt


TEN = {"dd10": "DD (halflife 10)", "sortino20": "Sortino (halflife 20)", "sortino60": "Sortino (halflife 60)",
       "vm1_dgs2_d": "DGS2 (sai phân)", "vm2_slope": "T10Y2Y (mức)", "vm3_slope_d": "T10Y2Y (sai phân)",
       "vm4_vix_dl": "VIX (log sai phân)", "vm5_vn1y_d": "VN1Y (sai phân)", "vm6_usdvnd_dl": "USD/VND (log sai phân)",
       "vm7_hsi_dl": "Hang Seng (log sai phân)", **{f"br_F{i}": f"Breadth F{i}" for i in range(1, 8)}}


def hinh_he_so(D):
    plt = _plt()
    from matplotlib.colors import TwoSlopeNorm
    from matplotlib.patches import Rectangle
    cmap, norm = plt.get_cmap("RdBu_r"), TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    cot = [("A", "Phiên bản A (detector chính)", M.GIA + M.VI_MO),
           ("B", "Phiên bản B (thêm breadth)", M.GIA + M.VI_MO + M.BREADTH)]
    fig, axes = plt.subplots(2, 1, figsize=(11, 8.2), gridspec_kw={"height_ratios": [10, 17], "hspace": 0.32})
    for ax, (pb, td, feats) in zip(axes, cot):
        g = D[D.phien_ban == pb].sort_values("moc")
        n = len(g)
        for i, f in enumerate(feats):
            v = g[f"b_{f}"].to_numpy(float) if f"b_{f}" in g else np.full(n, np.nan)
            for j in range(n):
                if np.isnan(v[j]):
                    ax.add_patch(Rectangle((j, i), 1, 1, fc="#f2f2f2", ec="#c4c4c4", hatch="////", lw=0))
                else:
                    ax.add_patch(Rectangle((j, i), 1, 1, ec="none",
                                           fc="white" if v[j] == 0 else cmap(norm(np.clip(v[j], -1, 1)))))
            nz = int(np.sum(np.where(np.isnan(v), 0, v != 0)))
            ax.text(n + 1.5, i + 0.5, f"{nz}/{n}", va="center", ha="left", fontsize=7.4, color="#191919")
        for yv in (3, 10):
            if yv < len(feats):
                ax.axhline(yv, color="white", lw=2.2)
        ax.set_xlim(0, n)
        ax.set_ylim(len(feats), 0)
        ax.set_yticks(np.arange(len(feats)) + 0.5, [TEN[f] for f in feats], fontsize=7.6)
        nam = pd.DatetimeIndex(pd.to_datetime(g.tau)).year
        xt = [j for j in range(1, n) if nam[j] != nam[j - 1]]
        ax.set_xticks([x + 0.5 for x in xt], [str(nam[x]) for x in xt], fontsize=7.6)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(td, loc="left", fontsize=9.2, weight="bold", color="#191919", pad=6)
        ax.text(n + 1.5, -0.6, "Số mốc\nkhác 0", fontsize=7.2, color="#666666", ha="left", va="bottom")
    cax = fig.add_axes([0.30, 0.015, 0.40, 0.014])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks([-1, -0.5, 0, 0.5, 1])
    cb.ax.set_xticklabels(["≤ −1", "−0,5", "0", "0,5", "≥ 1"], fontsize=7.4)
    cb.outline.set_visible(False)
    fig.text(0.5, 0.045, "Hệ số β (feature đã chuẩn hóa; dương: tăng xác suất Bear)", ha="center", fontsize=7.8)
    gia = D[[f"b_{c}" for c in M.GIA]].abs()
    so = lambda x: f"{x:.1f}".replace(".", ",")  # noqa: E731
    fig.text(0.5, -0.025, "Ô trắng: hệ số bị phạt L1 đưa về 0. Ô gạch xám: biến không qua bộ lọc |t_HAC| ≥ 1,96 nên không "
             "vào mô hình. Màu bị cắt ở ±1; trị tuyệt đối hệ số của ba feature giá nằm trong khoảng "
             f"{so(gia.min().min())}–{so(gia.max().max())}.", ha="center", va="top", fontsize=7.2, color="#666666",
             style="italic")
    p = RA / "h2_he_so_logistic.png"
    fig.savefig(p, bbox_inches="tight")
    plt.close(fig)
    return p


def hinh_dieu_chuan(CH):
    plt = _plt()
    from matplotlib.ticker import FuncFormatter
    pbs = [p for p in ("A", "A'", "B", "A0", "A_bo08") if p in CH]
    fig, axs = plt.subplots(1, len(pbs), figsize=(11, 2.9), sharey=True)
    for a, pb in zip(np.atleast_1d(axs), pbs):
        d = CH[pb]
        Cg, dev, se = (np.array(d[k]) for k in ("luoi_C", "deviance", "se"))
        a.fill_between(Cg, dev - se, dev + se, color="#cfe2f8", lw=0)
        a.plot(Cg, dev, color="#257de0", lw=1.3, marker="o", ms=3)
        ib = int(np.argmin(dev))
        a.axhline(dev[ib] + se[ib], color="#666666", lw=0.7, ls=":")
        gan = lambda c: int(np.argmin(np.abs(np.log(Cg) - np.log(c))))  # noqa: E731
        a.plot(d["C_best"], dev[gan(d["C_best"])], "o", ms=6, mfc="white", mec="#191919", mew=1.2)
        a.plot(d["C"], dev[gan(d["C"])], "*", ms=11, color="#f2a600", mec="#191919", mew=0.5)
        a.set_xscale("log")
        a.set_title(f"Phiên bản {pb.replace(chr(39), '′')}", fontsize=8.8, weight="bold", color="#191919", loc="left")
        a.set_xticks([1e-3, 1e-2, 1e-1, 1, 10, 100], ["0,001", "0,01", "0,1", "1", "10", "100"], fontsize=7.2)
        a.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
        a.set_xlabel("C = 1/λ_L1", fontsize=7.8)
    np.atleast_1d(axs)[0].set_ylabel("Deviance kiểm định chéo")
    fig.text(0.5, -0.12, "Vùng xanh: ± 1 sai số chuẩn; đường chấm: mức deviance nhỏ nhất + 1 SE; vòng tròn: C có deviance "
             "nhỏ nhất; sao: C được chọn theo quy tắc 1-SE (dữ liệu đến 31/12/2015).", ha="center", fontsize=7.3,
             color="#666666", style="italic")
    p = RA / "h2_dieu_chuan_C.png"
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
    CH = json.loads((PROC / "m1_chon.json").read_text(encoding="utf-8"))["M2"]
    M._init(PROC)
    dates = M._CTX["r"].index
    taus = t1.refit_points(dates, t1.FIRST_TAU)
    ends = taus[1:] + [len(dates) - 1]
    jobs = [(k, tau, end, pb, lam, CH[pb]["C"]) for k, (tau, end) in enumerate(zip(taus, ends)) for pb in PHIEN_BAN]
    with Pool(args.jobs, initializer=M._init, initargs=(PROC,)) as pool:
        res = pool.map(buoc3, jobs) if args.jobs > 1 else [buoc3(j) for j in jobs]
    S = pd.read_csv(PROC / "m1_tin_hieu.csv", index_col=0, parse_dates=True)
    rows, lech = [], {}
    for pb, k, tau, coef, b0, dO, pO in res:
        if len(dO):
            ref = S.loc[dO, f"{pb}_logistic_prob_tho"].to_numpy(float)
            lech[pb] = max(lech.get(pb, 0.0), float(np.nanmax(np.abs(ref - pO))))
        rows.append({"phien_ban": pb, "moc": k, "tau": tau, "b0": b0, **{f"b_{c}": v for c, v in coef.items()}})
    if max(lech.values()) > DUNG_SAI:
        r1.dung_neu_loi([f"không tái lập được xác suất OOS của m1_tin_hieu.csv: sai lệch {lech}"])
    D = pd.DataFrame(rows)
    f_c = PROC / "h2_he_so_logistic.csv"
    D.to_csv(f_c, index=False)
    RA.mkdir(parents=True, exist_ok=True)
    p1, p2 = hinh_he_so(D), hinh_dieu_chuan(CH)
    L = [f"H2 – hệ số logistic L1 và đường điều chuẩn C | {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | "
         f"scikit-learn {sklearn.__version__} | {platform.platform()}",
         "Hậu kiểm mô tả sau OOS; không đổi thiết kế, không đổi câu trả lời RQ, không cộng vào M của DSR.",
         f"λ = {lam:g} | C: " + ", ".join(f"{pb} {CH[pb]['C']:.4g}" for pb in PHIEN_BAN), "",
         "Tái lập xác suất OOS so với m1_tin_hieu.csv, sai lệch tuyệt đối lớn nhất: " +
         ", ".join(f"{pb} {v:.1e}" for pb, v in lech.items()), ""]
    for pb in PHIEN_BAN:
        g = D[D.phien_ban == pb]
        L.append(f"Phiên bản {pb}: số mốc có hệ số khác 0 / {len(g)} (trung vị hệ số trên các mốc có biến trong mô hình)")
        for c in [c for c in D.columns if c.startswith("b_") and c != "b0"]:
            v = g[c]
            nz = int((v.fillna(0) != 0).sum())
            if v.notna().any():
                L.append(f"  {c[2:]:<14} {nz:>3} | trung vị {v.median():+.3f}")
        L.append("")
    L.append(f"Thời gian chạy: {(time.time() - t0) / 60:.1f} phút")
    f_l = PROC / "h2_kiem_dinh.txt"
    f_l.write_text("\n".join(L) + "\n", encoding="utf-8")
    r1.ghi_nhat_ky("h2_he_so_logistic.py", "hau_kiem", {"lam": lam, "phien_ban": list(PHIEN_BAN), "ho": "logistic",
                                                       "breadth_rule": "tau"}, M.SEED, [f_c, f_l, p1, p2],
                   ghi_chu_them="Hậu kiểm mô tả sau OOS, không đổi thiết kế hay câu trả lời RQ",
                   dau_vao=[PROC / "m1_tin_hieu.csv", PROC / "m1_chon.json", PROC / "s4_chon_cau_hinh.json",
                            PROC / "f1_feature.csv"])
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
