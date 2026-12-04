"""Hình chẩn đoán cho các bước trước OOS và cho cơ chế tầng 2 (bổ sung theo yêu cầu 03/12/2026).

Chỉ đọc đầu ra đã có; không chọn hay chỉnh tham số nào.
  hinh/s4_chon_tham_so.png      S4/S5: BAC gộp theo λ (Jump Model), L (MA), p (volatility) trên bộ hiệu chỉnh, ±1 SE,
                                ngưỡng 1-SE, giá trị đã chọn; đường mảnh theo từng DGP. Nguồn: s4_bang_bac.csv, s4_chon_cau_hinh.json
  hinh/s7_danh_doi_mo_phong.png Hình 2 (Proposal 8.1): đánh đổi trên mô phỏng (bộ kiểm định) theo từng DGP có regime.
                                Độ trễ trung vị gộp bằng 0 ở mọi cấu hình nên trục tung là tỷ lệ bỏ lỡ. Nguồn: s7_danh_doi.csv
  hinh/l1_nhan_huan_luyen.png   2006–2015: VN-Index, đợt Bear theo nhãn LT, volatility 20 phiên, nhãn Jump Model λ = 5/3
                                (target của tầng 2 tại mốc 31/12/2015). Jump Model fit lại bằng đúng hàm, seed như m1_tang2.
  hinh/m1_chan_doan_moc.png     Theo 119 mốc refit: tỷ lệ Bear của nhãn target, ngưỡng θ của A logistic, báo động giả/năm trên V
                                của Jump Model online (giới hạn) và của A. Nguồn: m1_moc.csv
Chạy: python scripts/hinh_chan_doan.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metric as mt  # noqa: E402
from mo_phong import PROC  # noqa: E402

GOC = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HINH = GOC / "hinh"
MAU = {"gauss_hmm": "#257de0", "t_hmm": "#f47230", "jump": "#00b894", "ma": "#f2a600", "vol": "#ee7fac"}
TEN = {"gauss_hmm": "Gaussian HMM (ngưỡng)", "t_hmm": "Student-t HMM (ngưỡng)", "jump": "Jump Model (λ)",
       "ma": "MA (L)", "vol": "Volatility (p)"}
DGP = {"ms_gauss": "MS Gaussian", "carry": "MS-AR(1)", "msgarch": "MS-GARCH"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    return plt


def hinh_s4(proc, plt):
    B = pd.read_csv(proc / "s4_bang_bac.csv")
    C = json.loads((proc / "s4_chon_cau_hinh.json").read_text(encoding="utf-8"))
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, (k, ten, logx) in zip(axs, (("jump", "Jump Model: λ", True), ("ma", "MA: L (phiên)", False),
                                        ("vol", "Volatility: phân vị p", False))):
        d = B[B["mo_hinh"] == k].sort_values("tham_so")
        for g, ten_g in DGP.items():
            ax.plot(d["tham_so"], d[f"bac_{g}"], color="#c4c4c4", lw=1)
            ax.annotate(ten_g, (d["tham_so"].iloc[-1], d[f"bac_{g}"].iloc[-1]), fontsize=7.5, color="#9c9c9c",
                        xytext=(3, 0), textcoords="offset points", va="center")
        ax.errorbar(d["tham_so"], d["bac_gop"], yerr=d["se_gop"], color="#257de0", lw=2, marker="o", ms=4, capsize=2,
                    label="BAC gộp 3 DGP ± 1 SE")
        c = C[{"jump": "lambda"}.get(k, k)]
        ax.axhline(c["nguong_1se"], color="#666666", lw=1, ls="--")
        ax.scatter([c["chon"]], [c["bac_chon"]], s=170, marker="*", color="#257de0", edgecolor="#191919", zorder=5)
        ax.set_title(ten, loc="left", fontsize=10.5)
        if logx:
            ax.set_xscale("log")
        ax.axhline(0.5, color="#e0e0e0", lw=1, zorder=0)
    axs[0].set_ylabel("Balanced accuracy (bộ hiệu chỉnh)")
    axs[0].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("S4–S5: chọn tham số trên mô phỏng (sao: giá trị chọn theo 1-SE; nét đứt: ngưỡng 1-SE; xám: từng DGP)",
                 x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    p = HINH / "s4_chon_tham_so.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def hinh_s7(proc, plt):
    D = pd.read_csv(proc / "s7_danh_doi.csv")
    D = D[np.isfinite(D["fa_nam_tb"]) & np.isfinite(D["M_gop"])]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, (g, ten_g) in zip(axs, DGP.items()):
        for k in ("gauss_hmm", "t_hmm", "jump", "ma", "vol"):
            d = D[(D["dgp"] == g) & (D["mo_hinh"] == k)].sort_values("tham_so")
            ax.plot(d["fa_nam_tb"], d["M_gop"], color=MAU[k], lw=1.8, marker="o", ms=2.8, label=TEN[k])
        r = D[(D["dgp"] == g) & (D["mo_hinh"] == "gauss_hmm") & (np.isclose(D["tham_so"], 0.5))]
        ax.scatter(r["fa_nam_tb"], r["M_gop"], s=170, marker="*", color=MAU["gauss_hmm"], edgecolor="#191919", zorder=5)
        j = D[(D["dgp"] == g) & (D["mo_hinh"] == "jump") & (np.isclose(D["tham_so"], 5 / 3, atol=1e-4))]
        ax.scatter(j["fa_nam_tb"], j["M_gop"], s=150, marker="*", color=MAU["jump"], edgecolor="#191919", zorder=5)
        ax.set_title(ten_g, loc="left", fontsize=10.5)
        ax.set_xlabel("Báo động giả mỗi năm")
    axs[0].set_ylabel("Tỷ lệ đợt bị bỏ lỡ (gộp)")
    axs[-1].legend(frameon=False, fontsize=8.5, loc="upper right")
    fig.suptitle("Hình 2 – Đánh đổi bỏ lỡ – báo động giả trên mô phỏng (bộ kiểm định, 200 chuỗi mỗi DGP). "
                 "Sao: Gaussian HMM ngưỡng 0,5 và Jump Model λ = 5/3.\nĐộ trễ trung vị gộp bằng 0 ở mọi cấu hình "
                 "(tín hiệu thường đã bật khi đợt bắt đầu), nên so sánh nằm ở bỏ lỡ và báo động giả.",
                 x=0.01, ha="left", fontsize=10.5)
    fig.tight_layout()
    p = HINH / "s7_danh_doi_mo_phong.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def hinh_l1_nhan(proc, plt):
    import matplotlib.dates as mdates
    import m1_tang2 as M
    import mo_hinh as m
    M._init(proc, "2015-12-31")
    r, close, X = M._CTX["r"], M._CTX["close"], M._CTX["X"]
    dates = r.index
    a = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp("2006-01-01"))))
    lam = json.loads((proc / "s4_chon_cau_hinh.json").read_text(encoding="utf-8"))["lambda"]["chon"]
    iT = np.arange(a, len(dates))
    lab_j = m.fit_jump(X[iT], r.to_numpy(float)[iT], lam, n_init=10, seed=M.SEED).states_train
    idx = dates[iT]
    L = pd.read_csv(proc / "l1_nhan_lt.csv", parse_dates=["date"]).set_index("date")["bear_lt15_15"].reindex(idx)
    vol = r.rolling(20).std().reindex(idx) * np.sqrt(250)
    bac = mt.balanced_accuracy(np.asarray(lab_j, int), L.to_numpy(int))
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.2), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.3, 1], "hspace": .1})
    ax[0].plot(idx, close.reindex(idx), color="#191919", lw=1)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("VN-Index (log)")
    for s, t in mt.bear_episodes(L.to_numpy(int)):
        for x_ in ax[:2]:
            x_.axvspan(idx[s], idx[t], color="#e6e6e6", lw=0, zorder=0)
    ax[1].plot(idx, vol, color="#666666", lw=1)
    ax[1].set_ylabel("Vol 20 phiên\n(% năm hóa)")
    for y, (ten, lab, c) in enumerate((("Nhãn Jump Model (target)", np.asarray(lab_j, int), "#00b894"),
                                       ("Nhãn LT (15%, 15%)", L.to_numpy(int), "#9c9c9c"))):
        for s, t in mt.bear_episodes(lab):
            ax[2].fill_between([idx[s], idx[t]], 1 - y + .15, 1 - y + .85, color=c, lw=0)
    ax[2].set_yticks([1.5, 0.5], ["Nhãn Jump Model (target)", "Nhãn LT (15%, 15%)"])
    ax[2].tick_params(axis="y", length=0)
    ax[2].set_ylim(0, 2)
    ax[2].spines["left"].set_visible(False)
    ax[2].xaxis.set_major_locator(mdates.YearLocator())
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax[0].set_title(f"2006–2015: nhãn target của tầng 2 (Jump Model, λ = 5/3) so với nhãn LT. Tỷ lệ Bear: Jump "
                    f"{np.mean(lab_j):.2f}, LT {L.mean():.2f}; BAC giữa hai nhãn {bac:.2f}", loc="left", fontsize=10.5)
    p = HINH / "l1_nhan_huan_luyen.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def hinh_m1(proc, plt):
    import matplotlib.dates as mdates
    d = pd.read_csv(proc / "m1_moc.csv")
    d = d[(d["phien_ban"] == "A") & (d["ho"] == "logistic")].copy()
    d["tau"] = pd.to_datetime(d["tau"])
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"hspace": .25})
    ax[0].plot(d["tau"], d["ty_le_bear_nhan_T"], color="#00b894", lw=1.8)
    ax[0].set_ylabel("Tỷ lệ Bear\ncủa nhãn target")
    ax[0].set_ylim(0, 1)
    ax[0].set_title("Tầng 2, phiên bản A theo 119 mốc refit: nhãn target, ngưỡng và giới hạn báo động giả trên V",
                    loc="left", fontsize=10.5)
    ax[1].step(d["tau"], d["nguong"], where="post", color="#257de0", lw=1.8)
    ax[1].set_ylabel("Ngưỡng θ\n(xác suất đã làm mượt)")
    ax[1].set_ylim(0, 1)
    ax[2].step(d["tau"], d["fa_V_jump"], where="post", color="#f47230", lw=1.8, label="Jump Model online trên V (giới hạn)")
    ax[2].step(d["tau"], d["fa_V"], where="post", color="#257de0", lw=1.4, ls="--", label="A logistic trên V tại θ")
    ax[2].set_ylabel("Báo động giả/năm\ntrên V")
    ax[2].legend(frameon=False, fontsize=8.5, loc="upper left")
    ax[2].xaxis.set_major_locator(mdates.YearLocator())
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    p = HINH / "m1_chan_doan_moc.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return p


def main():
    plt = _plt()
    HINH.mkdir(exist_ok=True)
    out = [hinh_s4(PROC, plt), hinh_s7(PROC, plt), hinh_l1_nhan(PROC, plt), hinh_m1(PROC, plt)]
    print("Hình: " + ", ".join(str(p.relative_to(GOC)) for p in out))


if __name__ == "__main__":
    main()
