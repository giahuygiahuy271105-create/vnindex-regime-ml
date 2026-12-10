"""Hình cho khóa luận (đánh số theo chương; hình phụ lục Chương 4 đánh số PL4.x, Phụ lục A đánh số PLA.x), có tô nổi bật
insight (yêu cầu 04/12/2026). Ba sơ đồ phương pháp 3.3, 3.4 và PLA.1 bổ sung 10/12/2026.

Chỉ đọc kết quả đã lưu trong data/processed (và tín hiệu OOS đã kiểm SHA-256 qua e1_e2_cham_oos.run); không ước lượng,
không chọn tham số, không ghi nhật ký chạy. Hình 4.3 fit lại Jump Model trên 2006–2015 bằng đúng hàm và seed của
m1_tang2 (như hinh_chan_doan.py). Tên hình đặt dưới hình trong Word, nên ảnh không có tiêu đề; chú thích và nguồn của
từng hình ghi ở hinh/khoa_luan/chu_thich.md. Số thập phân dùng dấu phẩy.

Chạy: python scripts/hinh_khoa_luan.py            (mọi hình)
      python scripts/hinh_khoa_luan.py --chi 4.9  (một hình; hình phụ lục: --chi PL4.1 hoặc PLA.1)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_e2_cham_oos as e  # noqa: E402
import metric as mt  # noqa: E402
from mo_phong import PROC  # noqa: E402

GOC = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RA = GOC / "hinh" / "khoa_luan"

# Màu cố định cho mọi hình (cùng một mô hình luôn một màu)
MAU = {"A_logistic": "#257de0", "jump": "#f47230", "gauss_hmm": "#00b894", "t_hmm": "#8e6bd8",
       "lt_online": "#9c9c9c", "buy_hold": "#191919", "ma": "#f2a600", "vol": "#ee7fac", "ma200": "#8c5a2b"}
TEN = {"A_logistic": "Tầng 2 (A, logistic)", "jump": "Jump Model trực tuyến", "gauss_hmm": "Gaussian HMM",
       "t_hmm": "Student-t HMM", "lt_online": "LT trực tuyến", "buy_hold": "Buy-and-hold", "ma": "MA 10",
       "vol": "Volatility", "ma200": "MA200"}
TOT, XAU, NEN, CHU, XAM = "#2e9e5b", "#e0524d", "#f3f3f3", "#191919", "#666666"
DGP = {"ms_gauss": "MS Gaussian", "carry": "MS-AR(1)", "msgarch": "MS-GARCH"}
VI_MO = {"vm1_dgs2_d": "DGS2 (sai phân)", "vm2_slope": "T10Y2Y (mức)", "vm3_slope_d": "T10Y2Y (sai phân)",
         "vm4_vix_dl": "VIX (log sai phân)", "vm5_vn1y_d": "VN1Y (sai phân)", "vm6_usdvnd_dl": "USD/VND (log sai phân)",
         "vm7_hsi_dl": "Hang Seng (log sai phân)"}
CHU_THICH: dict[str, tuple[str, str]] = {}


# ------------------------------------------------------------------------------------------------------ tiện ích
def so(x, nd=2, dau=False):
    """Số kiểu Việt Nam: dấu phẩy thập phân, dấu trừ chuẩn."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    s = f"{x:+.{nd}f}" if dau else f"{x:.{nd}f}"
    return s.replace("-", "−").replace(".", ",")


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": XAM, "xtick.color": XAM, "ytick.color": XAM, "axes.labelcolor": CHU,
                         "legend.frameon": False, "savefig.dpi": 220})
    return plt


def truc_vn(ax, truc="y", nd=None):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, p: (f"{v:g}" if nd is None else f"{v:.{nd}f}").replace("-", "−").replace(".", ","))
    (ax.yaxis if truc == "y" else ax.xaxis).set_major_formatter(f)


def truc_nam(ax):
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


def truc_log_gia(ax, ticks):
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:,.0f}".replace(",", ".")))


def luu(fig, so_hinh, ten_file, tieu_de, nguon):
    RA.mkdir(parents=True, exist_ok=True)
    p = RA / f"hinh_{so_hinh.replace('.', '_')}_{ten_file}.png"
    fig.savefig(p, bbox_inches="tight")
    CHU_THICH[so_hinh] = (tieu_de, nguon)
    import matplotlib.pyplot as plt
    plt.close(fig)
    return p


def du_lieu_oos():
    """Tín hiệu OOS (đã kiểm SHA-256), Bảng 4, Bảng 5, nhãn LT, giá đóng cửa."""
    import t1_walk_forward as t1
    R = e.run(PROC, kiem_sha=True)
    lab_full, _ = e.doc_nhan(PROC, e.NHAN_CHINH)
    _, close = t1.load_returns(PROC)
    return R, lab_full, close


# ------------------------------------------------------------------------------------------------------ Chương 2
def hinh_2_1(plt, ctx):
    """Hình 2.1 – Mô hình nghiên cứu theo khung câu hỏi nghiên cứu (Chương 2, mục 2.8). Chỉ vẽ sơ đồ, không đọc dữ liệu."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 5.0))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.0)
    ax.axis("off")

    dai = [(3.40, 1.55, "#eef4fc", "Tầng 1 – nhận diện trực tuyến không giám sát", "#1f5fae"),
           (1.80, 1.55, "#fdf1ea", "Tầng 2 – học có giám sát trên nhãn Jump Model", "#b4531c"),
           (0.30, 1.45, "#eef7f0", "Giá trị kinh tế", "#2e7d4f")]
    for y, h, fc, chu, mau in dai:
        ax.add_patch(FancyBboxPatch((0.05, y), 10.9, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec="none"))
        ax.text(0.18, y + h - 0.08, chu, fontsize=8.8, color=mau, weight="bold", va="top")

    def hop(x, y, w, h, tieu_de, dong, mau, nen="white"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=nen, ec=mau, lw=1.5))
        ax.text(x + w / 2, y + h - 0.12, tieu_de, ha="center", va="top", fontsize=8.8, weight="bold", color=CHU)
        ax.text(x + w / 2, y + h - 0.40, dong, ha="center", va="top", fontsize=7.5, color=XAM, linespacing=1.3)
        return (x, y, w, h)

    def rq(x, y, w, h, ma, cau, chi_so):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="#fff8e1",
                                    ec="#f2a600", lw=1.5))
        ax.text(x + 0.12, y + h - 0.08, ma, ha="left", va="top", fontsize=8.8, weight="bold", color=CHU)
        ax.text(x + 0.12, y + h - 0.30, cau, ha="left", va="top", fontsize=7.5, color=CHU, linespacing=1.25)
        ax.text(x + 0.12, y + 0.06, chi_so, ha="left", va="bottom", fontsize=7.0, color=XAM, style="italic")
        return (x, y, w, h)

    def mui(a, b, chu=None, cong=0.0, dx=0.0, dy=0.0, mau=XAM, ls="-"):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.2, color=mau, ls=ls,
                                     connectionstyle=f"arc3,rad={cong}"))
        if chu:
            ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, chu, fontsize=7.2, color=mau, ha="center",
                    va="center", bbox=dict(fc="white", ec="none", pad=0.8))

    # ---- tầng 1
    hop(0.25, 3.48, 1.75, 0.92, "Gaussian HMM", "mốc chuẩn của RQ1\nxác suất lọc (2.6)", "#00b894")
    t = hop(2.2, 3.48, 1.75, 0.92, "Student-t HMM", "phân phối đuôi dày\nxác suất lọc (2.6)", "#8e6bd8")
    j = hop(4.15, 3.48, 1.9, 0.92, "Jump Model trực tuyến", "phạt bước nhảy λ\ntrạng thái cuối (2.10)", "#f47230")
    r11 = rq(6.45, 4.18, 4.35, 0.72, "RQ1.1", "Student-t HMM so với Gaussian HMM",
             "báo động giả, nhấp nháy, độ trễ (mô tả)")
    r12 = rq(6.45, 3.43, 4.35, 0.72, "RQ1.2", "Jump Model trực tuyến so với Gaussian HMM",
             "báo động giả, nhấp nháy, độ trễ (mô tả)")
    mui((t[0] + t[2] / 2, t[1] + t[3]), (r11[0], r11[1] + 0.36), cong=-0.18, mau="#8e6bd8")
    mui((j[0] + j[2], j[1] + 0.40), (r12[0], r12[1] + 0.36), mau="#f47230")

    # ---- tầng 2
    nhan = hop(0.25, 1.88, 1.75, 0.92, "Nhãn Jump Model", "cùng λ với tầng 1\ntrên cửa sổ huấn luyện", "#f47230",
               nen="#fff4ec")
    a = hop(2.2, 1.88, 1.75, 0.92, "Logistic L1 – bản A", "feature giá + vĩ mô\n(2.11)–(2.12)", "#257de0")
    b = hop(4.3, 1.88, 1.75, 0.92, "Logistic L1 – bản B", "bản A′ + breadth\nF1–F7 (từ 2009)", "#257de0")
    r21 = rq(6.45, 2.58, 4.35, 0.72, "RQ2.1", "Bản A có phát hiện Bear sớm hơn Jump Model trực tuyến?",
             "sign test độ trễ + điều kiện báo động giả")
    r22 = rq(6.45, 1.83, 4.35, 0.72, "RQ2.2", "Bản B (có breadth) có sớm hơn bản A′ không?",
             "sign test độ trễ + điều kiện báo động giả")
    mui((nhan[0] + nhan[2], nhan[1] + 0.46), (a[0], a[1] + 0.46), mau="#f47230")
    mui((a[0] + a[2], a[1] + 0.46), (b[0], b[1] + 0.46))
    mui((a[0] + a[2] / 2, a[1] + a[3]), (r21[0], r21[1] + 0.36), cong=-0.14, mau="#257de0")
    mui((j[0] + j[2] - 0.35, j[1]), (r21[0] + 0.35, r21[1] + r21[3]), "mốc so sánh", dx=-0.25, dy=0.0,
        mau="#f47230", ls="--")
    mui((b[0] + b[2], b[1] + 0.32), (r22[0], r22[1] + 0.32), mau="#257de0")

    # ---- giá trị kinh tế
    cl = hop(0.25, 0.42, 3.0, 0.92, "Chiến lược chỉ số – tiền mặt", "Bull: nắm VN-Index; Bear: tiền mặt (rf)\n"
                                                                   "giao dịch tại t+1, có phí", "#2e9e5b")
    dc = hop(3.45, 0.42, 2.6, 0.92, "Chiến lược đối chứng", "buy-and-hold\nquy tắc MA, quy tắc biến động", "#191919")
    r3 = rq(6.45, 0.38, 4.35, 1.0, "RQ3.1 – RQ3.2", "Tín hiệu bản A có tạo giá trị sau phí so với\n"
                                                   "buy-and-hold (RQ3.1), MA và biến động (RQ3.2)?",
            "ΔSharpe (2.13), Ledoit–Wolf, Holm; MDD (2.14), DSR: mô tả")
    mui((a[0] + 0.7, a[1]), (cl[0] + 2.2, cl[1] + cl[3]), "tín hiệu A", dx=0.42, mau="#257de0")
    mui((cl[0] + cl[2], cl[1] + 0.46), (dc[0], dc[1] + 0.46))
    mui((dc[0] + dc[2], dc[1] + 0.46), (r3[0], r3[1] + 0.5), mau="#2e9e5b")

    ax.text(5.5, 0.12, "Nhãn tham chiếu Lunde–Timmermann (mục 2.1.3) chỉ dùng để chấm RQ1 và RQ2; "
                       "mọi tín hiệu chỉ dùng dữ liệu đến phiên t.", ha="center", va="center", fontsize=7.6,
            color=XAM, style="italic")
    return luu(fig, "2.1", "mo_hinh_nghien_cuu", "Mô hình nghiên cứu theo khung câu hỏi nghiên cứu",
               "Tác giả xây dựng.")


# ------------------------------------------------------------------------------------------------------ Chương 3
def hinh_3_1(plt, ctx):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.75, 6.2)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.05, 3.35), 9.9, 2.75, boxstyle="round,pad=0,rounding_size=0.08", fc="#eef4fc", ec="none"))
    ax.add_patch(FancyBboxPatch((0.05, -0.7), 9.9, 3.85, boxstyle="round,pad=0,rounding_size=0.08", fc="#fdf1ea", ec="none"))
    ax.text(0.2, 5.92, "Dữ liệu đến 2015: mọi lựa chọn thiết kế", fontsize=9, color="#1f5fae", weight="bold")
    ax.text(0.2, -0.6, "OOS 2016–2025: chỉ tính metric sau khi mọi lựa chọn đã cố định", fontsize=9, color="#b4531c",
            weight="bold")

    def hop(x, y, w, h, tieu_de, dong, mau):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=mau, lw=1.6))
        ax.text(x + w / 2, y + h - 0.28, tieu_de, ha="center", va="top", fontsize=9.5, weight="bold", color=CHU)
        ax.text(x + w / 2, y + h - 0.62, dong, ha="center", va="top", fontsize=8.2, color=XAM, linespacing=1.35)
        return (x, y, w, h)

    def mui(a, b, chu=None, cong=0.0, dx=0, dy=0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12, lw=1.3, color=XAM,
                                     connectionstyle=f"arc3,rad={cong}"))
        if chu:
            ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, chu, fontsize=7.8, color=XAM, ha="center",
                    va="center", bbox=dict(fc="white", ec="none", pad=1))

    mp = hop(0.25, 3.6, 2.6, 2.1, "Mô phỏng 4 DGP", "ước lượng trên 2006–2015\nchọn λ, MA, volatility (1-SE)\n"
                                                   "kiểm tra độ vững RQ1", "#257de0")
    d = hop(3.25, 3.6, 2.6, 2.1, "Dữ liệu 2005–2025", "VN-Index, lãi suất phi rủi ro\n7 biến vĩ mô\ncổ phiếu HOSE (breadth)",
            "#257de0")
    lt = hop(6.3, 3.6, 2.2, 2.1, "Nhãn tham chiếu LT", "bộ lọc (15%, 15%)\ngán ex post\nchỉ dùng để chấm", "#9c9c9c")
    t1_ = hop(0.25, 0.4, 2.6, 2.25, "Tầng 1 (trực tuyến)", "Gaussian HMM\nStudent-t HMM\nJump Model", "#f47230")
    t2 = hop(3.25, 0.4, 2.6, 2.25, "Tầng 2 (walk-forward)", "học nhãn Jump Model\nlọc biến vĩ mô (t_HAC)\nchọn ngưỡng trên V\n"
                                                             "refit mỗi 21 phiên", "#f47230")
    ch = hop(6.3, 0.4, 2.05, 2.25, "Chấm OOS", "độ trễ, báo động giả\nnhấp nháy, BAC\nRQ1, RQ2", "#f47230")
    bt = hop(8.6, 0.4, 1.3, 2.25, "Backtest", "sau phí\nSharpe, MDD\nCalmar, DSR\nRQ3", "#f47230")
    mui((d[0], d[1] + 1.05), (mp[0] + mp[2], mp[1] + 1.05), "ước lượng\nDGP", dy=0.42)
    mui((mp[0] + mp[2] / 2, mp[1]), (t1_[0] + t1_[2] / 2, t1_[1] + t1_[3]), "λ = 5/3,\ntham số heuristic", dx=0.85)
    mui((d[0] + 0.5, d[1]), (t1_[0] + t1_[2] - 0.3, t1_[1] + t1_[3]))
    mui((d[0] + d[2] / 2, d[1]), (t2[0] + t2[2] / 2, t2[1] + t2[3]), "feature,\nbiến vĩ mô", dx=0.62)
    mui((lt[0] + lt[2] / 2, lt[1]), (ch[0] + ch[2] / 2, ch[1] + ch[3]), "chấm", dx=0.35)
    mui((t1_[0] + t1_[2], t1_[1] + 1.55), (t2[0], t2[1] + 1.55), "nhãn", dy=0.2)
    mui((t2[0] + t2[2], t2[1] + 1.1), (ch[0], ch[1] + 1.1))
    mui((ch[0] + ch[2], ch[1] + 1.1), (bt[0], bt[1] + 1.1))
    mui((t1_[0] + t1_[2] / 2 + 0.3, t1_[1]), (ch[0] + ch[2] / 2, ch[1]), "tín hiệu tầng 1 làm mốc so sánh", cong=0.18, dy=-0.62)
    return luu(fig, "3.1", "quy_trinh", "Quy trình nghiên cứu", "Tác giả xây dựng.")


def hinh_3_2(plt, ctx):
    d = pd.read_csv(PROC / "m1_moc.csv")
    d = d[(d["phien_ban"] == "A") & (d["ho"] == "logistic")].reset_index(drop=True)
    for c in ("tau", "C_tu", "C_den", "V_tu", "V_den"):
        d[c] = pd.to_datetime(d[c])
    chon = [0, 1, 24, 48, 72, 96, len(d) - 1]
    fig, ax = plt.subplots(figsize=(10, 3.9))
    for y, i in enumerate(chon):
        r = d.iloc[i]
        tiep = d["tau"].iloc[i + 1] if i + 1 < len(d) else pd.Timestamp("2025-12-31")
        ax.barh(y, (r["C_den"] - r["C_tu"]).days, left=r["C_tu"], height=0.55, color="#b9d3f3")
        ax.barh(y, (r["V_den"] - r["V_tu"]).days, left=r["V_tu"], height=0.55, color="#f7b48b")
        ax.barh(y, (r["tau"] - r["V_den"]).days, left=r["V_den"], height=0.55, color="white", edgecolor="#bdbdbd",
                hatch="////", lw=0.6)
        ax.barh(y, max((tiep - r["tau"]).days, 8), left=r["tau"], height=0.55, color="#00b894")
    ax.set_yticks(range(len(chon)), [f"Mốc {d['moc'].iloc[i]} (τ = {d['tau'].iloc[i]:%d/%m/%Y})" for i in chon])
    ax.invert_yaxis()
    ax.axvline(pd.Timestamp("2016-01-01"), color=CHU, lw=1, ls="--")
    ax.text(pd.Timestamp("2016-01-01"), -0.75, " bắt đầu OOS", fontsize=8.5, color=CHU, va="bottom")
    truc_nam(ax)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#b9d3f3", label="C: huấn luyện classifier (mở rộng từ 2006)"),
                       Patch(color="#f7b48b", label="V: chọn ngưỡng (756 phiên)"),
                       Patch(fc="white", ec="#bdbdbd", hatch="////", label="Nhãn chưa xác nhận tại τ (không dùng)"),
                       Patch(color="#00b894", label="Dùng mô hình đến mốc kế tiếp (21 phiên)")],
              loc="lower left", fontsize=8.3, ncol=2, bbox_to_anchor=(0, -0.42))
    ax.set_xlim(pd.Timestamp("2005-06-01"), pd.Timestamp("2026-06-01"))
    import matplotlib.dates as mdates
    ax.xaxis.set_major_locator(mdates.YearLocator(2, month=1, day=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    return luu(fig, "3.2", "walk_forward", "Lịch walk-forward của tầng 2 (phiên bản A, một số mốc refit trong 119 mốc)",
               "Tác giả tính toán từ m1_moc.csv.")


# ------------------------------------------------------------------------------------------------------ Chương 4
def hinh_4_1(plt, ctx):
    v = pd.read_csv(PROC / "d1_vnindex.csv", parse_dates=["date"]).set_index("date")["close"]
    b = pd.read_csv(PROC / "d5_bien_do_theo_thang.csv")
    b["date"] = pd.to_datetime(b["date"] + "-01")
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 1.1], "hspace": .08})
    for (a_, b_, c_, t_) in ((v.index[0], pd.Timestamp("2005-12-31"), "#ececec", "khởi động\nfeature"),
                             (pd.Timestamp("2006-01-01"), pd.Timestamp("2015-12-31"), "#e3edfa", "2006–2015: huấn luyện, mọi lựa chọn thiết kế"),
                             (pd.Timestamp("2016-01-01"), v.index[-1], "#fdeee4", "2016–2025: đánh giá ngoài mẫu (OOS)")):
        for x in ax:
            x.axvspan(a_, b_, color=c_, lw=0, zorder=0)
        ax[0].text(a_ + (b_ - a_) / 2, 0.985, t_, ha="center", va="top", fontsize=8.5, color=XAM,
                   transform=ax[0].get_xaxis_transform())
    ax[0].plot(v.index, v, color=CHU, lw=0.9)
    truc_log_gia(ax[0], [300, 400, 600, 1000, 1500])
    ax[0].set_ylim(top=2300)
    ax[0].set_ylabel("VN-Index (thang log)")
    ax[1].step(b["date"], 100 * b["tran"], where="post", color="#f47230", lw=1.6)
    ax[1].set_ylabel("Biên độ giá\nHOSE (±%)")
    ax[1].set_ylim(0, 8)
    ax[1].text(pd.Timestamp("2005-03-01"), 4, "dữ liệu biên độ\ntừ 01/2009", fontsize=8, color=XAM, va="center")
    truc_vn(ax[1])
    import matplotlib.dates as mdates
    ax[1].xaxis.set_major_locator(mdates.YearLocator(2, month=1, day=1))
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax[1].set_xlim(v.index[0] - pd.Timedelta(days=60), v.index[-1] + pd.Timedelta(days=60))
    return luu(fig, "4.1", "vnindex_bien_do", "VN-Index 2005–2025, cách chia mẫu và biên độ giá trên HOSE",
               "Tác giả tính toán từ d1_vnindex.csv và d5_bien_do_theo_thang.csv.")


def hinh_4_2(plt, ctx):
    B = pd.read_csv(PROC / "s4_bang_bac.csv")
    C = json.loads((PROC / "s4_chon_cau_hinh.json").read_text(encoding="utf-8"))
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    best_vol = float(C["vol"]["bac_chon"])
    for ax, (k, ten, logx) in zip(axs, (("jump", "Jump Model: λ", True), ("ma", "MA: L (phiên)", False),
                                        ("vol", "Volatility: phân vị p", False))):
        d = B[B["mo_hinh"] == k].sort_values("tham_so")
        for g, ten_g in DGP.items():
            ax.plot(d["tham_so"], d[f"bac_{g}"], color="#cfcfcf", lw=1)
            if k != "jump":
                ax.annotate(ten_g, (d["tham_so"].iloc[-1], d[f"bac_{g}"].iloc[-1]), fontsize=7.3, color="#9c9c9c",
                            xytext=(3, 0), textcoords="offset points", va="center")
        ax.errorbar(d["tham_so"], d["bac_gop"], yerr=d["se_gop"], color=MAU["A_logistic"], lw=2, marker="o", ms=4,
                    capsize=2, label="BAC gộp 3 DGP ± 1 SE")
        c = C[{"jump": "lambda"}.get(k, k)]
        ax.scatter([c["chon"]], [c["bac_chon"]], s=170, marker="*", color=MAU["A_logistic"], edgecolor=CHU, zorder=5)
        ax.annotate(so(c["bac_chon"], 3), (c["chon"], c["bac_chon"]), xytext=(6, 8), textcoords="offset points",
                    fontsize=9, weight="bold", color=CHU)
        ax.axhspan(0.48, 0.5, color="#f6dede", lw=0, zorder=0)
        ax.set_title(ten, loc="left", fontsize=10.5)
        if logx:
            ax.set_xscale("log")
        truc_vn(ax)
    a0 = axs[0]
    a0.axhline(best_vol, color=MAU["vol"], lw=1.2, ls=":")
    a0.text(1.8, best_vol + 0.006, f"Volatility tốt nhất: {so(best_vol, 3)}", fontsize=8.3, color="#b8487a")
    j = C["lambda"]
    a0.annotate("", xy=(j["chon"] * 1.15, best_vol - 0.004), xytext=(j["chon"] * 1.15, j["bac_chon"] + 0.006),
                arrowprops=dict(arrowstyle="<->", color=XAU, lw=1.3))
    a0.text(j["chon"] * 1.35, (best_vol + j["bac_chon"]) / 2, f"chênh {so(best_vol - j['bac_chon'], 3)}", fontsize=8.5,
            color=XAU, va="center")
    a0.text(300, 0.487, "0,5 = đoán ngẫu nhiên", fontsize=7.5, color=XAU, ha="right", va="center")
    axs[0].set_ylabel("Balanced accuracy (bộ hiệu chỉnh)")
    axs[0].legend(fontsize=8.3, loc="upper right")
    fig.tight_layout()
    return luu(fig, "4.2", "chon_tham_so", "Chọn tham số trên mô phỏng (sao: giá trị chọn theo quy tắc 1-SE; đường xám: "
                                           "từng DGP)", "Tác giả tính toán từ s4_bang_bac.csv.")


def hinh_4_3(plt, ctx):
    import m1_tang2 as M
    import mo_hinh as m
    M._init(PROC, "2015-12-31")
    r, close, X = M._CTX["r"], M._CTX["close"], M._CTX["X"]
    dates = r.index
    a = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp("2006-01-01"))))
    lam = json.loads((PROC / "s4_chon_cau_hinh.json").read_text(encoding="utf-8"))["lambda"]["chon"]
    iT = np.arange(a, len(dates))
    lab_j = np.asarray(m.fit_jump(X[iT], r.to_numpy(float)[iT], lam, n_init=10, seed=M.SEED).states_train, int)
    idx = dates[iT]
    L = pd.read_csv(PROC / "l1_nhan_lt.csv", parse_dates=["date"]).set_index("date")["bear_lt15_15"].reindex(idx)
    L = L.to_numpy(int)
    bac = mt.balanced_accuracy(lab_j, L)
    lech = lab_j != L
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.0), sharex=True, gridspec_kw={"height_ratios": [2.4, 1.25], "hspace": .08})
    ax[0].plot(idx, close.reindex(idx), color=CHU, lw=0.9)
    truc_log_gia(ax[0], [300, 400, 600, 1000])
    ax[0].set_ylabel("VN-Index (thang log)")
    for s, t in mt.bear_episodes(L):
        ax[0].axvspan(idx[s], idx[t], color="#e6e6e6", lw=0, zorder=0)
    hang = (("Nhãn Jump Model (target)", lab_j, MAU["jump"]), ("Nhãn LT (15%, 15%)", L, "#9c9c9c"),
            ("Hai nhãn bất đồng", lech.astype(int), XAU))
    for y, (ten, lab, c) in enumerate(hang):
        for s, t in mt.bear_episodes(lab):
            ax[1].fill_between([idx[s], idx[t]], 2 - y + .18, 2 - y + .82, color=c, lw=0)
    ax[1].set_yticks([2.5, 1.5, 0.5], [h[0] for h in hang])
    ax[1].tick_params(axis="y", length=0)
    ax[1].set_ylim(0, 3)
    ax[1].spines["left"].set_visible(False)
    truc_nam(ax[1])
    ax[0].text(0.43, 0.04, f"Tỷ lệ Bear: Jump Model {so(lab_j.mean())}, LT {so(L.mean())}  |  BAC giữa hai nhãn {so(bac)}  "
                           f"|  bất đồng {so(100 * lech.mean(), 0)}% số phiên", transform=ax[0].transAxes, fontsize=9,
               va="bottom", ha="left", bbox=dict(fc="white", ec="#dddddd", pad=3))
    return luu(fig, "4.3", "nhan_huan_luyen", "Nhãn huấn luyện của tầng 2 (Jump Model, λ = 5/3) so với nhãn LT, "
                                              "2006–2015 (nền xám: Bear theo LT; hàng đỏ: hai nhãn bất đồng)",
               "Tác giả tính toán.")


def hinh_4_4(plt, ctx):
    R = ctx["R"]
    b = R["B4"][R["B4"]["giai_doan"] == "toan_mau"].set_index("mo_hinh")
    ks = ["gauss_hmm", "t_hmm", "jump"]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 2.9), sharey=True)
    for ax, (cot, ten, nd, tot_hon) in zip(axs, (("false_alarm_nam", "Báo động giả mỗi năm", 2, "thấp"),
                                                 ("flicker_nam", "Nhấp nháy mỗi năm", 1, "thấp"),
                                                 ("bac", "BAC theo nhãn LT", 3, "cao"))):
        v = [float(b.loc[k, cot]) for k in ks]
        ax.barh(range(3), v, color=[MAU[k] for k in ks], height=0.6)
        for y, x in enumerate(v):
            ax.text(x, y, " " + so(x, nd), va="center", fontsize=9.5, weight="bold" if ks[y] == "jump" else None)
        ax.set_title(f"{ten} ({tot_hon} hơn là tốt hơn)", loc="left", fontsize=9.8)
        ax.set_xlim(0 if cot != "bac" else 0.5, max(v) * 1.25 if cot != "bac" else 0.78)
        truc_vn(ax, "x")
    axs[0].set_yticks(range(3), [TEN[k] for k in ks])
    axs[0].invert_yaxis()
    fig.tight_layout()
    return luu(fig, "4.4", "rq1_oos", "RQ1 trên OOS 2016–2025: báo động giả, nhấp nháy và BAC của ba mô hình tầng 1",
               "Tác giả tính toán từ e1_bang4.csv.")


def hinh_4_5(plt, ctx):
    R, lab_full, close = ctx["R"], ctx["lab"], ctx["close"]
    S, B5 = R["S"], R["B5"]
    idx = S.index
    lab = lab_full.reindex(idx).to_numpy(int)
    b = R["B4"][R["B4"]["giai_doan"] == "toan_mau"].set_index("mo_hinh")
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 6.0), sharex=True, gridspec_kw={"height_ratios": [3, 1.7], "hspace": .06})
    ax[0].plot(idx, close.reindex(idx), color=CHU, lw=0.9)
    truc_log_gia(ax[0], [600, 800, 1000, 1200, 1500])
    ax[0].set_ylabel("VN-Index (thang log)")
    for s, t in mt.bear_episodes(lab):
        for a_ in ax:
            a_.axvspan(idx[s], idx[t], color="#e6e6e6", lw=0, zorder=0)
    ten = ["A_logistic", "jump", "gauss_hmm", "lt_online"]
    for i, k in enumerate(ten):
        y = len(ten) - 1 - i
        sig = S[k].to_numpy(int)
        for s, t in mt.bear_episodes(sig * lab):                       # báo Bear trong đợt Bear theo LT
            ax[1].fill_between([idx[s], idx[t]], y + .15, y + .85, color=MAU[k], lw=0)
        for s, t in mt.bear_episodes(sig * (1 - lab)):                 # báo Bear ngoài đợt Bear theo LT
            ax[1].fill_between([idx[s], idx[t]], y + .15, y + .85, color=MAU[k], lw=0, alpha=0.35)
    ax[1].set_yticks([len(ten) - 1 - i + .5 for i in range(len(ten))],
                     [f"{TEN[k]}\n{so(b.loc[k, 'false_alarm_nam'])} báo động giả/năm" for k in ten], fontsize=8.6)
    ax[1].tick_params(axis="y", length=0)
    ax[1].set_ylim(0, len(ten))
    ax[1].spines["left"].set_visible(False)
    truc_nam(ax[1])
    # đợt 2022: mũi tên từ ngày Bear đầu tiên đến ngày phát hiện, trên hàng của từng mô hình
    r22 = B5[B5["ngay_bear_dau"].astype(str).str.startswith("2022")].iloc[0]
    s0 = idx.get_loc(pd.Timestamp(r22["ngay_bear_dau"]))
    for i, k in enumerate(ten):
        if not np.isfinite(float(r22[f"{k}__tre"])):
            continue
        y = len(ten) - 1 - i + 0.5
        t_ = int(r22[f"{k}__tre"])
        ax[1].annotate("", xy=(idx[s0 + t_], y), xytext=(idx[s0], y),
                       arrowprops=dict(arrowstyle="-|>", color=CHU, lw=1.2, shrinkA=0, shrinkB=0))
        ax[1].text(idx[s0 + t_ + 3], y + 0.08, f"{t_} phiên", fontsize=8, color=CHU, va="bottom", weight="bold",
                   bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
    ax[0].annotate("Đợt Bear 2022: mũi tên đen ở hàng tín hiệu\nlà độ trễ phát hiện của từng mô hình",
                   (idx[s0 + 3], close.reindex(idx).iloc[s0 + 3] * 1.02), xytext=(idx[s0 - 560], 1480), fontsize=8.6,
                   color=CHU, arrowprops=dict(arrowstyle="-", color=XAM, lw=0.8))
    return luu(fig, "4.5", "vnindex_tin_hieu", "VN-Index OOS 2016–2025, đợt Bear theo nhãn LT (nền xám) và tín hiệu "
                                               "Bear trực tuyến (màu nhạt: báo Bear ngoài đợt Bear theo LT)",
               "Tác giả tính toán.")


def hinh_pl4_1(plt, ctx):
    D = pd.read_csv(PROC / "s7_danh_doi.csv")
    D = D[np.isfinite(D["fa_nam_tb"]) & np.isfinite(D["M_gop"])]
    H = pd.read_csv(PROC / "s6_h1.csv")
    H = H[np.isclose(H["nguong_moc"], 0.5)]
    fig, axs = plt.subplots(1, 3, figsize=(12, 4.3), sharey=True)
    for ax, (g, ten_g) in zip(axs, DGP.items()):
        for k in ("gauss_hmm", "t_hmm", "jump", "ma", "vol"):
            d = D[(D["dgp"] == g) & (D["mo_hinh"] == k)].sort_values("tham_so")
            ax.plot(d["fa_nam_tb"], d["M_gop"], color=MAU[k], lw=1.7, marker="o", ms=2.6,
                    label=TEN[k] + {"gauss_hmm": " (ngưỡng)", "t_hmm": " (ngưỡng)", "jump": " (λ)", "ma": " (L)",
                                    "vol": " (p)"}[k])
        r = D[(D["dgp"] == g) & (D["mo_hinh"] == "gauss_hmm") & np.isclose(D["tham_so"], 0.5)].iloc[0]
        ax.axvspan(0, r["fa_nam_tb"], ymax=(r["M_gop"] + 0.05) / 1.1, color="#e4f4ea", lw=0, zorder=0)
        ax.scatter(r["fa_nam_tb"], r["M_gop"], s=170, marker="*", color=MAU["gauss_hmm"], edgecolor=CHU, zorder=5)
        j = H[(H["dgp"] == g) & (H["thach_thuc"] == "jump")].iloc[0]
        if bool(j["dat_o_dgp"]):
            ghi = (f"S6: λ = {so(float(j['cau_hinh']), 1)} khớp tốc độ Gaussian HMM;\nbáo động giả {so(j['fa_thach_thuc_tb'])} "
                   f"so với {so(j['fa_gauss_tb'])}/năm\n({int(j['n_fa_it_hon'])}/200 chuỗi ít hơn)")
            ax.set_facecolor("#fbfdfb")
            c = TOT
        else:
            ghi = "S6: không λ nào đạt tốc độ\ncủa Gaussian HMM"
            c = XAU
        ax.text(0.97, 0.97, ghi, transform=ax.transAxes, ha="right", va="top", fontsize=8.3, color=c,
                bbox=dict(fc="white", ec=c, pad=3, lw=0.8))
        ax.set_title(ten_g, loc="left", fontsize=10.5)
        ax.set_xlabel("Báo động giả mỗi năm")
        ax.set_ylim(-0.05, 1.05)
        truc_vn(ax)
        truc_vn(ax, "x")
    axs[0].set_ylabel("Tỷ lệ đợt bị bỏ lỡ (gộp)")
    axs[0].legend(fontsize=8, loc="center right")
    fig.tight_layout()
    return luu(fig, "PL4.1", "danh_doi_mo_phong", "Đánh đổi bỏ lỡ – báo động giả trên mô phỏng (bộ kiểm định, 200 chuỗi mỗi "
                                                 "DGP; sao: Gaussian HMM ngưỡng 0,5; nền xanh: vùng tốt hơn sao ở cả hai trục)",
               "Tác giả tính toán từ s7_danh_doi.csv và s6_h1.csv.")


def hinh_4_6(plt, ctx):
    B5 = ctx["R"]["B5"]
    use = B5[~B5["vat_moc_Q007"].astype(bool)].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9, 3.9))
    ten = ["A_logistic", "jump", "gauss_hmm", "lt_online"]
    xmax = float(np.nanmax(use[[f"{k}__tre" for k in ten]].to_numpy(float)))
    for i in range(len(use)):
        if str(use["ngay_bear_dau"].iloc[i]).startswith("2022"):
            ax.axhspan(i - 0.42, i + 0.42, color="#fdecec", lw=0, zorder=0)
        a_, j_ = float(use["A_logistic__tre"].iloc[i]), float(use["jump__tre"].iloc[i])
        ax.plot([a_, j_], [i - 0.09, i - 0.03], color="#bdbdbd", lw=2.2, zorder=1)
        ax.text(xmax + 6, i, f"A − Jump: {so(a_ - j_, 0, dau=(a_ != j_))} phiên", va="center", fontsize=8.5, color=XAM)
    for jj, k in enumerate(ten):
        v = use[f"{k}__tre"].to_numpy(float)
        ax.scatter(v, np.arange(len(use)) + (jj - 1.5) * 0.06 - 0.03, s=46, color=MAU[k], label=TEN[k], zorder=3,
                   edgecolor="white", linewidth=1.1)
    ax.set_yticks(range(len(use)), [f"Đợt {str(d)[:7].replace('-', '/')}" for d in use["ngay_bear_dau"]])
    ax.invert_yaxis()
    ax.set_xlabel("Độ trễ phát hiện (phiên kể từ ngày Bear đầu tiên)")
    ax.set_xlim(-2, xmax + 30)
    ax.axvline(0, color="#cccccc", lw=1, zorder=0)
    ax.legend(ncol=2, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.45, -0.42))
    return luu(fig, "4.6", "do_tre_tung_dot", "Độ trễ phát hiện từng đợt Bear OOS (nền đỏ nhạt: đợt 2022; vạch xám nối tầng 2 "
                                              "A với Jump Model trực tuyến)", "Tác giả tính toán từ e1_bang5_dot.csv.")


def hinh_4_7(plt, ctx):
    DD = pd.read_csv(PROC / "e3_danh_doi.csv")
    b = ctx["R"]["B4"][ctx["R"]["B4"]["giai_doan"] == "toan_mau"].set_index("mo_hinh")
    fj, dj = float(b.loc["jump", "false_alarm_nam"]), float(b.loc["jump", "do_tre_trung_vi"])
    fig, ax = plt.subplots(figsize=(8.8, 5.3))
    ax.fill_between([0, fj], 0, dj, color="#e4f4ea", lw=0, zorder=0)
    dA = DD[DD["mo_hinh"] == "A_logistic"]
    n_trong = int(((dA["fa_nam"] < fj) & (dA["do_tre_trung_vi"] < dj)).sum())
    ax.annotate(f"Vùng tốt hơn Jump Model ở cả hai trục:\n{n_trong}/{len(dA)} ngưỡng của A nằm trong vùng này",
                (fj * 0.6, dj * 0.6), xytext=(4.3, 24), fontsize=9, color=TOT, weight="bold",
                arrowprops=dict(arrowstyle="-|>", color=TOT, lw=1.2))
    for k in ("A_logistic", "gauss_hmm"):
        d = DD[DD["mo_hinh"] == k].sort_values("tham_so")
        ax.plot(d["fa_nam"], d["do_tre_trung_vi"], color=MAU[k], lw=1.7, marker="o", ms=3.4, label=f"{TEN[k]}, ngưỡng 0,05–0,95")
        bl = d[d["so_bo_lo"] > 0]
        ax.scatter(bl["fa_nam"], bl["do_tre_trung_vi"], s=40, facecolor="white", edgecolor=MAU[k], zorder=4)
    d = DD[DD["mo_hinh"] == "jump"].sort_values("tham_so")
    ax.plot(d["fa_nam"], d["do_tre_trung_vi"], color=MAU["jump"], lw=1.7, marker="s", ms=4.5, label="Jump Model trực tuyến, λ = 5/3 – 500")
    for _, r in d.iterrows():
        if np.isfinite(r["do_tre_trung_vi"]) and r["so_bo_lo"] > 0:
            ax.scatter(r["fa_nam"], r["do_tre_trung_vi"], s=46, marker="s", facecolor="white", edgecolor=MAU["jump"], zorder=4)
            ax.annotate(f"λ = {r['tham_so']:.0f}: bỏ lỡ {int(r['so_bo_lo'])} đợt", (r["fa_nam"], r["do_tre_trung_vi"]),
                        xytext=(7, -3), textcoords="offset points", fontsize=7.8, color=XAM)
    for k, t_ in (("ma", "MA 10"), ("vol", "Volatility"), ("lt_online", "LT trực tuyến")):
        ax.scatter(b.loc[k, "false_alarm_nam"], b.loc[k, "do_tre_trung_vi"], s=32, color="#9c9c9c", zorder=4)
        ax.annotate(t_, (b.loc[k, "false_alarm_nam"], b.loc[k, "do_tre_trung_vi"]),
                    xytext=(-4, 9) if k == "lt_online" else (6, 4),
                    textcoords="offset points", fontsize=8.3, color=XAM)
    for k in ("A_logistic", "jump", "gauss_hmm"):
        ax.scatter(b.loc[k, "false_alarm_nam"], b.loc[k, "do_tre_trung_vi"], s=150, marker="*", color=MAU[k],
                   edgecolor=CHU, linewidth=.6, zorder=5)
    ax.scatter([], [], s=150, marker="*", color="white", edgecolor=CHU, label="Điểm vận hành chính")
    ax.set_xlabel("Báo động giả mỗi năm (cửa sổ 20 phiên)")
    ax.set_ylabel("Độ trễ trung vị (phiên)")
    ax.set_xlim(-0.3, 13.5)
    ax.set_ylim(-2, 44)
    truc_vn(ax, "x")
    ax.legend(fontsize=8.5, loc="upper right")
    return luu(fig, "4.7", "danh_doi_oos", "Đánh đổi độ trễ – báo động giả trên OOS 2016–2025 (điểm rỗng: có đợt bị bỏ lỡ; "
                                           "nền xanh: tốt hơn Jump Model trực tuyến ở cả hai trục)",
               "Tác giả tính toán từ e3_danh_doi.csv và e1_bang4.csv.")


def hinh_4_8(plt, ctx):
    E = pd.read_csv(PROC / "e3_do_nhay.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 5.4), gridspec_kw={"width_ratios": [18, 11], "wspace": 0.75})
    for ax, (cq, ten) in zip(axs, (("RQ2.1", "RQ2.1: A so với Jump Model trực tuyến"), ("RQ2.2", "RQ2.2: B so với A'"))):
        d = E[E["cau_hoi"] == cq].reset_index(drop=True)
        y = np.arange(len(d))
        ax.axvspan(0, 0.05, color="#e4f4ea", lw=0, zorder=0)
        ok = d["dieu_kien_fa"].astype(bool).to_numpy()
        ax.scatter(d["p_sign"][ok], y[ok], s=48, color=MAU["A_logistic"], zorder=3, label="điều kiện báo động giả: đạt")
        ax.scatter(d["p_sign"][~ok], y[~ok], s=48, facecolor="white", edgecolor=XAU, lw=1.4, zorder=3,
                   label="điều kiện báo động giả: không đạt")
        for i, r in d.iterrows():
            ax.text(1.03, i, f"{int(r['k_nhanh_hon'])}/{int(r['n'])}", va="center", fontsize=8, color=XAM,
                    transform=ax.get_yaxis_transform())
        ax.set_yticks(y, [str(b).replace("nhan ", "nhãn ").replace("cua_so", "cửa sổ").replace("ho ", "họ ")
                          .replace("bo pha cuoi chua xac nhan", "bỏ pha cuối chưa xác nhận").replace("khong vi mo", "không vĩ mô")
                          .replace("lambda", "λ =").replace("lt", "LT ") for b in d["bien_the"]], fontsize=8.3)
        ax.set_xlim(0, 1.02)
        ax.set_xlabel("p sign test một phía")
        ax.set_title(f"{ten}\n{int(d['dat'].sum())}/{len(d)} biến thể đạt", loc="left", fontsize=9.8)
        ax.text(1.03, -1.05, "nhanh hơn", fontsize=7.8, color=XAM, transform=ax.get_yaxis_transform())
        ax.set_ylim(len(d) - 0.5, -1.4)
        truc_vn(ax, "x")
    from matplotlib.patches import Patch
    h, l = axs[0].get_legend_handles_labels()
    axs[0].legend(h + [Patch(color="#e4f4ea")], l + ["vùng p ≤ 0,05"], fontsize=8.3, loc="lower center",
                  bbox_to_anchor=(0.75, -0.2), ncol=3)
    return luu(fig, "4.8", "do_nhay_rq2", "Độ nhạy của RQ2 theo 29 biến thể: p của sign test và điều kiện báo động giả "
                                          "(nền xanh: vùng p ≤ 0,05; cột phải: số đợt nhanh hơn/tổng số đợt)",
               "Tác giả tính toán từ e3_do_nhay.csv.")


def hinh_pl4_2(plt, ctx):
    d = pd.read_csv(PROC / "m1_moc.csv")
    d = d[(d["phien_ban"] == "A") & (d["ho"] == "logistic")].copy()
    d["tau"] = pd.to_datetime(d["tau"])
    fig, ax = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"hspace": .22})
    ax[0].plot(d["tau"], d["ty_le_bear_nhan_T"], color=MAU["jump"], lw=1.8)
    ax[0].set_ylabel("Tỷ lệ Bear\ncủa nhãn target")
    ax[0].set_ylim(0, 1)
    ax[1].step(d["tau"], d["nguong"], where="post", color=MAU["A_logistic"], lw=1.8)
    tau, ng = d["tau"].to_numpy(), d["nguong"].to_numpy(float)
    for i in range(len(d)):
        if ng[i] >= 0.95:
            den = tau[i + 1] if i + 1 < len(d) else pd.Timestamp("2025-12-31")
            ax[1].axvspan(tau[i], den, color="#fde3e3", lw=0, zorder=0)
    ax[1].text(0.01, 0.95, f"θ dao động từ {so(ng.min())} đến {so(ng.max())}; nền đỏ: θ chạm biên 0,95 "
                           f"({int((ng >= 0.95).sum())}/{len(ng)} mốc)", transform=ax[1].transAxes, fontsize=8.6,
               va="top", color=XAU)
    ax[1].set_ylabel("Ngưỡng θ\n(xác suất đã làm mượt)")
    ax[1].set_ylim(0, 1.1)
    ax[2].step(d["tau"], d["fa_V_jump"], where="post", color=MAU["jump"], lw=1.8, label="Jump Model trực tuyến trên V (giới hạn)")
    ax[2].step(d["tau"], d["fa_V"], where="post", color=MAU["A_logistic"], lw=1.4, ls="--", label="A logistic trên V tại θ")
    ax[2].set_ylabel("Báo động giả/năm\ntrên V")
    ax[2].legend(fontsize=8.4, loc="upper left")
    for a_ in ax:
        truc_vn(a_)
    truc_nam(ax[2])
    return luu(fig, "PL4.2", "chan_doan_moc", "Tầng 2, phiên bản A theo 119 mốc refit: tỷ lệ Bear của nhãn target, ngưỡng θ "
                                             "và báo động giả trên V", "Tác giả tính toán từ m1_moc.csv.")


def hinh_pl4_3(plt, ctx):
    import matplotlib.dates as mdates
    from matplotlib.colors import ListedColormap
    d = pd.read_csv(PROC / "m1_moc.csv")
    d = d[(d["phien_ban"] == "A") & (d["ho"] == "logistic")].copy()
    d["tau"] = pd.to_datetime(d["tau"])
    E = pd.read_csv(PROC / "e4_vi_mo.csv")
    E = E[E["phien_ban"] == "A"].set_index("bien")
    ks = list(VI_MO)
    M = np.array([[v in str(s).split(";") for s in d["vi_mo_T"]] for v in ks], float)
    fig, ax = plt.subplots(figsize=(10.5, 3.2))
    x0, x1 = mdates.date2num(d["tau"].iloc[0]), mdates.date2num(d["tau"].iloc[-1])
    ax.imshow(M, aspect="auto", cmap=ListedColormap(["#efefef", MAU["A_logistic"]]), interpolation="nearest",
              extent=[x0, x1, len(ks) - .5, -.5])
    ax.set_yticks(range(len(ks)), [VI_MO[k] for k in ks])
    for i, k in enumerate(ks):
        ax.text(1.01, i, f"{so(100 * E.loc[k, 'ty_le_giu_toan_mau'], 0)}%", transform=ax.get_yaxis_transform(),
                va="center", fontsize=8.8, weight="bold" if E.loc[k, "ty_le_giu_toan_mau"] > 0.5 else None)
    ax.text(1.01, -0.95, "tỷ lệ giữ", transform=ax.get_yaxis_transform(), fontsize=8, color=XAM)
    g = M[0].astype(bool)
    roi = [i for i in range(1, len(g)) if g[i - 1] and not g[i]]
    if roi:
        t = d["tau"].iloc[roi[0]]
        ax.axvline(mdates.date2num(t), color=XAU, lw=1.4, ls="--")
        ax.annotate(f"DGS2 rời bộ lọc từ {t:%m/%Y}", (mdates.date2num(t), 0), xytext=(8, -32), textcoords="offset points",
                    fontsize=8.6, color=XAU, weight="bold", bbox=dict(fc="white", ec="none", pad=1))
    ax.xaxis_date()
    truc_nam(ax)
    return luu(fig, "PL4.3", "bien_vi_mo", "Biến vĩ mô được giữ tại từng mốc refit (phiên bản A, |t_HAC| ≥ 1,96; xanh: giữ)",
               "Tác giả tính toán từ m1_moc.csv và e4_vi_mo.csv.")


def hinh_4_9(plt, ctx):
    RET = pd.read_csv(PROC / "b1_loi_suat.csv", parse_dates=["date"]).set_index("date")
    B7 = pd.read_csv(PROC / "b1_bang7.csv", index_col=0)
    fig, ax = plt.subplots(2, 1, figsize=(10.5, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.2], "hspace": .07})
    cuoi = {}
    for c in ("ma", "vol", "lt_online", "jump", "ma200", "buy_hold", "A_logistic"):
        w = (1 + RET[c]).cumprod()
        chinh = c in ("A_logistic", "buy_hold")
        ax[0].plot(w.index, w, color=MAU[c], lw=2.2 if chinh else 1.1, alpha=1 if chinh else 0.8, label=TEN[c],
                   zorder=3 if chinh else 2)
        cuoi[c] = float(w.iloc[-1])
    vt, truoc = {}, None
    for c, v_ in sorted(cuoi.items(), key=lambda x: x[1]):          # giãn nhãn tối thiểu 6% theo thang log
        y_ = np.log(v_) if truoc is None else max(np.log(v_), truoc + 0.06)
        vt[c], truoc = y_, y_
    for c, v_ in cuoi.items():
        ax[0].annotate(f"{so(v_)} {TEN[c] if c in ('ma200', 'buy_hold') else ''}".strip(), (RET.index[-1], v_),
                       xytext=(RET.index[-1] + pd.Timedelta(days=25), np.exp(vt[c])), fontsize=8, color=MAU[c],
                       va="center", arrowprops=dict(arrowstyle="-", color=MAU[c], lw=0.5))
    truc_log_gia(ax[0], [1, 1.5, 2, 3])
    from matplotlib.ticker import FuncFormatter
    ax[0].yaxis.set_major_formatter(FuncFormatter(lambda v, p: so(v, 1)))
    ax[0].set_ylabel("Giá trị tài sản\n(1 = đầu 2016, thang log)")
    ax[0].legend(fontsize=8.3, ncol=3, loc="upper left")
    wA, wB = (1 + RET["A_logistic"]).cumprod(), (1 + RET["buy_hold"]).cumprod()
    dA, dB = wA / wA.cummax() - 1, wB / wB.cummax() - 1
    ax[1].fill_between(dA.index, dA, dB, where=dA >= dB, color=TOT, alpha=0.28, lw=0, label="A sụt giảm ít hơn")
    ax[1].fill_between(dA.index, dA, dB, where=dA < dB, color=XAU, alpha=0.35, lw=0, label="A sụt giảm nhiều hơn")
    ax[1].plot(dA.index, dA, color=MAU["A_logistic"], lw=1.3)
    ax[1].plot(dB.index, dB, color=MAU["buy_hold"], lw=1.1)
    for c, s_, dy in (("A_logistic", dA, -14), ("buy_hold", dB, -3)):
        t = s_.idxmin()
        ax[1].scatter([t], [s_.min()], s=22, color=MAU[c], zorder=4)
        ax[1].annotate(f"MDD {so(100 * s_.min(), 1)}%", (t, s_.min()), xytext=(8, dy), textcoords="offset points",
                       fontsize=8.6, color=MAU[c], weight="bold")
    ax[1].set_ylabel("Drawdown")
    ax[1].legend(fontsize=8.3, loc="lower left", ncol=2)
    from matplotlib.ticker import FuncFormatter as F2
    ax[1].yaxis.set_major_formatter(F2(lambda v, p: f"{100 * v:.0f}%".replace("-", "−")))
    ax[0].text(0.995, 0.03, "Calmar: " + "; ".join(f"{TEN[c]} {so(B7.loc[c, 'calmar'], 3)}" for c in
                                                  ("A_logistic", "buy_hold", "ma200")),
               transform=ax[0].transAxes, ha="right", fontsize=8.3, bbox=dict(fc="white", ec="#dddddd", pad=3))
    truc_nam(ax[1])
    return luu(fig, "4.9", "gia_tri_tai_san", "Giá trị tài sản sau phí và drawdown của tầng 2 (A) so với buy-and-hold, "
                                               "OOS 2016–2025 (tín hiệu ngày t, giao dịch đóng cửa t+1)",
               "Tác giả tính toán từ b1_loi_suat.csv và b1_bang7.csv.")


def hinh_4_10(plt, ctx):
    K = pd.read_csv(PROC / "b2_h3.csv")
    pn = len(pd.read_csv(PROC / "b1_loi_suat.csv")) / 10.0
    ten = {"RQ3.1": "RQ3.1: A − Buy-and-hold", "RQ3.2_ma": "RQ3.2: A − MA 10", "RQ3.2_vol": "RQ3.2: A − Volatility"}
    fig, ax = plt.subplots(figsize=(8.8, 2.8))
    for i, r in K.iterrows():
        d, se = r["delta_sharpe_ngay"] * np.sqrt(pn), r["se_hac"] * np.sqrt(pn)
        ax.plot([d - 1.96 * se, d + 1.96 * se], [i, i], color=MAU["A_logistic"], lw=2.4, solid_capstyle="round")
        ax.scatter([d], [i], s=60, color="white", edgecolor=MAU["A_logistic"], lw=2, zorder=3)
        ax.text(0.99, i, f"Δ = {so(r['delta_sharpe_nam'], 3, dau=True)}   p_C = {so(r['p_C'], 3)}   p_A = {so(r['p_A'], 3)}",
                transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=8.6)
    ax.axvline(0, color=XAU, lw=1.2, ls="--")
    ax.set_yticks(range(len(K)), [ten[s] for s in K["so_sanh"]])
    ax.invert_yaxis()
    ax.set_xlabel("Chênh lệch Sharpe năm hóa sau phí (khoảng tin cậy 95%, sai số chuẩn HAC)")
    truc_vn(ax, "x")
    return luu(fig, "4.10", "delta_sharpe", "Chênh lệch Sharpe sau phí của tầng 2 (A) so với các mốc, kèm khoảng tin cậy 95% "
                                            "(mọi khoảng đều chứa 0)", "Tác giả tính toán từ b2_h3.csv.")

# ------------------------------------------------------------------------------------------------------ sơ đồ phương pháp
# Ba sơ đồ dưới đây không đọc dữ liệu: chúng vẽ lại thiết kế ở Chương 2–3 (bổ sung 10/12/2026 theo yêu cầu trực quan hóa
# mô hình học máy của GVHD). Mọi giá trị ghi trên hình (λ = 5/3, |t_HAC| ≥ 1,96, 21 phiên, 119 mốc) lấy từ văn bản khóa luận.
DAI = {"t1": ("#eef4fc", "#1f5fae"), "t2": ("#fdf1ea", "#b4531c"), "kt": ("#eef7f0", "#2e7d4f"), "vao": ("#f3f3f3", "#444444")}


def _so_do(ax):
    """Các hàm vẽ dùng chung cho sơ đồ: dải nền, hộp, mũi tên."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    def nen(x, y, w, h, loai, chu, phai=False):
        fc, mau = DAI[loai]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec="none"))
        if chu:
            ax.text(x + w - 0.13 if phai else x + 0.13, y + h - 0.07, chu, fontsize=8.8, color=mau, weight="bold",
                    va="top", ha="right" if phai else "left")

    def hop(x, y, w, h, td, dong, mau, fs=8.8, fs2=7.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=mau,
                                    lw=1.5))
        ax.text(x + w / 2, y + h - 0.11, td, ha="center", va="top", fontsize=fs, weight="bold", color=CHU)
        if dong:
            ax.text(x + w / 2, y + h - 0.38, dong, ha="center", va="top", fontsize=fs2, color=XAM, linespacing=1.35)
        return (x, y, w, h)

    def mui(a, b, mau=XAM, ls="-", cong=0.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.2, color=mau, ls=ls,
                                     connectionstyle=f"arc3,rad={cong}", shrinkA=0, shrinkB=0))

    return nen, hop, mui


def hinh_3_3(plt, ctx):
    fig, ax = plt.subplots(figsize=(11, 6.0))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6.0)
    ax.axis("off")
    nen, hop, mui = _so_do(ax)
    R = lambda b: (b[0] + b[2], b[1] + b[3] / 2)  # noqa: E731
    L = lambda b: (b[0], b[1] + b[3] / 2)  # noqa: E731
    T = lambda b: (b[0] + b[2] / 2, b[1] + b[3])  # noqa: E731
    B = lambda b: (b[0] + b[2] / 2, b[1])  # noqa: E731
    nen(0.05, 1.15, 2.40, 4.80, "vao", "Đầu vào tại cuối phiên t")
    nen(2.55, 3.70, 8.40, 2.25, "t1", "Tầng 1 – nhận diện trực tuyến không giám sát")
    nen(2.55, 1.15, 8.40, 2.45, "t2", "Tầng 2 – học có giám sát (walk-forward)", phai=True)
    nen(0.05, 0.05, 10.9, 1.00, "kt", "Chiến lược")
    G = "#444444"
    r = hop(0.25, 4.35, 2.0, 0.90, "Lợi suất vượt r(t)", "VN-Index trừ lãi suất\nphi rủi ro", G)
    vm = hop(0.25, 2.50, 2.0, 0.90, "7 biến vĩ mô", "Mỹ, Hang Seng, USD/VND,\nVN 1 năm; trễ một phiên", G, fs2=7.0)
    br = hop(0.25, 1.28, 2.0, 0.90, "Độ rộng F1–F7", "panel HOSE\nchỉ phiên bản B", G)
    hm = hop(2.75, 4.92, 4.65, 0.70, "Gaussian HMM · Student-t HMM", r"xác suất lọc $\hat{\xi}_{t|t}$ theo (2.5)–(2.6)",
             MAU["t_hmm"])
    hs = hop(7.80, 4.92, 2.95, 0.70, "Tín hiệu HMM", r"Bear khi $\hat{\xi}_{t|t}$(Bear) > 0,5", MAU["t_hmm"])
    ft = hop(2.75, 3.85, 1.95, 0.85, "Feature giá", "DD (halflife 10)\nSortino (halflife 20, 60)", MAU["gauss_hmm"],
             fs2=7.0)
    jm = hop(5.20, 3.85, 2.20, 0.85, "Jump Model trực tuyến", "Θ cố định giữa hai mốc\n(2.10), λ = 5/3", MAU["jump"],
             fs2=7.0)
    st = hop(7.80, 3.85, 2.95, 0.85, r"Tín hiệu Jump Model $\hat{s}(t)$", "mốc so sánh của RQ1 và RQ2.1", MAU["jump"])
    mui((r[0] + r[2], r[1] + 0.62), L(hm), cong=-0.15)
    mui((r[0] + r[2], r[1] + 0.25), L(ft), cong=0.15)
    mui(R(hm), L(hs))
    mui(R(ft), L(jm))
    mui(R(jm), L(st))
    xanh = MAU["A_logistic"]
    lo = hop(2.75, 2.50, 1.45, 0.82, "Lọc vĩ mô", "|t_HAC| ≥ 1,96", xanh)
    nh = hop(5.20, 2.50, 2.20, 0.82, "Nhãn mục tiêu y(t)", "Jump Model trên dữ liệu\nhuấn luyện của mốc", MAU["jump"],
             fs2=7.0)
    vv = hop(7.80, 2.50, 2.95, 0.82, "Chọn trên đoạn V", "h: BAC cao nhất; θ: BAC cao nhất,\nbáo động giả ≤ Jump Model",
             "#9c9c9c", fs2=7.0)
    f2 = hop(2.75, 1.28, 1.95, 0.90, "Ghép feature", "giá, vĩ mô đã lọc,\nbreadth; z-score", xanh, fs2=7.0)
    lg = hop(5.20, 1.28, 2.20, 0.90, "Hồi quy logistic L1", "p(t) theo (2.11)–(2.12)\nC chọn bằng CV, 1-SE", xanh, fs2=7.0)
    lm = hop(7.80, 1.28, 1.35, 0.90, "Làm mượt", r"EWM, $\tilde{p}(t)$", xanh)
    ng = hop(9.40, 1.28, 1.35, 0.90, "Tín hiệu", "Bear khi\n" + r"$\tilde{p}(t) > \theta$", xanh)
    mui(R(vm), L(lo))
    mui(R(br), L(f2))
    mui(B(lo), (lo[0] + lo[2] / 2, f2[1] + f2[3]))
    mui((4.45, ft[1]), (4.45, f2[1] + f2[3]))
    mui(B(jm), T(nh), mau=MAU["jump"], ls="--")
    mui(B(nh), T(lg), mau=MAU["jump"], ls="--")
    mui(R(f2), L(lg))
    mui(R(lg), L(lm))
    mui(R(lm), L(ng))
    mui((lm[0] + lm[2] / 2, vv[1]), T(lm), mau="#9c9c9c", ls=":")
    mui((ng[0] + ng[2] / 2, vv[1]), T(ng), mau="#9c9c9c", ls=":")
    cl = hop(5.20, 0.17, 5.55, 0.66, "Bull: nắm VN-Index · Bear: tiền mặt hưởng rf",
             "tín hiệu cuối phiên t, giao dịch tại đóng cửa phiên t+1", TOT, fs=8.4, fs2=7.0)
    mui(B(ng), (ng[0] + ng[2] / 2, cl[1] + cl[3]), mau=xanh)
    ax.text(5.5, -0.10, "Đường đứt nét cam: nhãn Jump Model chỉ làm nhãn huấn luyện, không làm feature. Đường chấm xám: h chọn "
            "một lần tại mốc 31/12/2015; θ chọn lại trên V ở mỗi mốc.\nƯớc lượng lại mỗi 21 phiên (119 mốc OOS); giữa hai mốc, "
            "Θ, bộ biến vĩ mô, thống kê z-score, hệ số logistic và θ giữ cố định.", ha="center", va="top", fontsize=7.4,
            color=XAM, style="italic", linespacing=1.5)
    return luu(fig, "3.3", "kien_truc_hai_tang", "Kiến trúc khung nhận diện hai tầng", "Tác giả xây dựng.")


def hinh_3_4(plt, ctx):
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 4.9))
    ax.set_xlim(0, 11)
    ax.set_ylim(0.3, 5.2)
    ax.axis("off")

    def o(xc, yc, w, h, td, dong, mau, fc="white", ls="-"):
        ax.add_patch(FancyBboxPatch((xc - w / 2, yc - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc,
                                    ec=mau, lw=1.4, ls=ls))
        ax.text(xc, yc + 0.13, td, ha="center", va="center", fontsize=8.2, weight="bold", color=CHU)
        ax.text(xc, yc - 0.17, dong, ha="center", va="center", fontsize=7.0, color=XAM)
        return (xc - w / 2, yc - h / 2, w, h)

    def mui(a, b, mau, ls="-", cong=0.0):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.2, color=mau, ls=ls,
                                     connectionstyle=f"arc3,rad={cong}", shrinkA=0, shrinkB=0))

    cx = {"t−1": 3.35, "t": 5.35, "t+1": 7.35, "t+2": 9.35}
    for y, td, dong, loai in ((4.25, "Biến vĩ mô", "Mỹ, Hang Seng, USD/VND,\nlợi suất VN 1 năm", "vao"),
                              (3.25, "Thị trường Việt Nam", "VN-Index, panel HOSE", "vao"),
                              (2.25, "Detector", "tầng 1 và tầng 2", "t1"),
                              (1.25, "Chiến lược", "vị thế chỉ số – tiền mặt", "kt")):
        fc, mau = DAI[loai]
        ax.add_patch(FancyBboxPatch((0.05, y - 0.45), 10.9, 0.9, boxstyle="round,pad=0,rounding_size=0.06", fc=fc,
                                    ec="none"))
        ax.text(0.2, y + 0.12, td, fontsize=8.6, weight="bold", color=mau, va="center")
        ax.text(0.2, y - 0.2, dong, fontsize=6.9, color=XAM, va="center", linespacing=1.25)
    for k, x in cx.items():
        ax.text(x, 4.92, f"Phiên {k}", ha="center", va="center", fontsize=8.8, weight="bold", color=CHU)
        ax.plot([x - 0.95] * 2, [0.78, 4.78], color="#cccccc", lw=0.6, ls=":")
    ax.plot([cx["t+2"] + 0.95] * 2, [0.78, 4.78], color="#cccccc", lw=0.6, ls=":")
    W, H = 1.75, 0.62
    v0 = o(cx["t−1"], 4.25, W, H, "Giá trị ngày t−1", "đã công bố trước phiên t", XAM)
    v1 = o(cx["t"], 4.25, W, H, "Giá trị ngày t", "chưa có tại phiên t", "#bbbbbb", fc="#fafafa", ls="--")
    vn = o(cx["t"], 3.25, W, H, "Đóng cửa phiên t", "r(t), F1–F7(t)", "#444444")
    dt = o(cx["t"], 2.25, W, H, "Tín hiệu s(t)", "dữ liệu đến hết phiên t", MAU["A_logistic"])
    dt1 = o(cx["t+1"], 2.25, W, H, "Tín hiệu s(t+1)", "dùng giá trị vĩ mô ngày t", "#bbbbbb", fc="#fafafa", ls="--")
    k1 = o(cx["t+1"], 1.25, W, H, "Khớp lệnh", "giá đóng cửa phiên t+1", TOT)
    k2 = o(cx["t+2"], 1.25, W, H, "Vị thế mới", "hưởng lợi suất phiên t+2", TOT)
    mui((v0[0] + v0[2] * 0.75, v0[1]), (dt[0], dt[1] + dt[3] * 0.75), TOT, cong=0.12)
    mui((vn[0] + vn[2] / 2, vn[1]), (dt[0] + dt[2] / 2, dt[1] + dt[3]), TOT)
    mui((v1[0] + v1[2], v1[1] + v1[3] / 2), (dt1[0] + dt1[2] * 0.75, dt1[1] + dt1[3]), "#9c9c9c", ls="--", cong=-0.3)
    mui((dt[0] + dt[2] * 0.75, dt[1]), (k1[0], k1[1] + k1[3] / 2), MAU["A_logistic"], cong=0.3)
    mui((k1[0] + k1[2], k1[1] + k1[3] / 2), (k2[0], k2[1] + k2[3] / 2), TOT)
    ax.text(5.5, 0.62, "Mỹ đóng cửa vào rạng sáng hôm sau theo giờ Việt Nam và Hang Seng đóng cửa sau phiên Việt Nam, nên giá trị "
            "ngày t chỉ được dùng cho phiên Việt Nam t+1;\nUSD/VND và lợi suất 1 năm của Việt Nam cũng được lấy trễ một phiên "
            "(mục 3.3, quy tắc 4 ở mục 3.2.7). Ô viền nét đứt: thông tin chưa được dùng tại phiên t.", ha="center",
            va="top", fontsize=7.1, color=XAM, style="italic", linespacing=1.5)
    return luu(fig, "3.4", "dong_thoi_gian", "Dòng thời gian thông tin, tín hiệu và giao dịch", "Tác giả xây dựng.")


def hinh_pla_1(plt, ctx):
    from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    tim, cam = MAU["t_hmm"], MAU["jump"]

    def nut(x, y, chu, an, mau, r=0.36):
        if an:
            ax.add_patch(Circle((x, y), r, fc="white", ec=mau, lw=1.6))
        else:
            ax.add_patch(FancyBboxPatch((x - r, y - r * 0.8), 2 * r, 1.6 * r, boxstyle="round,pad=0,rounding_size=0.06",
                                        fc="#f3f3f3", ec="#444444", lw=1.4))
        ax.text(x, y, chu, ha="center", va="center", fontsize=10.5, color=CHU)

    def mui(a, b, mau):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.2, color=mau, shrinkA=0, shrinkB=0))

    for x0, loai, td in ((0.05, "t1", "(a) HMM – mô hình xác suất"), (5.55, "t2", "(b) Jump Model – bài toán tối ưu")):
        fc, mau = DAI[loai]
        ax.add_patch(FancyBboxPatch((x0, 0.05), 5.4, 4.5, boxstyle="round,pad=0,rounding_size=0.08", fc=fc, ec="none"))
        ax.text(x0 + 0.15, 4.47, td, fontsize=9.2, color=mau, weight="bold", va="top")
    xs = (1.05, 2.75, 4.45)
    ki = ("t-1", "t", "t+1")
    for x, k in zip(xs, ki):
        nut(x, 3.25, rf"$s_{{{k}}}$", True, tim)
        nut(x, 1.85, rf"$r_{{{k}}}$", False, tim)
        mui((x, 3.25 - 0.36), (x, 1.85 + 0.29), tim)
    for a, b in zip(xs[:-1], xs[1:]):
        mui((a + 0.36, 3.25), (b - 0.36, 3.25), tim)
        ax.text((a + b) / 2, 3.42, r"$p_{ij}$", ha="center", va="bottom", fontsize=9, color=tim)
    ax.text(0.25, 2.55, r"$\mu_{s_t}+\sigma_{s_t}\varepsilon_t$", fontsize=8.4, color=tim, ha="left", va="center")
    for y, s in ((1.08, r"Cạnh = xác suất: $P(s_t=j\mid s_{t-1}=i)=p_{ij}$; $\varepsilon_t$ chuẩn hoặc t chuẩn hóa (2.4)"),
                 (0.72, r"Suy luận trực tuyến: xác suất lọc $\hat{\xi}_{t|t}$ theo (2.5)–(2.6)"),
                 (0.36, "Ước lượng: cực đại log-likelihood (2.7) bằng BFGS")):
        ax.text(2.75, y, s, ha="center", va="center", fontsize=7.4, color=XAM)
    xb = tuple(x + 5.5 for x in xs)
    for x, k in zip(xb, ki):
        nut(x, 3.25, rf"$s_{{{k}}}$", True, cam)
        nut(x, 1.85, rf"$x_{{{k}}}$", False, cam)
        ax.plot([x, x], [3.25 - 0.36, 1.85 + 0.29], color=cam, lw=1.3)
    for (a, b), s in zip(zip(xb[:-1], xb[1:]), (r"$\lambda\,\mathbf{1}\{s_{t-1}\neq s_t\}$",
                                                 r"$\lambda\,\mathbf{1}\{s_t\neq s_{t+1}\}$")):
        ax.plot([a + 0.36, b - 0.36], [3.25, 3.25], color=cam, lw=1.3, ls="--")
        ax.text((a + b) / 2, 3.70, s, ha="center", va="bottom", fontsize=8.6, color=cam)
    ax.text(5.72, 2.55, r"$\ell(x_t,\theta_{s_t})$", fontsize=8.4, color=cam, ha="left", va="center")
    for y, s in ((1.08, r"Cạnh = chi phí trong (2.8): $\ell(x,\theta)=\frac{1}{2}\|x-\theta\|_2^2$, phạt λ mỗi lần đổi trạng thái"),
                 (0.72, r"Suy luận trực tuyến: đệ quy $d_t$ theo (2.10), Bear khi $d_t>0$"),
                 (0.36, "Ước lượng: coordinate descent, quy hoạch động (2.9)")):
        ax.text(8.25, y, s, ha="center", va="center", fontsize=7.4, color=XAM)
    ax.text(5.5, -0.12, "Nút tròn: trạng thái ẩn (Bull/Bear); nút vuông: quan sát (lợi suất ở HMM, vector feature ở Jump Model).\n"
            "Mũi tên ở (a) biểu diễn phụ thuộc xác suất; cạnh ở (b) không mang xác suất mà là các số hạng của hàm mục tiêu.",
            ha="center", va="top", fontsize=7.2, color=XAM, style="italic", linespacing=1.5)
    return luu(fig, "PLA.1", "hmm_jump_do_thi", "HMM và Jump Model biểu diễn dưới dạng đồ thị theo thời gian",
               "Tác giả xây dựng.")



HINH = {"2.1": hinh_2_1, "3.1": hinh_3_1, "3.2": hinh_3_2, "3.3": hinh_3_3, "3.4": hinh_3_4,
        "4.1": hinh_4_1, "4.2": hinh_4_2, "4.3": hinh_4_3, "4.4": hinh_4_4,
        "4.5": hinh_4_5, "4.6": hinh_4_6, "4.7": hinh_4_7, "4.8": hinh_4_8, "4.9": hinh_4_9, "4.10": hinh_4_10,
        "PL4.1": hinh_pl4_1, "PL4.2": hinh_pl4_2, "PL4.3": hinh_pl4_3, "PLA.1": hinh_pla_1}
CAN_OOS = {"4.4", "4.5", "4.6", "4.7"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--chi", nargs="*", default=None, help="chỉ vẽ các hình này, ví dụ 4.5 4.9 PL4.2")
    a = ap.parse_args(argv)
    plt = _plt()
    chon = a.chi or list(HINH)
    ctx = {}
    if CAN_OOS & set(chon):
        ctx["R"], ctx["lab"], ctx["close"] = du_lieu_oos()
    out = [HINH[k](plt, ctx) for k in chon]
    if a.chi is None:
        dong = ["# Chú thích hình (tên đặt dưới hình trong Word)", ""]
        for k in HINH:
            if k in CHU_THICH:
                dong += [f"**Hình {k.replace('.', '.')}. {CHU_THICH[k][0]}**", f"Nguồn: {CHU_THICH[k][1]}", ""]
        (RA / "chu_thich.md").write_text("\n".join(dong), encoding="utf-8")
    print("\n".join(str(p.relative_to(GOC)) for p in out))


if __name__ == "__main__":
    main()
