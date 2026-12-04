"""E3–E4 – Độ nhạy của RQ1, RQ2 trên OOS và bảng giữ biến vĩ mô; vẽ hình E1–E4 (Proposal 6.2, 8.1; kế hoạch E3, E4).

Chỉ đọc đầu ra R2, R3 (đã kiểm SHA-256 với nhật ký như E1–E2) và chấm lại theo các quy tắc của e1_e2_cham_oos.py.
Không ước lượng tham số nào trên OOS; mọi biến thể đã liệt kê trong Proposal 6.2 và kế hoạch E3 trước khi chạy OOS.

E3 – biến thể của RQ2.1 (A logistic so với Jump Model online) và RQ2.2 (B logistic so với A' logistic):
  - nhãn LT: (15, 15) chính; (20, 20), (10, 10), (20, 15), (20, 10), (15, 10);
  - cửa sổ báo động giả 10 và 40;
  - họ rf, xgb (RQ2.1: A_ho so với Jump; RQ2.2: B_ho so với A'_ho); A0 và A_bo08 so với Jump;
  - λ nhãn ∈ {5, 15, 50, 150, 500}: A logistic và Jump Model online cùng λ (m1_do_nhay_lambda.csv);
  - bỏ pha cuối chưa xác nhận của nhãn LT;
  - mô tả: HMM ở ngưỡng 0,6 và 0,7; đường đánh đổi độ trễ – báo động giả theo ngưỡng 0,05–0,95 (tầng 2, HMM) và theo λ
    (Jump Model online).
  - V = 252 không chạy lại trên OOS (Huy, 03/12/2026): ghi vào hạn chế.
E4 – tỷ lệ số mốc refit mỗi biến vĩ mô được giữ (fit đến τ), toàn mẫu và theo giai đoạn con của τ; trung vị t_HAC.
Hình (hinh/): e1_vnindex_tin_hieu.png, e2_do_tre_tung_dot.png, e3_danh_doi_oos.png, e4_vi_mo.png.
Chạy: python scripts/e3_e4_do_nhay.py
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e1_e2_cham_oos as e  # noqa: E402
import metric as mt  # noqa: E402
from mo_phong import PROC  # noqa: E402

GOC = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HINH = GOC / "hinh"
BO_LOC = ("lt15_15", "lt20_20", "lt10_10", "lt20_15", "lt20_10", "lt15_10")
LAM = (5, 15, 50, 150, 500)
NGUONG = np.round(np.arange(0.05, 0.951, 0.05), 2)
VI_MO = ("vm1_dgs2_d", "vm2_slope", "vm3_slope_d", "vm4_vix_dl", "vm5_vn1y_d", "vm6_usdvnd_dl", "vm7_hsi_dl")
# màu theo bảng categorical đã kiểm định của skill dataviz (thứ tự cố định)
MAU = {"A_logistic": "#257de0", "jump": "#f47230", "gauss_hmm": "#00b894", "lt_online": "#f2a600"}
TEN = {"A_logistic": "Tầng 2 (A, logistic)", "jump": "Jump Model online", "gauss_hmm": "Gaussian HMM",
       "lt_online": "LT online"}


# ------------------------------------------------------------------------------------------------------ chấm một cặp
def fa_nam(sig, lab, window, phien_nam):
    fa, _ = mt.false_alarms(np.asarray(sig, int), np.asarray(lab, int), window)
    return len(fa) / ((len(sig) - window) / phien_nam)


def tre_cac_dot(sig, dots):
    out = []
    for d in dots:
        if d["vat_moc"]:
            continue
        x, _ = e.tre_mot_dot(np.asarray(sig, int), d["bat_dau"], d["ket_thuc"])
        out.append(x)
    return out


def cham_cap(sig_a, sig_b, lab_full, idx, window, phien_nam):
    lab = lab_full.reindex(idx).to_numpy(int)
    dots = e.dot_bear_oos(lab_full, idx)
    k, n, p = e.sign_test_tre(tre_cac_dot(sig_a, dots), tre_cac_dot(sig_b, dots))
    fa_a, fa_b = fa_nam(sig_a, lab, window, phien_nam), fa_nam(sig_b, lab, window, phien_nam)
    return {"k_nhanh_hon": k, "n": n, "p_sign": p, "fa_nam_thach_thuc": fa_a, "fa_nam_moc": fa_b,
            "dieu_kien_fa": bool(fa_a <= fa_b), "dat": bool(p <= 0.05 and fa_a <= fa_b)}


def bang_do_nhay(S, Lam, proc, idx, phien_nam):
    rows = []
    lab_main, cens_main = e.doc_nhan(proc, "lt15_15")

    def add(gt, bien_the, a, b, lab_full=lab_main, ix=idx, window=e.WINDOW, SA=None, SB=None):
        sa = (SA if SA is not None else S[a]).reindex(ix).to_numpy(int)
        sb = (SB if SB is not None else S[b]).reindex(ix).to_numpy(int)
        rows.append({"cau_hoi": gt, "bien_the": bien_the, "thach_thuc": a, "moc": b,
                     **cham_cap(sa, sb, lab_full, ix, window, phien_nam)})

    for gt, (a, b) in e.CAP.items():
        for bl in BO_LOC:
            add(gt, f"nhan {bl}" + (" (chính)" if bl == "lt15_15" else ""), a, b, lab_full=e.doc_nhan(proc, bl)[0])
        for w in (10, 40):
            add(gt, f"cua_so {w}", a, b, window=w)
        giu = idx[(cens_main.reindex(idx) == 0).to_numpy()]
        add(gt, "bo pha cuoi chua xac nhan", a, b, ix=giu)
    for ho in ("rf", "xgb"):
        add("RQ2.1", f"ho {ho}", f"A_{ho}", "jump")
        add("RQ2.2", f"ho {ho}", f"B_{ho}", f"A'_{ho}")
    add("RQ2.1", "A0 (khong vi mo)", "A0_logistic", "jump")
    add("RQ2.1", "A_bo08", "A_bo08_logistic", "jump")
    for lam in LAM:
        add("RQ2.1", f"lambda {lam}", f"A_logistic_lam{lam}", f"jump_lam{lam}",
            SA=Lam[f"A_logistic_lam{lam}"].astype(int), SB=Lam[f"jump_lam{lam}"].astype(int))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------ mô tả
def hmm_nguong(T, lab_full, idx, phien_nam):
    rows = []
    lab = lab_full.reindex(idx).to_numpy(int)
    dots = e.dot_bear_oos(lab_full, idx)
    for ten in ("gauss_hmm", "t_hmm"):
        for ng in (0.5, 0.6, 0.7):
            sig = (T[f"{ten}_prob"].reindex(idx) > ng).to_numpy(int)
            tre = tre_cac_dot(sig, dots)
            d = [x for x in tre if x is not None]
            rows.append({"mo_hinh": ten, "nguong": ng, "do_tre_trung_vi": float(np.median(d)) if d else np.nan,
                         "so_bo_lo": sum(x is None for x in tre), "false_alarm_nam": fa_nam(sig, lab, e.WINDOW, phien_nam),
                         "bac": mt.balanced_accuracy(sig, lab)})
    return pd.DataFrame(rows)


def duong_danh_doi(prob_cols, Lam, S, lab_full, idx, phien_nam):
    """Điểm (báo động giả/năm, độ trễ trung vị, bỏ lỡ) theo ngưỡng cố định trên OOS; Jump Model theo λ."""
    lab = lab_full.reindex(idx).to_numpy(int)
    dots = e.dot_bear_oos(lab_full, idx)
    rows = []

    def diem(mo_hinh, tham_so, sig):
        tre = tre_cac_dot(sig, dots)
        d = [x for x in tre if x is not None]
        rows.append({"mo_hinh": mo_hinh, "tham_so": tham_so, "fa_nam": fa_nam(sig, lab, e.WINDOW, phien_nam),
                     "do_tre_trung_vi": float(np.median(d)) if d else np.nan, "so_bo_lo": sum(x is None for x in tre),
                     "ty_le_bear": float(np.mean(sig)), "so_lan_doi": int(np.abs(np.diff(sig)).sum())})

    for ten, p in prob_cols.items():
        for ng in NGUONG:
            diem(ten, float(ng), (p.reindex(idx) > ng).to_numpy(int))   # cùng quy tắc p > ngưỡng như m1, t1
    diem("jump", 5 / 3, S["jump"].to_numpy(int))
    for lam in LAM:
        diem("jump", float(lam), Lam[f"jump_lam{lam}"].reindex(idx).to_numpy(int))
    return pd.DataFrame(rows)


def bang_vi_mo(moc):
    rows = []
    for pb in ("A", "A'", "B", "A_bo08", "A0"):
        d = moc[(moc["phien_ban"] == pb) & (moc["ho"] == "logistic")].copy()
        if d.empty:
            continue
        d["tau"] = pd.to_datetime(d["tau"])
        giu = d["vi_mo_T"].fillna("").str.split(";")
        th = d["t_hac_T"].apply(lambda s: json.loads(s) if isinstance(s, str) and s.startswith("{") else {})
        for v in VI_MO:
            k = giu.apply(lambda L: v in L)
            r = {"phien_ban": pb, "bien": v, "so_moc": len(d)}
            for gd in e.GIAI_DOAN:                       # giai đoạn con theo ngày τ của mốc refit
                if gd == "2016_2022":
                    m = d["tau"] < pd.Timestamp("2023-01-01")
                elif gd == "2023_2025":
                    m = d["tau"] >= pd.Timestamp("2023-01-01")
                else:
                    m = pd.Series(True, index=d.index)
                r[f"ty_le_giu_{gd}"] = float(k[m].mean()) if m.any() else np.nan
            tv = th.apply(lambda x: x.get(v, np.nan)).astype(float)
            r["t_hac_trung_vi"] = float(tv.median())
            rows.append(r)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------------ hình
def ve_hinh(S, T, close, lab_full, B5, DD, moc, idx, B4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    HINH.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666",
                         "ytick.color": "#666666", "axes.grid": False})
    out = []
    lab = lab_full.reindex(idx)
    # Hình 1: VN-Index, vùng Bear theo LT, tín hiệu online
    fig, ax = plt.subplots(2, 1, figsize=(10, 5.6), sharex=True, gridspec_kw={"height_ratios": [3, 1.6], "hspace": .08})
    c = close.reindex(idx)
    ax[0].plot(idx, c, color="#191919", lw=1)
    for s, t in mt.bear_episodes(lab.to_numpy(int)):
        for a_ in ax:
            a_.axvspan(idx[s], idx[t], color="#e6e6e6", lw=0, zorder=0)
    ax[0].set_yscale("log")
    ax[0].set_ylabel("VN-Index (thang log)")
    ax[0].set_title("VN-Index 2016–2025, vùng Bear theo nhãn LT (15%, 15%) và tín hiệu Bear online", loc="left", fontsize=11)
    ten = ["A_logistic", "jump", "gauss_hmm", "lt_online"]
    for i, k in enumerate(ten):
        y = len(ten) - 1 - i
        sig = S[k].to_numpy(int)
        for s, t in mt.bear_episodes(sig):
            ax[1].fill_between([idx[s], idx[t]], y + .15, y + .85, color=MAU[k], lw=0)
    ax[1].set_yticks([len(ten) - 1 - i + .5 for i in range(len(ten))], [TEN[k] for k in ten])
    ax[1].tick_params(axis="y", length=0)
    ax[1].set_ylim(0, len(ten))
    ax[1].xaxis.set_major_locator(mdates.YearLocator())
    ax[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax[1].spines["left"].set_visible(False)
    fig.text(0.01, 0.01, "Nền xám: đợt Bear theo nhãn LT. Thanh màu: ngày mô hình báo Bear.", fontsize=8.5, color="#666666")
    p = HINH / "e1_vnindex_tin_hieu.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    out.append(p)
    # Hình 2: độ trễ từng đợt
    use = B5[~B5["vat_moc_Q007"]].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    nhan = [str(d)[:7] for d in use["ngay_bear_dau"]]
    xmax = 0
    for j, k in enumerate(ten):
        v = use[f"{k}__tre"].to_numpy(float)
        xmax = max(xmax, np.nanmax(v))
        ax.scatter(v, np.arange(len(use)) + (j - 1.5) * 0.12, s=42, color=MAU[k], label=TEN[k], zorder=3,
                   edgecolor="white", linewidth=1.2)
    ax.set_yticks(range(len(use)), [f"Đợt {n}" for n in nhan])
    ax.invert_yaxis()
    ax.set_xlabel("Độ trễ phát hiện (phiên từ ngày Bear đầu tiên)")
    ax.set_xlim(-2, xmax + 5)
    ax.axvline(0, color="#cccccc", lw=1, zorder=0)
    ax.legend(frameon=False, ncol=2, fontsize=9, loc="lower right")
    ax.set_title("Độ trễ phát hiện từng đợt Bear OOS (đợt bị bỏ lỡ không có điểm)", loc="left", fontsize=11)
    p = HINH / "e2_do_tre_tung_dot.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    out.append(p)
    # Hình 3: đường đánh đổi
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    for k in ("A_logistic", "gauss_hmm"):
        d = DD[DD["mo_hinh"] == k].sort_values("tham_so")
        ax.plot(d["fa_nam"], d["do_tre_trung_vi"], color=MAU[k], lw=1.8, marker="o", ms=3.5, label=f"{TEN[k]}, ngưỡng 0,05–0,95")
        bl = d[d["so_bo_lo"] > 0]
        ax.scatter(bl["fa_nam"], bl["do_tre_trung_vi"], s=40, facecolor="white", edgecolor=MAU[k], zorder=4)
    d = DD[DD["mo_hinh"] == "jump"].sort_values("tham_so")
    ax.plot(d["fa_nam"], d["do_tre_trung_vi"], color=MAU["jump"], lw=1.8, marker="s", ms=5, label="Jump Model online, λ = 5/3 – 500")
    bl = d[d["so_bo_lo"] > 0]
    ax.scatter(bl["fa_nam"], bl["do_tre_trung_vi"], s=46, marker="s", facecolor="white", edgecolor=MAU["jump"], zorder=4)
    for _, r in d.iterrows():
        if not np.isfinite(r["do_tre_trung_vi"]):
            continue
        ghi = "λ=5/3" if abs(r["tham_so"] - 5 / 3) < 1e-9 else f"λ={r['tham_so']:.0f}"
        if r["so_bo_lo"] > 0:
            ghi += f" (bỏ lỡ {int(r['so_bo_lo'])} đợt)"
        ax.annotate(ghi, (r["fa_nam"], r["do_tre_trung_vi"]), textcoords="offset points", xytext=(7, -10),
                    fontsize=8, color="#666666")
    b = B4[B4["giai_doan"] == "toan_mau"].set_index("mo_hinh")
    for k, ten_k in (("ma", "MA 10"), ("vol", "Volatility"), ("lt_online", "LT online")):
        ax.scatter(b.loc[k, "false_alarm_nam"], b.loc[k, "do_tre_trung_vi"], s=34, color="#9c9c9c", zorder=4)
        ax.annotate(ten_k, (b.loc[k, "false_alarm_nam"], b.loc[k, "do_tre_trung_vi"]), textcoords="offset points",
                    xytext=(6, 4), fontsize=8.5, color="#666666")
    for k in ("A_logistic", "jump", "gauss_hmm"):
        ax.scatter(b.loc[k, "false_alarm_nam"], b.loc[k, "do_tre_trung_vi"], s=150, marker="*", color=MAU[k],
                   edgecolor="#191919", linewidth=.6, zorder=5)
    ax.scatter([], [], s=150, marker="*", color="white", edgecolor="#191919", label="Điểm vận hành chính")
    ax.set_xlabel("Báo động giả mỗi năm (cửa sổ 20 phiên)")
    ax.set_ylabel("Độ trễ trung vị (phiên)")
    ax.set_title("Đánh đổi độ trễ – báo động giả trên OOS 2016–2025\n(điểm rỗng: có đợt bị bỏ lỡ; điểm bỏ lỡ cả 5 đợt không vẽ)",
                 loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    p = HINH / "e3_danh_doi_oos.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    out.append(p)
    # Hình 4: biến vĩ mô được giữ theo mốc (phiên bản A)
    d = moc[(moc["phien_ban"] == "A") & (moc["ho"] == "logistic")].copy()
    d["tau"] = pd.to_datetime(d["tau"])
    M = np.array([[v in str(s).split(";") for s in d["vi_mo_T"]] for v in VI_MO], float)
    fig, ax = plt.subplots(figsize=(10, 2.8))
    from matplotlib.colors import ListedColormap
    ax.imshow(M, aspect="auto", cmap=ListedColormap(["#efefef", "#257de0"]), interpolation="nearest",
              extent=[mdates.date2num(d["tau"].iloc[0]), mdates.date2num(d["tau"].iloc[-1]), len(VI_MO) - .5, -.5])
    ax.set_yticks(range(len(VI_MO)), ["DGS2 (sai phân)", "T10Y2Y (mức)", "T10Y2Y (sai phân)", "VIX (log sai phân)",
                                      "VN1Y (sai phân)", "USD/VND (log sai phân)", "Hang Seng (log sai phân)"])
    ax.xaxis_date()
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_title("Biến vĩ mô được giữ tại từng mốc refit (phiên bản A, |t_HAC| ≥ 1,96; xanh = giữ)", loc="left", fontsize=11)
    p = HINH / "e4_vi_mo.png"
    fig.savefig(p, dpi=200, bbox_inches="tight")
    plt.close(fig)
    out.append(p)
    return out


def run(proc, kiem_sha=True, ve=True):
    proc = Path(proc)
    R = e.run(proc, kiem_sha=kiem_sha)
    S, idx, phien_nam = R["S"], R["S"].index, R["phien_nam"]
    if kiem_sha:
        import r1_chay_oos as r1
        rows = [json.loads(x["ghi_chu"])["sha256"] for x in
                __import__("csv").DictReader(open(GOC / r1.NHAT_KY, encoding="utf-8")) if x["che_do"] == "oos"]
        ghi = [h.get("m1_do_nhay_lambda.csv") for h in rows if h.get("m1_do_nhay_lambda.csv")]
        if not ghi or r1.sha256(proc / "m1_do_nhay_lambda.csv") != ghi[-1]:
            r1.dung_neu_loi(["m1_do_nhay_lambda.csv khác bản ghi OOS trong nhật ký"])
    Lam = pd.read_csv(proc / "m1_do_nhay_lambda.csv", parse_dates=["date"]).set_index("date").reindex(idx)
    T = pd.read_csv(proc / "t1_tin_hieu.csv", parse_dates=["date"]).set_index("date").reindex(idx)
    M = pd.read_csv(proc / "m1_tin_hieu.csv", parse_dates=["date"]).set_index("date").reindex(idx)
    moc = pd.read_csv(proc / "m1_moc.csv")
    lab_full, _ = e.doc_nhan(proc, "lt15_15")
    E3 = bang_do_nhay(S, Lam, proc, idx, phien_nam)
    H = hmm_nguong(T, lab_full, idx, phien_nam)
    DD = duong_danh_doi({"A_logistic": M["A_logistic_prob"], "gauss_hmm": T["gauss_hmm_prob"],
                         "t_hmm": T["t_hmm_prob"]}, Lam, S, lab_full, idx, phien_nam)
    E4 = bang_vi_mo(moc)
    hinh = []
    if ve:
        _, close = __import__("t1_walk_forward").load_returns(proc)
        hinh = ve_hinh(S, T, close, lab_full, R["B5"], DD, moc, idx, R["B4"])
    return {"E3": E3, "H": H, "DD": DD, "E4": E4, "hinh": hinh, "R": R}


def main(argv=None):
    argparse.ArgumentParser().parse_args(argv)
    import r1_chay_oos as r1
    t0 = time.time()
    X = run(PROC)
    f = {k: PROC / v for k, v in (("e3", "e3_do_nhay.csv"), ("h", "e3_hmm_nguong.csv"), ("dd", "e3_danh_doi.csv"),
                                    ("e4", "e4_vi_mo.csv"), ("l", "e3_e4_kiem_dinh.txt"))}
    X["E3"].to_csv(f["e3"], index=False)
    X["H"].to_csv(f["h"], index=False)
    X["DD"].to_csv(f["dd"], index=False)
    X["E4"].to_csv(f["e4"], index=False)
    E3 = X["E3"].copy()
    E3["ket_qua"] = E3.apply(lambda r: f"{r['k_nhanh_hon']}/{r['n']}, p = {r['p_sign']:.3f}, FA {r['fa_nam_thach_thuc']:.2f} "
                                       f"so với {r['fa_nam_moc']:.2f} → {'ĐẠT' if r['dat'] else 'không đạt'}", axis=1)
    L = [f"E3–E4 | {time.strftime('%Y-%m-%d %H:%M:%S')}",
         f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | {platform.platform()}", "",
         "E3 – Độ nhạy RQ2.1, RQ2.2 (trả lời chính: xem e2_kiem_dinh.txt)"]
    for gt in ("RQ2.1", "RQ2.2"):
        d = E3[E3["cau_hoi"] == gt]
        L.append(f"{gt}:")
        L += [f"  {r['bien_the']:<28} {r['thach_thuc']} vs {r['moc']}: {r['ket_qua']}" for _, r in d.iterrows()]
        L.append(f"  Số biến thể đạt: {int(d['dat'].sum())}/{len(d)}")
    L += ["", "HMM theo ngưỡng (mô tả):", X["H"].round(3).to_string(index=False), "",
          "V = 252: không chạy lại trên OOS (Huy, 03/12/2026); ghi vào hạn chế.", "",
          "E4 – Tỷ lệ mốc giữ biến vĩ mô (fit đến τ):",
          X["E4"].round(2).to_string(index=False), "",
          "Hình: " + ", ".join(str(p.relative_to(GOC)) for p in X["hinh"]),
          f"Thời gian chạy: {time.time() - t0:.1f} giây"]
    f["l"].write_text("\n".join(L) + "\n", encoding="utf-8")
    r1.ghi_nhat_ky("e3_e4_do_nhay.py", "danh_gia", {"bo_loc": BO_LOC, "lam": LAM, "cua_so": [10, 40]}, 0,
                   [f["e3"], f["dd"], f["e4"], *X["hinh"]],
                   dau_vao=[PROC / "t1_tin_hieu.csv", PROC / "m1_tin_hieu.csv", PROC / "m1_do_nhay_lambda.csv",
                            PROC / "m1_moc.csv", PROC / "l1_nhan_lt.csv"])
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:])
