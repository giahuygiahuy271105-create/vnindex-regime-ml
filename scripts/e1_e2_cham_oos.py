"""E1–E2 – Chấm tín hiệu OOS 2016–2025 theo nhãn LT, trả lời RQ2.1, RQ2.2 và bảng mô tả RQ1
(Proposal 5.2, 6.2; Q002, Q007, Q016).

Đầu vào (data/processed): t1_tin_hieu.csv, m1_tin_hieu.csv (đầu ra R2, R3), l1_nhan_lt.csv, d1/d2 (lợi suất cho volatility
20 phiên), f1_feature.csv (F1, F4 cho bảng RQ2.2). Trước khi chấm, script so SHA-256 của t1_tin_hieu.csv và m1_tin_hieu.csv
với dòng che_do = oos trong nhat_ky_chay.csv; lệch thì dừng.

Quy tắc (đã chốt 03/12/2026, trước khi tính metric):
  - Nhãn tham chiếu: LT (15, 15) toàn mẫu (ex-post, chỉ để chấm). Pha cuối chưa xác nhận chấm như nhãn đang gán; chỉ 20
    phiên cuối mẫu áp quy tắc "chưa xác định" của metric.false_alarms; bản bỏ cả pha cuối báo cáo làm độ nhạy.
  - Q007: đợt Bear bắt đầu trước 01/01/2016 không vào độ trễ, bỏ lỡ, sign test; vẫn vào BAC và báo động giả.
  - Đợt có tín hiệu đã bật tại ngày đỉnh (phiên trước ngày Bear đầu tiên): độ trễ = 0, flag_bat_san = True.
  - Tầng 1: HMM là Bear khi xác suất lọc > 0,5. Tầng 2: cột tín hiệu đã có trong m1_tin_hieu.csv.
  - "Mỗi năm" = số phiên OOS / 10 (số phiên trung bình mỗi năm dương lịch 2016–2025).
  - Báo động giả tách theo volatility 20 phiên tại t: top 20% của phân phối trong OOS (chỉ mô tả).
  - Giai đoạn con 2016–2022 và 2023–2025 chỉ cho Bảng 4. Sign test RQ2.1, RQ2.2 chỉ trên toàn mẫu.
  - RQ2.1: A logistic so với Jump Model online; RQ2.2: B logistic so với A' logistic. Sign test chính xác một phía; bỏ lỡ =
    chậm nhất; cùng bỏ lỡ = hòa; hòa nằm trong n và không tính là nhanh hơn. Đạt khi p <= 0,05 và báo động giả/năm OOS
    (cửa sổ 20) của bên thách thức không cao hơn.
  - Mức trả lời (Q016): CÓ khi đạt cả hai; KHÔNG khi điều kiện báo động giả không đạt; CHƯA ĐỦ BẰNG CHỨNG khi chỉ
    sign test không bác bỏ H0 (Q002: không bác bỏ H0 là chưa đủ bằng chứng).
  - RQ1 (Q016): Gaussian HMM, Student-t HMM, Jump Model trên OOS – chỉ mô tả (báo động giả, nhấp nháy, BAC, độ trễ
    từng đợt); phép thử trên mô phỏng S6–S7 là kiểm tra độ vững.
  - Bổ sung, không dùng để kết luận: Diebold–Mariano trên loss phân loại hằng ngày cân bằng theo lớp, sai số chuẩn HAC
    theo Newey & West (1994, tr. 634–635) như Q010 mục 4; sign test trên các đợt của nhãn LT (10, 10).
Chạy: python scripts/e1_e2_cham_oos.py
Đầu ra: e1_bang4.csv, e1_bang5_dot.csv, e1_kiem_dinh.txt, e2_kiem_dinh.txt, e2_h_b_breadth.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import metric as mt  # noqa: E402
from mo_phong import PROC  # noqa: E402
import t1_walk_forward as t1  # noqa: E402

OOS_TU, OOS_DEN = "2016-01-01", "2025-12-31"
GIAI_DOAN = {"toan_mau": (OOS_TU, OOS_DEN), "2016_2022": ("2016-01-01", "2022-12-31"),
             "2023_2025": ("2023-01-01", OOS_DEN)}
WINDOW = 20
NHAN_CHINH, NHAN_PHU = "lt15_15", "lt10_10"
TANG1 = {"gauss_hmm": ("gauss_hmm_prob", 0.5), "t_hmm": ("t_hmm_prob", 0.5), "jump": ("jump", None),
         "ma": ("ma", None), "vol": ("vol", None), "lt_online": ("lt_online", None), "luon_bull": ("luon_bull", None)}
PHIEN_BAN = ("A", "A'", "B", "A0", "A_bo08")
HO = ("logistic", "rf", "xgb")
CAP = {"RQ2.1": ("A_logistic", "jump"), "RQ2.2": ("B_logistic", "A'_logistic")}
RQ1 = ("gauss_hmm", "t_hmm", "jump")


def tra_loi(v):
    """Mức trả lời một câu hỏi con RQ2 (Q016)."""
    if v["dat"]:
        return "CÓ"
    return "KHÔNG" if not v["dieu_kien_fa"] else "CHƯA ĐỦ BẰNG CHỨNG"


# ------------------------------------------------------------------------------------------------------ đọc dữ liệu
def kiem_tra_sha(proc, goc):
    """So SHA-256 (16 ký tự đầu) của tín hiệu OOS với nhật ký; trả danh sách lỗi."""
    import r1_chay_oos as r1
    nk = os.path.join(goc, r1.NHAT_KY)
    loi = []
    rows = [r for r in csv.DictReader(open(nk, encoding="utf-8")) if r["che_do"] == "oos"]
    for f in ("t1_tin_hieu.csv", "m1_tin_hieu.csv"):
        ghi = [json.loads(r["ghi_chu"])["sha256"].get(f) for r in rows]
        ghi = [x for x in ghi if x]
        if not ghi:
            loi.append(f"nhật ký không có dòng oos cho {f}")
        elif r1.sha256(os.path.join(proc, f)) != ghi[-1]:
            loi.append(f"{f} khác bản ghi trong nhật ký (lần chạy OOS cuối)")
    return loi


def doc_tin_hieu(proc):
    T = pd.read_csv(os.path.join(proc, "t1_tin_hieu.csv"), parse_dates=["date"]).set_index("date")
    M = pd.read_csv(os.path.join(proc, "m1_tin_hieu.csv"), parse_dates=["date"]).set_index("date")
    S = {}
    for ten, (cot, nguong) in TANG1.items():
        S[ten] = (T[cot] > nguong).astype(int) if nguong is not None else T[cot].astype(int)
    for pb in PHIEN_BAN:
        for ho in HO:
            c = f"{pb}_{ho}"
            if c in M.columns:
                S[c] = M[c].astype(int)
    S = pd.DataFrame(S).loc[OOS_TU:OOS_DEN]
    if S.isna().any().any():
        raise ValueError("tín hiệu OOS có giá trị thiếu")
    return S


def doc_nhan(proc, bo_loc):
    L = pd.read_csv(os.path.join(proc, "l1_nhan_lt.csv"), parse_dates=["date"]).set_index("date")
    return L[f"bear_{bo_loc}"].astype(int), L[f"censored_{bo_loc}"].astype(int)


# ------------------------------------------------------------------------------------------------------ đợt Bear
def dot_bear_oos(nhan_full, idx):
    """Các đợt Bear trên đoạn idx; cờ vat_moc khi đợt đã bắt đầu trước phiên đầu của idx (Q007)."""
    lab = nhan_full.reindex(idx).to_numpy(int)
    truoc = nhan_full.loc[:idx[0]].iloc[:-1]
    dang_bear = bool(len(truoc)) and int(truoc.iloc[-1]) == 1
    out = []
    for s, e in mt.bear_episodes(lab):
        out.append({"bat_dau": s, "ket_thuc": e, "vat_moc": s == 0 and dang_bear})
    return out


def tre_mot_dot(sig, s, e):
    """(độ trễ hoặc None nếu bỏ lỡ, flag_bat_san). Bật sẵn = tín hiệu đã là Bear tại ngày đỉnh (phiên s-1)."""
    hit = np.flatnonzero(sig[s:e + 1] == 1)
    bat_san = s > 0 and sig[s - 1] == 1 and sig[s] == 1
    return (int(hit[0]) if len(hit) else None), bool(bat_san)


# ------------------------------------------------------------------------------------------------------ kiểm định
def sign_test_tre(tre_thach_thuc, tre_moc):
    """Sign test chính xác một phía: H1 = bên thách thức nhanh hơn. None = bỏ lỡ = chậm nhất; cùng bỏ lỡ = hòa.
    Hòa nằm trong n và không tính là nhanh hơn. Trả (k nhanh hơn, n, p)."""
    inf = float("inf")
    k = 0
    for a, b in zip(tre_thach_thuc, tre_moc):
        a = inf if a is None else a
        b = inf if b is None else b
        k += int(a < b)
    n = len(tre_thach_thuc)
    p = float(stats.binom.sf(k - 1, n, 0.5)) if n else float("nan")
    return k, n, p


def hac_se_trung_binh(d):
    """Sai số chuẩn HAC của trung bình chuỗi d: Bartlett, làm trắng AR(1), bước trễ tự động
    (Newey & West 1994, tr. 634–635, pt. 2.2; cùng quy trình Q010 mục 4, áp cho hồi quy lên hằng số)."""
    d = np.asarray(d, float)
    T = len(d)
    u = d - d.mean()
    if T < 10 or u.std() == 0:
        return float("nan")
    a = float((u[1:] @ u[:-1]) / (u[:-1] @ u[:-1]))
    hd = u[1:] - a * u[:-1]
    n = int(math.floor(4 * (T / 100) ** (2 / 9)))
    sig = np.array([(hd[j:] * hd[:len(hd) - j]).sum() / (T - 1) for j in range(n + 1)])
    s1 = 2 * np.sum(np.arange(1, n + 1) * sig[1:])
    s0 = sig[0] + 2 * np.sum(sig[1:])
    if not np.isfinite(s0) or s0 <= 0:
        return float("nan")
    m = int(math.floor(1.1447 * ((s1 / s0) ** 2) ** (1 / 3) * T ** (1 / 3)))
    S = hd @ hd / (T - 1)
    for j in range(1, m + 1):
        if j >= len(hd):
            break
        S += 2 * (1 - j / (m + 1)) * (hd[j:] @ hd[:len(hd) - j]) / (T - 1)
    S = S / (1 - a) ** 2                                      # tô màu lại
    return float(math.sqrt(S / T))


def loss_can_bang(sig, lab):
    """Loss phân loại hằng ngày cân bằng theo lớp: sai ở lớp c có trọng số T / (2 n_c); trung bình = 1 − BAC."""
    sig, lab = np.asarray(sig, int), np.asarray(lab, int)
    T, n1 = len(lab), int(lab.sum())
    n0 = T - n1
    w = np.where(lab == 1, T / (2 * n1), T / (2 * n0))
    return (sig != lab) * w


def diebold_mariano(sig_a, sig_b, lab):
    d = loss_can_bang(sig_a, lab) - loss_can_bang(sig_b, lab)
    se = hac_se_trung_binh(d)
    t = float(d.mean() / se) if se and np.isfinite(se) and se > 0 else float("nan")
    return {"d_tb": float(d.mean()), "se_hac": se, "t": t,
            "p_mot_phia_a_tot_hon": float(stats.norm.cdf(t)) if np.isfinite(t) else float("nan"),
            "p_hai_phia": float(2 * stats.norm.sf(abs(t))) if np.isfinite(t) else float("nan")}


# ------------------------------------------------------------------------------------------------------ chấm
def cham_mot_mo_hinh(sig_s, lab_s, dots, vol_cao, phien_nam, idx, window=WINDOW):
    """Metric toàn mẫu và theo giai đoạn con cho một tín hiệu."""
    sig, lab = sig_s.to_numpy(int), lab_s.to_numpy(int)
    fa, cens = mt.false_alarms(sig, lab, window)
    out = {}
    for gd, (a, b) in GIAI_DOAN.items():
        m = (idx >= pd.Timestamp(a)) & (idx <= pd.Timestamp(b))
        pos = np.flatnonzero(m)
        if len(pos) == 0:
            continue
        lo, hi = pos[0], pos[-1]
        n_phien = len(pos) - (window if hi == len(sig) - 1 else 0)   # trừ 20 phiên cuối mẫu khỏi mẫu số
        fa_g = [t for t in fa if lo <= t <= hi]
        cens_g = [t for t in cens if lo <= t <= hi]
        tre, bo_lo, bat_san = [], 0, 0
        for d in dots:
            if d["vat_moc"] or not (lo <= d["bat_dau"] <= hi):
                continue
            x, f = tre_mot_dot(sig, d["bat_dau"], d["ket_thuc"])
            bo_lo += x is None
            bat_san += f
            if x is not None:
                tre.append(x)
        so_dot = sum(1 for d in dots if not d["vat_moc"] and lo <= d["bat_dau"] <= hi)
        vc = vol_cao[lo:hi + 1]
        fa_cao = sum(1 for t in fa_g if vol_cao[t])
        out[gd] = {"so_dot": so_dot, "do_tre_trung_vi": float(np.median(tre)) if tre else np.nan,
                   "so_bo_lo": int(bo_lo), "so_bat_san": int(bat_san),
                   "false_alarm": len(fa_g), "false_alarm_nam": len(fa_g) / (n_phien / phien_nam),
                   "false_alarm_chua_xac_dinh": len(cens_g),
                   "false_alarm_nam_ke_ca_chua_xac_dinh": (len(fa_g) + len(cens_g)) / (len(pos) / phien_nam),
                   "false_alarm_vol_cao": fa_cao, "false_alarm_vol_thap": len(fa_g) - fa_cao,
                   "phien_vol_cao": int(vc.sum()),
                   "flicker_nam": int(np.abs(np.diff(sig[lo:hi + 1])).sum()) / (len(pos) / phien_nam),
                   "bac": mt.balanced_accuracy(sig[lo:hi + 1], lab[lo:hi + 1]),
                   "ty_le_bear": float(sig[lo:hi + 1].mean())}
    return out


def bang5(S, lab_full, idx):
    dots = dot_bear_oos(lab_full, idx)
    rows = []
    for d in dots:
        r = {"ngay_bear_dau": idx[d["bat_dau"]].date(), "ngay_ket_thuc": idx[d["ket_thuc"]].date(),
             "vat_moc_Q007": d["vat_moc"]}
        for c in S.columns:
            x, f = tre_mot_dot(S[c].to_numpy(int), d["bat_dau"], d["ket_thuc"])
            r[f"{c}__tre"] = x
            r[f"{c}__bat_san"] = f
        rows.append(r)
    return pd.DataFrame(rows), dots


def kiem_dinh_cap(B5, S, lab_s, chinh, moc, fa_nam):
    use = B5[~B5["vat_moc_Q007"]]
    tre_a = [None if pd.isna(x) else int(x) for x in use[f"{chinh}__tre"]]
    tre_b = [None if pd.isna(x) else int(x) for x in use[f"{moc}__tre"]]
    k, n, p = sign_test_tre(tre_a, tre_b)
    fa_ok = fa_nam[chinh] <= fa_nam[moc]
    dm = diebold_mariano(S[chinh].to_numpy(int), S[moc].to_numpy(int), lab_s.to_numpy(int))
    return {"thach_thuc": chinh, "moc": moc, "k_nhanh_hon": k, "n": n, "p_sign": p, "fa_nam_thach_thuc": fa_nam[chinh],
            "fa_nam_moc": fa_nam[moc], "dieu_kien_fa": bool(fa_ok), "dat": bool(p <= 0.05 and fa_ok),
            "tre_thach_thuc": tre_a, "tre_moc": tre_b, "dm": dm}


def bang_breadth(B5, F, idx):
    """RQ2.2: F1, F4 lớn nhất từ ngày đỉnh đến ngày A' phát hiện (hết đợt nếu A' bỏ lỡ); chênh lệch độ trễ A' − B; Spearman."""
    use = B5[~B5["vat_moc_Q007"]].reset_index(drop=True)
    rows = []
    for _, r in use.iterrows():
        s = idx.get_loc(pd.Timestamp(r["ngay_bear_dau"]))
        e = idx.get_loc(pd.Timestamp(r["ngay_ket_thuc"]))
        ta, tb = r["A'_logistic__tre"], r["B_logistic__tre"]
        den = e if pd.isna(ta) else s + int(ta)
        dinh = max(s - 1, 0)
        win = F.reindex(idx[dinh:den + 1])
        ta_ = np.inf if pd.isna(ta) else float(ta)
        tb_ = np.inf if pd.isna(tb) else float(tb)
        rows.append({"ngay_bear_dau": r["ngay_bear_dau"], "F1_max": float(win["br_F1"].max()),
                     "F4_max": float(win["br_F4"].max()), "tre_A'": ta_, "tre_B": tb_,
                     "chenh_A'_tru_B": ta_ - tb_ if np.isfinite(ta_) or np.isfinite(tb_) else 0.0})
    D = pd.DataFrame(rows)
    sp = {}
    for c in ("F1_max", "F4_max"):                         # hạng: bỏ lỡ (inf) là chậm nhất
        rho = stats.spearmanr(stats.rankdata(D[c]), stats.rankdata(D["chenh_A'_tru_B"])).statistic
        sp[c] = float(rho)
    return D, sp


def run(proc, kiem_sha=True, goc=None):
    from pathlib import Path
    proc = Path(proc)
    goc = goc or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if kiem_sha:
        loi = kiem_tra_sha(proc, goc)
        if loi:
            import r1_chay_oos as r1
            r1.dung_neu_loi(loi)
    S = doc_tin_hieu(proc)
    idx = S.index
    lab_full, cens_full = doc_nhan(proc, NHAN_CHINH)
    lab = lab_full.reindex(idx)
    if lab.isna().any():
        raise ValueError("nhãn LT thiếu ngày OOS")
    phien_nam = len(idx) / 10.0
    r, _ = t1.load_returns(proc)
    vol20 = r.rolling(20).std().reindex(idx)
    vol_cao = (vol20 >= vol20.quantile(0.8)).to_numpy()
    dots = dot_bear_oos(lab_full, idx)
    B4 = []
    for c in S.columns:
        for gd, v in cham_mot_mo_hinh(S[c], lab, dots, vol_cao, phien_nam, idx).items():
            B4.append({"mo_hinh": c, "giai_doan": gd, **v})
    # độ nhạy: bỏ cả pha cuối chưa xác nhận
    giu = (cens_full.reindex(idx) == 0).to_numpy()
    idx_c = idx[giu]
    for c in S.columns:
        v = cham_mot_mo_hinh(S[c][giu], lab[giu], dot_bear_oos(lab_full, idx_c), vol_cao[giu], phien_nam,
                             idx_c)["toan_mau"]
        B4.append({"mo_hinh": c, "giai_doan": "bo_pha_cuoi_chua_xac_nhan", **v})
    B4 = pd.DataFrame(B4)
    B5, _ = bang5(S, lab_full, idx)
    fa_nam = B4[B4["giai_doan"] == "toan_mau"].set_index("mo_hinh")["false_alarm_nam"].to_dict()
    kd = {h: kiem_dinh_cap(B5, S, lab, a, b, fa_nam) for h, (a, b) in CAP.items()}
    # bổ sung: sign test trên LT (10, 10)
    lab10_full, _ = doc_nhan(proc, NHAN_PHU)
    B5_10, _ = bang5(S, lab10_full, idx)
    for h, (a, b) in CAP.items():
        u = B5_10[~B5_10["vat_moc_Q007"]]
        kd[h]["lt10_10"] = dict(zip(("k_nhanh_hon", "n", "p_sign"), sign_test_tre(
            [None if pd.isna(x) else int(x) for x in u[f"{a}__tre"]],
            [None if pd.isna(x) else int(x) for x in u[f"{b}__tre"]])))
    F = pd.read_csv(os.path.join(proc, "f1_feature.csv"), parse_dates=["date"]).set_index("date")[["br_F1", "br_F4"]]
    HB, sp = bang_breadth(B5, F, idx)
    return {"S": S, "B4": B4, "B5": B5, "kd": kd, "HB": HB, "spearman": sp, "phien_nam": phien_nam,
            "so_dot": int(sum(not d["vat_moc"] for d in dots)), "vol_q80": float(vol20.quantile(0.8))}


def _fmt_kd(h, v):
    tre = ", ".join(f"{'bỏ lỡ' if a is None else a} | {'bỏ lỡ' if b is None else b}"
                    for a, b in zip(v["tre_thach_thuc"], v["tre_moc"]))
    dm = v["dm"]
    return [f"{h}: {v['thach_thuc']} so với {v['moc']}",
            f"  độ trễ từng đợt (thách thức | mốc): {tre}",
            f"  nhanh hơn {v['k_nhanh_hon']}/{v['n']} đợt | p sign một phía = {v['p_sign']:.4f}",
            f"  báo động giả/năm OOS: {v['fa_nam_thach_thuc']:.2f} so với {v['fa_nam_moc']:.2f} | điều kiện: "
            f"{'ĐẠT' if v['dieu_kien_fa'] else 'KHÔNG ĐẠT'}",
            f"  TRẢ LỜI {h}: {tra_loi(v)} (sign test quyết định phần tốc độ; điều kiện báo động giả xét riêng)",
            f"  Bổ sung (không dùng kết luận): Diebold–Mariano d̄ = {dm['d_tb']:.4f}, t_HAC = {dm['t']:.2f}, "
            f"p một phía (thách thức tốt hơn) = {dm['p_mot_phia_a_tot_hon']:.4f}; sign test trên LT (10, 10): "
            f"{v['lt10_10']['k_nhanh_hon']}/{v['lt10_10']['n']}, p = {v['lt10_10']['p_sign']:.4f}"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.parse_args(argv)
    import r1_chay_oos as r1
    t0 = time.time()
    R = run(PROC)
    out = {k: PROC / f for k, f in (("b4", "e1_bang4.csv"), ("b5", "e1_bang5_dot.csv"), ("hb", "e2_h_b_breadth.csv"),
                                       ("l1", "e1_kiem_dinh.txt"), ("l2", "e2_kiem_dinh.txt"))}
    R["B4"].to_csv(out["b4"], index=False)
    R["B5"].to_csv(out["b5"], index=False)
    R["HB"].to_csv(out["hb"], index=False)
    head = [f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | {platform.platform()}",
            f"Nhãn chính LT (15, 15) | cửa sổ báo động giả {WINDOW} | phiên mỗi năm {R['phien_nam']:.1f} | "
            f"mốc volatility top 20%: {R['vol_q80']:.3f} | số đợt Bear OOS (sau Q007): {R['so_dot']}", ""]
    b = R["B4"][R["B4"]["giai_doan"] == "toan_mau"].set_index("mo_hinh")
    L1 = [f"E1 – Bảng 4 (toàn mẫu OOS) | {time.strftime('%Y-%m-%d %H:%M:%S')}", *head,
          b[["so_dot", "do_tre_trung_vi", "so_bo_lo", "so_bat_san", "false_alarm_nam", "false_alarm_chua_xac_dinh",
             "flicker_nam", "bac", "ty_le_bear"]].round(3).to_string(), "",
          "Giai đoạn con, độ nhạy pha cuối và tách volatility: xem e1_bang4.csv; từng đợt: e1_bang5_dot.csv",
          f"Thời gian chạy: {time.time() - t0:.1f} giây"]
    u = R["B5"][~R["B5"]["vat_moc_Q007"].astype(bool)]
    blk = ["RQ1 – mô tả trên OOS (không kiểm định; mô phỏng S6–S7 là kiểm tra độ vững: s4_s7_kiem_dinh.txt):"]
    for m in RQ1:
        tre = ", ".join("bỏ lỡ" if pd.isna(x) else str(int(x)) for x in u[f"{m}__tre"])
        blk.append(f"  {m:<10} báo động giả/năm {b.loc[m, 'false_alarm_nam']:.2f} | nhấp nháy/năm "
                   f"{b.loc[m, 'flicker_nam']:.1f} | BAC {b.loc[m, 'bac']:.3f} | độ trễ từng đợt: {tre}")
    for m in RQ1[1:]:
        d = u[f"{m}__tre"].astype(float) - u["gauss_hmm__tre"].astype(float)
        blk.append(f"  {m} so với gauss_hmm: nhanh hơn {int((d < 0).sum())} | chậm hơn {int((d > 0).sum())} | "
                   f"bằng {int((d == 0).sum())} | có bỏ lỡ {int(d.isna().sum())} đợt")
    L1[-2:-2] = blk + [""]
    L2 = [f"E2 – RQ2 (RQ2.1, RQ2.2) | {time.strftime('%Y-%m-%d %H:%M:%S')}", *head]
    for h, v in R["kd"].items():
        L2 += _fmt_kd(h, v) + [""]
    L2 += ["Bảng RQ2.2 (F1, F4 lớn nhất từ đỉnh đến ngày A' phát hiện):", R["HB"].round(4).to_string(index=False),
           f"Spearman (F1_max, chênh A' − B) = {R['spearman']['F1_max']:.3f}; (F4_max, chênh A' − B) = "
           f"{R['spearman']['F4_max']:.3f}"]
    out["l1"].write_text("\n".join(L1) + "\n", encoding="utf-8")
    out["l2"].write_text("\n".join(L2) + "\n", encoding="utf-8")
    r1.ghi_nhat_ky("e1_e2_cham_oos.py", "danh_gia", {"nhan": NHAN_CHINH, "window": WINDOW, "cap": CAP}, 0,
                   [out["b4"], out["b5"], out["hb"]],
                   dau_vao=[PROC / "t1_tin_hieu.csv", PROC / "m1_tin_hieu.csv", PROC / "l1_nhan_lt.csv"])
    print("\n".join(L1))
    print("\n".join(L2))


if __name__ == "__main__":
    main(sys.argv[1:])
