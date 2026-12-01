"""S4–S7 - Chọn λ và tham số heuristic, kiểm định H1a/H1b, báo cáo kèm trên kết quả Monte Carlo của S3.

Chạy từ thư mục gốc repo:  python scripts/s4_s7_phan_tich.py
Đầu vào (chỉ đọc):         data/processed/s3_metric_hc.csv.gz (bộ hiệu chỉnh), data/processed/s3_metric_kd.csv.gz (bộ kiểm định)
Đầu ra:                    data/processed/s4_chon_cau_hinh.json, s4_bang_bac.csv, s6_h1.csv, s6_h1_chuoi.csv,
                           s7_danh_doi.csv, s7_null.csv, s4_s7_kiem_dinh.txt

Tách bộ (chống leakage): mọi lựa chọn (λ, tham số heuristic, cấu hình so khớp) chỉ dùng bộ hiệu chỉnh "hc"; mọi phép thử
dùng bộ kiểm định "kd". Các hàm chọn chỉ nhận bảng của một bộ và từ chối bảng có bộ khác "hc".

S4 (Proposal 5.4; Q001 mục 1): BAC trung bình theo chuỗi trên đoạn đánh giá, gộp đều 3 DGP có regime;
    SE = sqrt(sum_d var_d / n_d) / 3; λ_best ở mép lưới {5, ..., 500} thì thêm 5/3 hoặc 1.500 (một lần);
    1-SE: λ lớn nhất có BAC >= BAC(λ_best) - SE(λ_best) (Hastie et al. 2009, tr. 61, 244).
S5: như S4 cho MA (L) và volatility (p); chiều "đơn giản hơn" = flicker/năm trung bình thấp nhất (Q008 mục 1).
S6 (Proposal 6.1; Q002 mục 6; Q008 mục 2, 3), riêng từng DGP có regime:
    D_ref, M_ref = trung vị độ trễ gộp (đợt được phát hiện) và tỷ lệ bỏ lỡ gộp của Gaussian HMM ngưỡng 0,5 trên hc.
    Student-t: ngưỡng lớn nhất có D <= D_ref và M <= M_ref; Jump Model: λ lớn nhất trên lưới so khớp {0; 0,25; ...; 5}
    ∪ {5, 15, 50, 150, 500} thỏa cùng điều kiện. Không cấu hình nào thỏa -> H1 không được ủng hộ ở DGP đó.
    Trên kd: d_i = báo động giả/năm của Gaussian (0,5) - của mô hình thách thức; sign test một phía 5%, d = 0 bị loại và
    đếm (Diebold & Mariano 1995, tr. 254–255); Wilcoxon báo cáo kèm. Điều kiện kèm: sign test một phía 5% cho "thách thức
    chậm hơn" (trung vị độ trễ theo chuỗi, bỏ lỡ = +∞) và "thách thức bỏ lỡ nhiều hơn"; đạt khi KHÔNG bác bỏ.
    Kết luận: được ủng hộ khi phép thử chính bác bỏ và hai điều kiện kèm đạt ở cả MS-AR(1) và MS-GARCH (Berger 1982,
    tr. 295–296). MS Gaussian là đối chứng.
S7: đường đánh đổi trên kd; lặp S6 với mốc ngưỡng 0,6 và 0,7; DGP null: số lần chuyển giả; Jump λ = 0 so với λ đã chọn
    dưới null; phân tích phụ: nâng ngưỡng Gaussian HMM đến tốc độ của Jump Model ở λ đã chọn.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mo_phong as mc  # noqa: E402

PROC = mc.PROC
REGIME = ("ms_gauss", "carry", "msgarch")
SAI_DANG = ("carry", "msgarch")                     # DGP dùng để kết luận H1
NULL = "garch_t"
ALPHA = 0.05
LAM_CHON = (5.0, 15.0, 50.0, 150.0, 500.0)
LAM_MEP = {5.0: 5.0 / 3.0, 500.0: 1500.0}
LAM_SO_KHOP = tuple(sorted(set(mc.LAM_MIN) | set(LAM_CHON)))
MA_CHON, MA_MEP = (20, 50, 100, 150, 200), {20: 10, 200: 300}
VOL_CHON, VOL_MEP = (50, 60, 70, 80, 90), {50: 40, 90: 95}
THR = mc.THR_GRID


def key(x):
    return round(float(x), 6)


def load(bo):
    df = pd.read_csv(PROC / f"s3_metric_{bo}.csv.gz")
    df["k"] = df["tham_so"].map(key)
    return df


def _only_hc(df):
    if set(df["bo"].unique()) != {"hc"}:
        raise ValueError("Hàm chọn chỉ nhận bộ hiệu chỉnh (hc)")


# ---------------------------------------------------------------------------------------------------- S4, S5
def bang_bac(df, mo_hinh, params):
    """BAC theo DGP và gộp đều 3 DGP có regime; SE gộp; flicker gộp."""
    _only_hc(df)
    sub = df[(df["mo_hinh"] == mo_hinh) & df["dgp"].isin(REGIME) & df["k"].isin([key(p) for p in params])]
    g = sub.groupby(["k", "dgp"]).agg(bac=("bac", "mean"), var=("bac", "var"), n=("bac", "count"),
                                      flicker=("flicker_nam", "mean")).reset_index()
    rows = []
    for k, gg in g.groupby("k"):
        if set(gg["dgp"]) != set(REGIME):
            raise ValueError(f"Thiếu DGP cho {mo_hinh} = {k}")
        row = {"mo_hinh": mo_hinh, "tham_so": k, "bac_gop": gg["bac"].mean(),
               "se_gop": float(np.sqrt((gg["var"] / gg["n"]).sum()) / len(REGIME)), "flicker_gop": gg["flicker"].mean()}
        for _, r in gg.iterrows():
            row[f"bac_{r['dgp']}"] = r["bac"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("tham_so").reset_index(drop=True)


def chon_1se(df, mo_hinh, grid, mep, don_gian):
    """grid: lưới chính; mep: {giá trị mép: điểm ngoài mép}; don_gian: 'lon_nhat' (λ) hoặc 'flicker' (heuristic)."""
    grid = [key(x) for x in grid]
    t = bang_bac(df, mo_hinh, grid)
    best = t.loc[t["bac_gop"].idxmax()]
    mo_rong = None
    if key(best["tham_so"]) in {key(k) for k in mep}:
        mo_rong = key(mep[[k for k in mep if key(k) == key(best["tham_so"])][0]])
        grid = sorted(grid + [mo_rong])
        t = bang_bac(df, mo_hinh, grid)
        best = t.loc[t["bac_gop"].idxmax()]
    nguong = best["bac_gop"] - best["se_gop"]
    ung_vien = t[t["bac_gop"] >= nguong]
    if don_gian == "lon_nhat":
        chon = ung_vien.loc[ung_vien["tham_so"].idxmax()]
    else:
        chon = ung_vien.loc[ung_vien["flicker_gop"].idxmin()]
    rieng = {d: float(t.loc[t[f"bac_{d}"].idxmax(), "tham_so"]) for d in REGIME}
    return {"mo_hinh": mo_hinh, "chon": float(chon["tham_so"]), "best": float(best["tham_so"]),
            "bac_best": float(best["bac_gop"]), "se_best": float(best["se_gop"]), "nguong_1se": float(nguong),
            "bac_chon": float(chon["bac_gop"]), "mo_rong_mep": mo_rong, "ung_vien": ung_vien["tham_so"].tolist(),
            "tot_nhat_rieng_tung_dgp": rieng}, t


# ---------------------------------------------------------------------------------------------------- S6
def delays(s):
    """Chuỗi 'a;b;c' -> mảng độ trễ, -1 = bỏ lỡ."""
    if not isinstance(s, str) or s == "":
        return np.zeros(0, dtype=int)
    return np.array([int(v) for v in s.split(";")], dtype=int)


def gop_toc_do(sub):
    """(D, M) gộp trên mọi đợt: D = trung vị độ trễ các đợt được phát hiện; M = tỷ lệ bỏ lỡ (Q008 mục 3)."""
    allv = np.concatenate([delays(s) for s in sub["do_tre_cac_dot"]]) if len(sub) else np.zeros(0, int)
    hit = allv[allv >= 0]
    return (float(np.median(hit)) if len(hit) else np.inf), (float(np.mean(allv < 0)) if len(allv) else np.nan)


def so_khop(df, dgp, nguong_moc=0.5):
    """Trên hc: mốc (D_ref, M_ref) của Gaussian HMM ở nguong_moc; cấu hình so khớp của Student-t và Jump Model."""
    _only_hc(df)
    d = df[df["dgp"] == dgp]
    D_ref, M_ref = gop_toc_do(d[(d["mo_hinh"] == "gauss_hmm") & (d["k"] == key(nguong_moc))])
    out = {"dgp": dgp, "nguong_moc": nguong_moc, "D_ref": D_ref, "M_ref": M_ref}
    for name, grid in (("t_hmm", THR), ("jump", LAM_SO_KHOP)):
        ok = []
        for p in grid:
            D, M = gop_toc_do(d[(d["mo_hinh"] == name) & (d["k"] == key(p))])
            if D <= D_ref and M <= M_ref:
                ok.append((p, D, M))
        if ok:
            p, D, M = max(ok, key=lambda z: z[0])
            out[name] = {"tham_so": float(p), "D": D, "M": M}
        else:
            out[name] = None
    return out


def sign_test(x):
    """Một phía: H1 là x > 0. Loại x = 0 (và nan). Trả (p, n+, n-, n_hoa)."""
    x = np.asarray(x, float)
    valid = ~np.isnan(x)
    hoa = int(np.sum(valid & (x == 0)))
    pos, neg = int(np.sum(x > 0)), int(np.sum(x < 0))
    n = pos + neg
    p = float(stats.binomtest(pos, n, 0.5, alternative="greater").pvalue) if n else 1.0
    return p, pos, neg, hoa


def chuoi_trung_vi_tre(s):
    """Trung vị độ trễ theo chuỗi, bỏ lỡ = +∞ (Q008 mục 2)."""
    v = delays(s).astype(float)
    if len(v) == 0:
        return np.nan
    v[v < 0] = np.inf
    return float(np.median(v))


def _diff(a, b):
    """a - b với quy ước ∞ - ∞ = 0 (hòa)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(invalid="ignore"):
        out = np.where(np.isinf(a) & np.isinf(b) & (a == b), 0.0, a - b)
    return np.where(np.isinf(out), np.sign(out), out)


def kiem_dinh(kd, dgp, ten, cfg, nguong_moc=0.5):
    """Phép thử chính và hai điều kiện kèm trên bộ kiểm định cho một mô hình thách thức đã so khớp."""
    d = kd[kd["dgp"] == dgp]
    g = d[(d["mo_hinh"] == "gauss_hmm") & (d["k"] == key(nguong_moc))].set_index("chuoi").sort_index()
    c = d[(d["mo_hinh"] == ten) & (d["k"] == key(cfg))].set_index("chuoi").sort_index()
    if not g.index.equals(c.index):
        raise ValueError("Chuỗi của hai mô hình không khớp")
    fa = g["false_alarm_nam"].to_numpy() - c["false_alarm_nam"].to_numpy()
    p_fa, pos, neg, hoa = sign_test(fa)
    nz = fa[fa != 0]
    p_w = float(stats.wilcoxon(nz, alternative="greater").pvalue) if len(nz) else 1.0
    tre_g = g["do_tre_cac_dot"].map(chuoi_trung_vi_tre).to_numpy()
    tre_c = c["do_tre_cac_dot"].map(chuoi_trung_vi_tre).to_numpy()
    p_cham, n_cham, n_nhanh, hoa_tre = sign_test(_diff(tre_c, tre_g))
    p_bolo, n_bolo_hon, n_bolo_it, hoa_bolo = sign_test(c["ty_le_bo_lo"].to_numpy() - g["ty_le_bo_lo"].to_numpy())
    dat = (p_fa < ALPHA) and (p_cham >= ALPHA) and (p_bolo >= ALPHA)
    return {"dgp": dgp, "thach_thuc": ten, "cau_hinh": float(cfg), "nguong_moc": nguong_moc,
            "fa_gauss_tb": float(g["false_alarm_nam"].mean()), "fa_thach_thuc_tb": float(c["false_alarm_nam"].mean()),
            "p_sign_fa": p_fa, "n_fa_it_hon": pos, "n_fa_nhieu_hon": neg, "n_hoa_fa": hoa, "p_wilcoxon_fa": p_w,
            "p_cham_hon": p_cham, "n_cham_hon": n_cham, "n_nhanh_hon": n_nhanh, "n_hoa_tre": hoa_tre,
            "p_bo_lo_nhieu_hon": p_bolo, "n_bo_lo_nhieu_hon": n_bolo_hon, "n_bo_lo_it_hon": n_bolo_it,
            "n_hoa_bo_lo": hoa_bolo, "dat_o_dgp": dat}, pd.DataFrame(
        {"dgp": dgp, "thach_thuc": ten, "nguong_moc": nguong_moc, "chuoi": g.index, "d_fa": fa,
         "tre_gauss": tre_g, "tre_thach_thuc": tre_c})


def h1(hc, kd, nguong_moc=0.5):
    rows, per_chain, matches = [], [], []
    for dgp in REGIME:
        mk = so_khop(hc, dgp, nguong_moc)
        matches.append(mk)
        for ten in ("t_hmm", "jump"):
            if mk[ten] is None:
                rows.append({"dgp": dgp, "thach_thuc": ten, "nguong_moc": nguong_moc, "cau_hinh": np.nan,
                             "dat_o_dgp": False, "ghi_chu": "không cấu hình nào so khớp được"})
                continue
            r, pc = kiem_dinh(kd, dgp, ten, mk[ten]["tham_so"], nguong_moc)
            r.update(D_ref=mk["D_ref"], M_ref=mk["M_ref"], D_hc=mk[ten]["D"], M_hc=mk[ten]["M"])
            rows.append(r)
            per_chain.append(pc)
    t = pd.DataFrame(rows)
    ket_luan = {}
    for ten, ten_h in (("t_hmm", "H1a"), ("jump", "H1b")):
        s = t[(t["thach_thuc"] == ten) & t["dgp"].isin(SAI_DANG)]
        ket_luan[ten_h] = bool(len(s) == len(SAI_DANG) and s["dat_o_dgp"].all())
    return t, (pd.concat(per_chain, ignore_index=True) if per_chain else pd.DataFrame()), matches, ket_luan


# ---------------------------------------------------------------------------------------------------- S7
def danh_doi(kd):
    """Đường đánh đổi trên kd: mỗi DGP x mô hình x tham số -> độ trễ trung vị gộp, bỏ lỡ gộp, báo động giả/năm TB, BAC TB."""
    rows = []
    for (dgp, mo_hinh, k), g in kd[kd["dgp"].isin(REGIME)].groupby(["dgp", "mo_hinh", "k"]):
        D, M = gop_toc_do(g)
        rows.append({"dgp": dgp, "mo_hinh": mo_hinh, "tham_so": k, "D_gop": D, "M_gop": M,
                     "fa_nam_tb": g["false_alarm_nam"].mean(), "flicker_tb": g["flicker_nam"].mean(),
                     "bac_tb": g["bac"].mean()})
    return pd.DataFrame(rows)


def bang_null(kd, cau_hinh):
    """DGP null: số lần chuyển sang Bear (mọi lần đều là báo động giả) và flicker theo cấu hình."""
    d = kd[kd["dgp"] == NULL]
    rows = []
    for ten, k in cau_hinh:
        g = d[(d["mo_hinh"] == ten) & (d["k"] == key(k))]
        rows.append({"mo_hinh": ten, "tham_so": float(k), "fa_nam_tb": g["false_alarm_nam"].mean(),
                     "fa_nam_trung_vi": g["false_alarm_nam"].median(), "flicker_tb": g["flicker_nam"].mean(),
                     "ty_le_chuoi_co_bao_dong": float((g["false_alarm"] > 0).mean())})
    return pd.DataFrame(rows)


def phan_tich_phu(hc, kd, lam_chon):
    """Nâng ngưỡng Gaussian HMM (trên hc) đến khi D gộp >= D của Jump Model ở λ đã chọn; so báo động giả trên kd."""
    out = []
    for dgp in REGIME:
        h = hc[hc["dgp"] == dgp]
        D_j, M_j = gop_toc_do(h[(h["mo_hinh"] == "jump") & (h["k"] == key(lam_chon))])
        thr = None
        for t in [x for x in THR if x >= 0.5]:
            D_g, _ = gop_toc_do(h[(h["mo_hinh"] == "gauss_hmm") & (h["k"] == key(t))])
            if D_g >= D_j:
                thr = t
                break
        row = {"dgp": dgp, "lam_chon": lam_chon, "D_jump_hc": D_j, "M_jump_hc": M_j, "nguong_gauss": thr}
        if thr is not None:
            r, _ = kiem_dinh(kd, dgp, "jump", lam_chon, nguong_moc=thr)
            row.update(fa_gauss_tb=r["fa_gauss_tb"], fa_jump_tb=r["fa_thach_thuc_tb"], p_sign_fa=r["p_sign_fa"])
        out.append(row)
    return pd.DataFrame(out)


def main():
    t0 = time.time()
    hc, kd = load("hc"), load("kd")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    L = [f"S4–S7 | {time.strftime('%Y-%m-%d %H:%M:%S')} | hc {hc['chuoi'].nunique()} chuỗi/DGP, kd {kd['chuoi'].nunique()}"
         " chuỗi/DGP | chọn trên hc, kiểm định trên kd", ""]

    chon_lam, t_lam = chon_1se(hc, "jump", LAM_CHON, LAM_MEP, "lon_nhat")
    chon_ma, t_ma = chon_1se(hc, "ma", MA_CHON, MA_MEP, "flicker")
    chon_vol, t_vol = chon_1se(hc, "vol", VOL_CHON, VOL_MEP, "flicker")
    pd.concat([t_lam, t_ma, t_vol]).to_csv(PROC / "s4_bang_bac.csv", index=False)
    L.append("S4/S5 – chọn cấu hình trên bộ hiệu chỉnh (BAC gộp đều 3 DGP có regime, 1-SE):")
    for c, t in ((chon_lam, t_lam), (chon_ma, t_ma), (chon_vol, t_vol)):
        L.append(f"  {c['mo_hinh']}: best {c['best']:g} (BAC {c['bac_best']:.4f}, SE {c['se_best']:.4f}) | mở rộng mép "
                 f"{c['mo_rong_mep']} | ứng viên {c['ung_vien']} | CHỌN {c['chon']:g} (BAC {c['bac_chon']:.4f}) | tốt nhất "
                 f"riêng từng DGP {c['tot_nhat_rieng_tung_dgp']}")
        L.append(t.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
        L.append("")

    tab, per_chain, matches, kl = h1(hc, kd, 0.5)
    tab.to_csv(PROC / "s6_h1.csv", index=False)
    per_chain.to_csv(PROC / "s6_h1_chuoi.csv", index=False)
    L.append("S6 – so khớp tốc độ trên hc (mốc Gaussian HMM ngưỡng 0,5):")
    for mk in matches:
        L.append(f"  {mk['dgp']}: D_ref {mk['D_ref']:g}, M_ref {mk['M_ref']:.4f} | Student-t {mk['t_hmm']} | Jump {mk['jump']}")
    cols = ["dgp", "thach_thuc", "cau_hinh", "fa_gauss_tb", "fa_thach_thuc_tb", "p_sign_fa", "n_fa_it_hon",
            "n_fa_nhieu_hon", "n_hoa_fa", "p_wilcoxon_fa", "p_cham_hon", "n_cham_hon", "n_nhanh_hon", "n_hoa_tre",
            "p_bo_lo_nhieu_hon", "dat_o_dgp"]
    L += ["", "S6 – kiểm định trên kd:", tab[[c for c in cols if c in tab.columns]].to_string(
        index=False, float_format=lambda v: f"{v:.4g}"), "",
          f"KẾT LUẬN (quy tắc giao trên {SAI_DANG}): H1a (Student-t) {'ĐƯỢC ỦNG HỘ' if kl['H1a'] else 'KHÔNG được ủng hộ'}"
          f" | H1b (Jump Model) {'ĐƯỢC ỦNG HỘ' if kl['H1b'] else 'KHÔNG được ủng hộ'}", ""]

    s7_rows = []
    for nm in (0.6, 0.7):
        t2, _, m2, kl2 = h1(hc, kd, nm)
        t2["nguong_moc"] = nm
        s7_rows.append(t2)
        L.append(f"S7 – lặp với mốc Gaussian ngưỡng {nm}: H1a {kl2['H1a']} | H1b {kl2['H1b']}")
        L.append(t2[[c for c in cols if c in t2.columns]].to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    pd.concat(s7_rows).to_csv(PROC / "s7_moc_06_07.csv", index=False)
    dd = danh_doi(kd)
    dd.to_csv(PROC / "s7_danh_doi.csv", index=False)
    cau_hinh_null = [("gauss_hmm", 0.5), ("t_hmm", 0.5), ("jump", chon_lam["chon"]), ("jump", 0.0),
                     ("ma", chon_ma["chon"]), ("vol", chon_vol["chon"])]
    for mk in matches:
        for ten in ("t_hmm", "jump"):
            if mk[ten] is not None:
                cau_hinh_null.append((ten, mk[ten]["tham_so"]))
    nb = bang_null(kd, list(dict.fromkeys(cau_hinh_null)))
    nb.to_csv(PROC / "s7_null.csv", index=False)
    L += ["", "S7 – DGP null GARCH(1,1)-t (không có Bear; mọi lần chuyển sang Bear là báo động giả), bộ kiểm định:",
          nb.to_string(index=False, float_format=lambda v: f"{v:.3f}")]
    pp = phan_tich_phu(hc, kd, chon_lam["chon"])
    L += ["", f"S7 – phân tích phụ (không dùng kết luận): nâng ngưỡng Gaussian đến tốc độ Jump Model λ = {chon_lam['chon']:g}:",
          pp.to_string(index=False, float_format=lambda v: f"{v:.4g}"),
          "", f"Thời gian chạy: {time.time() - t0:.1f} giây"]
    out = {"lambda": chon_lam, "ma": chon_ma, "vol": chon_vol, "so_khop": matches, "ket_luan": kl}
    (PROC / "s4_chon_cau_hinh.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float),
                                               encoding="utf-8")
    (PROC / "s4_s7_kiem_dinh.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
