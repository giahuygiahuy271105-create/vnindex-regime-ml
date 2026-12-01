"""L1 - Nhãn tham chiếu Bull/Bear cho VN-Index theo bộ lọc Lunde & Timmermann (Proposal 5.1).

Chạy từ thư mục gốc repo:  python scripts/l1_nhan_lt.py
Đầu vào (chỉ đọc):         data/processed/d1_vnindex.csv (giá đóng cửa 2005–2025)
Đầu ra:                    data/processed/l1_nhan_lt.csv        nhãn theo ngày, mọi bộ lọc (bear_*, censored_*)
                           data/processed/l1_bang_dot_bear.csv  mọi đợt Bear: đỉnh, đáy, mức giảm, số phiên, giai đoạn
                           data/processed/l1_tom_tat.csv        tóm tắt theo bộ lọc
                           data/processed/l1_kiem_dinh.txt      log

Bộ lọc LT (Lunde & Timmermann 2004, mục 2; lam_tang = mức tăng từ đáy để chuyển Bear -> Bull, lam_giam = mức giảm từ
đỉnh để chuyển Bull -> Bear):
  - Đang Bull: theo dõi đỉnh M. Khi giá đóng cửa < (1 - lam_giam) * M -> ngày của M là ĐỈNH, chuyển sang Bear.
  - Đang Bear: theo dõi đáy m. Khi giá đóng cửa > (1 + lam_tang) * m -> ngày của m là ĐÁY, chuyển sang Bull.
  - Ngày t là Bear nếu đỉnh < t <= đáy (ngày chuyển gán lùi về đỉnh/đáy). Trạng thái đầu: ngưỡng nào chạm trước.
  - Pha Bull ngắn hơn MIN_BULL phiên nằm giữa hai pha Bear được gộp vào Bear (Proposal 5.1): xóa cặp đáy–đỉnh bao pha
    đó, giữ đỉnh cao hơn / đáy thấp hơn nếu hai điểm cùng loại đứng liền nhau.
  - Pha cuối chưa được ngưỡng xác nhận: censored = 1.
Nhãn tại mốc τ (Proposal 5.1): tính lại chỉ từ giá <= τ, bỏ pha cuối chưa xác nhận; t* = điểm đổi chiều cuối cùng đã xác
nhận. Hàm nhan_tai_moc trả về nhãn đến t* (test: không đổi khi thêm giá sau τ).

Vai trò: tham chiếu độc lập để chấm độ trễ và báo động giả trên OOS. Không dùng làm target huấn luyện hay feature.
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

GOC = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROC = GOC / "data" / "processed"
MIN_BULL = 20
TRAIN_START, TRAIN_END, OOS_START, OOS_END = "2006-01-01", "2015-12-31", "2016-01-01", "2025-12-31"
BO_LOC = (("lt15_15", 0.15, 0.15, "chính"), ("lt20_20", 0.20, 0.20, "độ nhạy"), ("lt10_10", 0.10, 0.10, "độ nhạy"),
          ("lt20_15", 0.20, 0.15, "độ nhạy"), ("lt20_10", 0.20, 0.10, "độ nhạy"), ("lt15_10", 0.15, 0.10, "độ nhạy"))


def turning_points(p, lam_tang, lam_giam):
    """Danh sách (vị trí, 'P' | 'T') xen kẽ theo bộ lọc LT. Điểm thứ k chỉ phụ thuộc giá đến ngày nó được xác nhận."""
    p = np.asarray(p, float)
    if len(p) < 2:
        return []
    hi = lo = p[0]
    ihi = ilo = 0
    state = None
    for t in range(1, len(p)):
        if p[t] > hi:
            hi, ihi = p[t], t
        if p[t] < lo:
            lo, ilo = p[t], t
        if p[t] < (1 - lam_giam) * hi:
            state, tps, i0 = "bear", [(ihi, "P")], t
            break
        if p[t] > (1 + lam_tang) * lo:
            state, tps, i0 = "bull", [(ilo, "T")], t
            break
    if state is None:
        return []
    iext = (ihi + int(np.argmin(p[ihi:i0 + 1]))) if state == "bear" else (ilo + int(np.argmax(p[ilo:i0 + 1])))
    ext = p[iext]
    for t in range(i0 + 1, len(p)):
        if state == "bull":
            if p[t] > ext:
                ext, iext = p[t], t
            elif p[t] < (1 - lam_giam) * ext:
                tps.append((iext, "P"))
                state = "bear"
                j = iext + int(np.argmin(p[iext:t + 1]))
                ext, iext = p[j], j
        else:
            if p[t] < ext:
                ext, iext = p[t], t
            elif p[t] > (1 + lam_tang) * ext:
                tps.append((iext, "T"))
                state = "bull"
                j = iext + int(np.argmax(p[iext:t + 1]))
                ext, iext = p[j], j
    return tps


def drop_short_bull(tps, p, min_bull=MIN_BULL):
    """Xóa pha Bull nội bộ (đáy T đến đỉnh P kế tiếp) ngắn hơn min_bull phiên. Trả về (điểm đổi chiều, số pha đã xóa)."""
    removed = 0
    while True:
        short = [k for k in range(len(tps) - 1) if tps[k][1] == "T" and tps[k + 1][0] - tps[k][0] < min_bull]
        if not short:
            return tps, removed
        k = short[0]
        tps = tps[:k] + tps[k + 2:]
        removed += 1
        out = []
        for x in tps:
            if out and out[-1][1] == x[1]:
                better = (p[x[0]] > p[out[-1][0]]) if x[1] == "P" else (p[x[0]] < p[out[-1][0]])
                if better:
                    out[-1] = x
            else:
                out.append(x)
        tps = out


def labels_from_tps(tps, n):
    """(bear, censored) theo ngày. Bear trên (đỉnh, đáy]; trước điểm đầu tiên lấy trạng thái ngược với điểm đó."""
    bear = np.zeros(n, dtype=int)
    cens = np.zeros(n, dtype=int)
    if not tps:
        cens[:] = 1
        return bear, cens
    for k, (i, kind) in enumerate(tps):
        j = tps[k + 1][0] if k + 1 < len(tps) else n - 1
        if kind == "P":
            bear[i + 1:j + 1] = 1
    if tps[0][1] == "T":
        bear[:tps[0][0] + 1] = 1
    cens[tps[-1][0] + 1:] = 1
    return bear, cens


def nhan_lt(p, lam_tang, lam_giam, min_bull=MIN_BULL):
    p = np.asarray(p, float)
    tps, removed = drop_short_bull(turning_points(p, lam_tang, lam_giam), p, min_bull)
    bear, cens = labels_from_tps(tps, len(p))
    return bear, cens, tps, removed


def nhan_tai_moc(p, tau, lam_tang, lam_giam, min_bull=MIN_BULL):
    """Nhãn LT tại mốc τ (Proposal 5.1): chỉ dùng giá đến τ (vị trí, tính cả τ); trả về (nhãn 0..t*, t*).
    t* = điểm đổi chiều cuối cùng đã xác nhận; pha sau t* chưa xác nhận nên bị bỏ. Không có điểm nào: (mảng rỗng, -1)."""
    q = np.asarray(p, float)[:tau + 1]
    bear, _, tps, _ = nhan_lt(q, lam_tang, lam_giam, min_bull)
    if not tps:
        return np.zeros(0, dtype=int), -1
    t_star = tps[-1][0]
    return bear[:t_star + 1], t_star


def giai_doan(start, end):
    if end is not None and end < pd.Timestamp(TRAIN_START):
        return "khoi_dong_2005"
    if start <= pd.Timestamp(TRAIN_END):
        return "huan_luyen" if (end is not None and end <= pd.Timestamp(TRAIN_END)) else "vat_qua_moc_OOS"
    return "OOS"


def main():
    t0 = time.time()
    vn = pd.read_csv(PROC / "d1_vnindex.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    if vn["date"].max() > pd.Timestamp(OOS_END):
        raise ValueError("Có dữ liệu sau 31/12/2025")
    p = vn["close"].to_numpy(float)
    dt = vn["date"]
    n = len(p)
    tr = ((dt >= TRAIN_START) & (dt <= TRAIN_END)).to_numpy()
    oos = ((dt >= OOS_START) & (dt <= OOS_END)).to_numpy()
    lab = vn[["date", "close"]].copy()
    rows, summ = [], []
    for name, lt, lg, vai_tro in BO_LOC:
        bear, cens, tps, removed = nhan_lt(p, lt, lg)
        lab[f"bear_{name}"] = bear
        lab[f"censored_{name}"] = cens
        eps = []
        for k, (i, kind) in enumerate(tps):
            if kind != "P":
                continue
            j = tps[k + 1][0] if k + 1 < len(tps) else None
            start = dt[i + 1] if i + 1 < n else None
            end = dt[j] if j is not None else None
            eps.append({"bo_loc": name, "vai_tro": vai_tro, "dinh": dt[i].date(), "muc_dinh": p[i],
                        "ngay_bear_dau_tien": start.date() if start is not None else None,
                        "day": end.date() if end is not None else None, "muc_day": p[j] if j is not None else np.nan,
                        "giam_pct": round((p[j] / p[i] - 1) * 100, 1) if j is not None else np.nan,
                        "so_phien_bear": (j if j is not None else n - 1) - i, "chua_ket_thuc": j is None,
                        "giai_doan": giai_doan(start, end) if start is not None else "cuoi_mau"})
        if bear[0] == 1:                                     # mẫu bắt đầu trong Bear (điểm đầu là đáy)
            j = tps[0][0]
            eps.insert(0, {"bo_loc": name, "vai_tro": vai_tro, "dinh": None, "muc_dinh": np.nan,
                           "ngay_bear_dau_tien": dt[0].date(), "day": dt[j].date(), "muc_day": p[j],
                           "giam_pct": np.nan, "so_phien_bear": j + 1, "chua_ket_thuc": False,
                           "giai_doan": giai_doan(dt[0], dt[j]) + "_dau_mau"})
        rows += eps
        so_oos = sum(1 for e in eps if e["ngay_bear_dau_tien"] is not None
                     and pd.Timestamp(e["ngay_bear_dau_tien"]) >= pd.Timestamp(OOS_START))
        summ.append({"bo_loc": name, "lam_tang": lt, "lam_giam": lg, "vai_tro": vai_tro, "so_diem_doi_chieu": len(tps),
                     "pha_bull_ngan_bi_gop": removed, "ty_le_bear_huan_luyen": round(float(bear[tr].mean()), 3),
                     "ty_le_bear_oos": round(float(bear[oos].mean()), 3), "so_dot_bat_dau_trong_oos": so_oos,
                     "pha_cuoi_chua_xac_nhan_tu": dt[tps[-1][0] + 1].date() if tps and tps[-1][0] + 1 < n else None})
    S, E = pd.DataFrame(summ), pd.DataFrame(rows)
    lab.to_csv(PROC / "l1_nhan_lt.csv", index=False, date_format="%Y-%m-%d")
    E.to_csv(PROC / "l1_bang_dot_bear.csv", index=False, encoding="utf-8")
    S.to_csv(PROC / "l1_tom_tat.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    L = [f"L1 - nhãn LT | {time.strftime('%Y-%m-%d %H:%M:%S')} | {dt.iloc[0].date()} -> {dt.iloc[-1].date()} | {n} phiên"
         f" | pha Bull tối thiểu {MIN_BULL} phiên (chỉ pha kẹp giữa hai pha Bear)", "",
         "Tóm tắt theo bộ lọc:", S.to_string(index=False), "",
         "Mọi đợt Bear, bộ lọc chính (15, 15):",
         E[E["bo_loc"] == "lt15_15"].drop(columns=["bo_loc", "vai_tro"]).to_string(index=False), ""]
    k = int(S.loc[S["bo_loc"] == "lt15_15", "so_dot_bat_dau_trong_oos"].iloc[0])
    L.append(f"Số đợt Bear bắt đầu trong 2016–2025, bộ lọc chính: {k} (Proposal dự kiến 5"
             + ("; khớp)" if k == 5 else "; KHÁC dự kiến: ghi lại, không đổi thiết kế)"))
    L.append(f"Thời gian chạy: {time.time() - t0:.1f} giây")
    (PROC / "l1_kiem_dinh.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    sys.exit(main())
