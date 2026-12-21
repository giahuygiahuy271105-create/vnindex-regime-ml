"""W1. Xuất chuỗi kết quả OOS theo tuần cho trang web tóm lược khóa luận (docs/du_lieu_web.js).

Script chỉ trình bày lại kết quả OOS đã chạy: không ước lượng, không chọn tham số, không đổi tín hiệu.
Đây không phải một lần chạy OOS nên không ghi nhat_ky_chay.csv.

Đầu vào (data/processed):
  b1_loi_suat.csv   lợi suất ngày sau phí của từng chiến lược (B1)
  b1_bang7.csv      Bảng 4.5: tài sản cuối kỳ, drawdown lớn nhất (dùng để đối chiếu)
  d1_vnindex.csv    VN-Index đóng cửa
  l1_nhan_lt.csv    nhãn Lunde–Timmermann (15%, 15%), qua e1_e2_cham_oos.doc_nhan
  t1_/m1_tin_hieu   tín hiệu trực tuyến, qua e1_e2_cham_oos.doc_tin_hieu (cùng cách ghép cột với khóa luận)

Đầu ra:
  docs/du_lieu_web.js            chuỗi tuần (giá trị tài sản, drawdown, VN-Index) + mốc ngày đợt Bear và tín hiệu
  data/processed/w1_kiem_dinh.txt  báo cáo đối chiếu với b1_bang7.csv

Quy tắc theo tuần (tuần kết thúc thứ Sáu): giá trị tài sản và VN-Index lấy phiên cuối tuần; drawdown lấy giá trị
thấp nhất trong tuần để điểm đáy của chuỗi ngày vẫn hiện trên biểu đồ. Script dừng, không ghi file, nếu tài sản
cuối kỳ hoặc drawdown lớn nhất tính từ chuỗi ngày lệch b1_bang7.csv quá 1e-9.

Chạy: conda activate thesis && python scripts/w1_xuat_web.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

GOC = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RA_WEB = GOC / "docs" / "du_lieu_web.js"
CHIEN_LUOC = ("A_logistic", "buy_hold", "ma200", "jump")
TIN_HIEU = ("A_logistic", "jump", "gauss_hmm")
SAI_SO = 1e-9


def _ngay(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%d")


def khoang_bang_1(sig: pd.Series) -> list[list[str]]:
    """Các khoảng liên tiếp có giá trị 1, dạng [ngày đầu, ngày cuối] (tính cả hai đầu)."""
    a = np.asarray(sig, int)
    idx = sig.index
    out, t, T = [], 0, len(a)
    while t < T:
        if a[t] == 1:
            s = t
            while t + 1 < T and a[t + 1] == 1:
                t += 1
            out.append([_ngay(idx[s]), _ngay(idx[t])])
        t += 1
    return out


def doi_chieu(RET: pd.DataFrame, B7: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str]]:
    """Giá trị tài sản và drawdown theo ngày; so với Bảng 7. Trả về (W, DD, dòng báo cáo, chiến lược lệch)."""
    W = (1 + RET[list(CHIEN_LUOC)]).cumprod()
    DD = W / W.cummax() - 1
    dong, lech = [], []
    for c in CHIEN_LUOC:
        w_cuoi, dd_min = float(W[c].iloc[-1]), float(DD[c].min())
        w7, dd7 = float(B7.loc[c, "tai_san_cuoi"]), float(B7.loc[c, "max_drawdown"])
        ok = abs(w_cuoi - w7) <= SAI_SO and abs(dd_min - dd7) <= SAI_SO
        dong.append(f"{c}: tài sản cuối {w_cuoi:.9f} (Bảng 7: {w7:.9f}); drawdown lớn nhất {dd_min:.9f} "
                    f"(Bảng 7: {dd7:.9f}) -> {'khớp' if ok else 'LỆCH'}")
        if not ok:
            lech.append(c)
    return W, DD, dong, lech


def xay_du_lieu(RET: pd.DataFrame, B7: pd.DataFrame, vni: pd.Series, nhan: pd.Series, S: pd.DataFrame,
                vat_moc: bool = False) -> tuple[dict, list[str]]:
    """Dựng nội dung cho trang web. vni, nhan, S đã cắt về đoạn OOS và cùng chỉ số ngày.
    vat_moc: đợt Bear đầu tiên đã bắt đầu trước phiên đầu OOS (Q007: không vào độ trễ, sign test)."""
    W, DD, dong, lech = doi_chieu(RET, B7)
    if lech:
        raise ValueError("không khớp b1_bang7.csv: " + ", ".join(lech))
    tuan = W.index.to_period("W-FRI")
    ngay_tuan = W.index.to_series().groupby(tuan).last()
    Wt, DDt = W.groupby(tuan).last(), DD.groupby(tuan).min()
    tuan_v = vni.index.to_period("W-FRI")
    ngay_v = vni.index.to_series().groupby(tuan_v).last()
    Vt = vni.groupby(tuan_v).last()
    du = {
        "nguon": "scripts/w1_xuat_web.py",
        "tai_san": {"ngay": [_ngay(d) for d in ngay_tuan], **{c: [round(float(x), 4) for x in Wt[c]] for c in CHIEN_LUOC}},
        "sut_giam": {"ngay": [_ngay(d) for d in ngay_tuan], **{c: [round(float(x), 4) for x in DDt[c]] for c in CHIEN_LUOC}},
        "day": {c: {"ngay": _ngay(DD[c].idxmin()), "gia_tri": round(float(DD[c].min()), 4)} for c in CHIEN_LUOC},
        "cuoi_ky": {c: round(float(W[c].iloc[-1]), 4) for c in CHIEN_LUOC},
        "vnindex": {"ngay": [_ngay(d) for d in ngay_v], "dong_cua": [int(round(float(x))) for x in Vt]},
        "bear_lt": khoang_bang_1(nhan.astype(int)),
        "bear_lt_vat_moc": bool(vat_moc),
        "tin_hieu_bear": {c: khoang_bang_1(S[c].astype(int)) for c in TIN_HIEU},
    }
    n_dot = len(du["bear_lt"])
    dong.append(f"số tuần: tài sản {len(ngay_tuan)}, VN-Index {len(ngay_v)}; số đợt Bear LT trên OOS: {n_dot}"
                + (f" (1 đợt vắt mốc theo Q007, {n_dot - 1} đợt tính độ trễ)" if vat_moc else ""))
    return du, dong


def ghi_js(du: dict, duong_dan: Path) -> None:
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    noi_dung = ("// Sinh tự động bởi scripts/w1_xuat_web.py từ kết quả OOS đã chạy; không sửa tay.\n"
                "window.DU_LIEU_WEB = " + json.dumps(du, ensure_ascii=False, separators=(",", ":")) + ";\n")
    duong_dan.write_text(noi_dung, encoding="utf-8")


def main() -> None:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import e1_e2_cham_oos as e  # noqa: E402
    from mo_phong import PROC  # noqa: E402
    proc = Path(PROC)
    RET = pd.read_csv(proc / "b1_loi_suat.csv", parse_dates=["date"]).set_index("date")
    B7 = pd.read_csv(proc / "b1_bang7.csv", index_col=0)
    vni = pd.read_csv(proc / "d1_vnindex.csv", parse_dates=["date"]).set_index("date")["close"].loc[e.OOS_TU:e.OOS_DEN]
    nhan_full, _ = e.doc_nhan(str(proc), e.NHAN_CHINH)
    S = e.doc_tin_hieu(str(proc)).reindex(vni.index)
    if S[list(TIN_HIEU)].isna().any().any():
        raise ValueError("tín hiệu OOS thiếu ngày so với VN-Index")
    nhan = nhan_full.reindex(vni.index)
    truoc = nhan_full.loc[:vni.index[0]].iloc[:-1]
    vat_moc = bool(len(truoc)) and int(truoc.iloc[-1]) == 1 and int(nhan.iloc[0]) == 1
    du, dong = xay_du_lieu(RET, B7, vni, nhan, S, vat_moc=vat_moc)
    ghi_js(du, RA_WEB)
    bao_cao = proc / "w1_kiem_dinh.txt"
    bao_cao.write_text("W1 xuất dữ liệu web\n" + "\n".join(dong) + f"\nđã ghi: {RA_WEB.relative_to(GOC)}\n",
                       encoding="utf-8")
    print("\n".join(dong))
    print(f"đã ghi {RA_WEB.relative_to(GOC)} và {bao_cao.relative_to(GOC)}")


if __name__ == "__main__":
    main()
