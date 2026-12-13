"""Bảng 4.1 - Thống kê mô tả lợi suất log vượt lãi suất phi rủi ro của VN-Index (%/phiên).

Thống kê mô tả hai mẫu: huấn luyện 2006–2015 và OOS 2016–2025. Script chỉ mô tả dữ liệu, không ước lượng mô hình
và không dùng cho bất kỳ lựa chọn thiết kế nào, nên không phải một lần thử trên OOS (không ghi nhat_ky_chay.csv).

Đầu vào:  data/processed/d1_vnindex.csv, data/processed/d2_rf.csv (đọc qua t1_walk_forward.load_returns,
          cùng định nghĩa r(t) với mọi mô hình trong repo).
Đầu ra:   data/processed/bang_4_1_thong_ke_mo_ta.csv, data/processed/bang_4_1_kiem_dinh.txt

Quy ước:
  - r(t) = 100 × (ln P(t) − ln P(t−1) − rf(t)), đơn vị %/phiên.
  - Skewness và excess kurtosis có hiệu chỉnh mẫu (pandas .skew(), .kurt()).
  - Độ lệch chuẩn theo năm = độ lệch chuẩn × √(số phiên trung bình mỗi năm của chính mẫu đó), cùng cách năm hóa
    với backtest (b1_b3_backtest.py).
  - Mức sụt giảm tối đa tính trên giá đóng cửa VN-Index trong từng mẫu.

Chạy: python scripts/bang_4_1_thong_ke_mo_ta.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from t1_walk_forward import PROC, load_returns  # noqa: E402

MAU = {"Huấn luyện 2006–2015": ("2006-01-01", "2015-12-31"), "OOS 2016–2025": ("2016-01-01", "2025-12-31")}


def mdd(gia: pd.Series):
    """Mức sụt giảm tối đa (số âm) cùng ngày đỉnh và ngày đáy."""
    dinh = gia.cummax()
    dd = gia / dinh - 1.0
    ngay_day = dd.idxmin()
    ngay_dinh = gia.loc[:ngay_day].idxmax()
    return float(dd.min()), ngay_dinh, ngay_day


def thong_ke(r: pd.Series, gia: pd.Series) -> dict:
    """Thống kê của một mẫu. r: %/phiên; gia: giá đóng cửa VN-Index cùng giai đoạn."""
    so_nam = (r.index[-1] - r.index[0]).days / 365.25
    phien_nam = len(r) / round(so_nam)
    m, d0, d1 = mdd(gia)
    return {
        "so_phien": len(r),
        "trung_binh": r.mean(),
        "do_lech_chuan": r.std(ddof=1),
        "phien_moi_nam": phien_nam,
        "do_lech_chuan_nam_pct": r.std(ddof=1) * np.sqrt(phien_nam),
        "nho_nhat": r.min(), "ngay_nho_nhat": r.idxmin().date(),
        "lon_nhat": r.max(), "ngay_lon_nhat": r.idxmax().date(),
        "skewness": r.skew(),
        "excess_kurtosis": r.kurt(),
        "tu_tuong_quan_r": r.autocorr(1),
        "tu_tuong_quan_r2": (r ** 2).autocorr(1),
        "vnindex_dau": gia.iloc[0], "vnindex_cuoi": gia.iloc[-1],
        "mdd_pct": 100.0 * m, "mdd_dinh": d0.date(), "mdd_day": d1.date(),
    }


def bang(r: pd.Series, close: pd.Series) -> pd.DataFrame:
    cot = {}
    for ten, (a, b) in MAU.items():
        cot[ten] = thong_ke(r.loc[a:b], close.loc[a:b])
    return pd.DataFrame(cot)


def _so(x, k):
    """Định dạng số kiểu Việt Nam: dấu phẩy thập phân, dấu chấm hàng nghìn, dấu trừ U+2212."""
    s = f"{abs(x):,.{k}f}".replace(",", "_").replace(".", ",").replace("_", ".")
    return ("−" if x < 0 else "") + s


def dinh_dang(b: pd.DataFrame) -> list:
    def d(n):
        return pd.Timestamp(n).strftime("%d/%m/%Y")
    dong = []
    for ten in b.columns:
        s = b[ten]
        dong += [f"[{ten}]",
                 f"  Số phiên: {_so(s.so_phien, 0)}",
                 f"  Trung bình: {_so(s.trung_binh, 3)}",
                 f"  Độ lệch chuẩn: {_so(s.do_lech_chuan, 3)}",
                 f"  Độ lệch chuẩn theo năm (%): {_so(s.do_lech_chuan_nam_pct, 1)}"
                 f"  (√{_so(s.phien_moi_nam, 1)} phiên/năm)",
                 f"  Nhỏ nhất (ngày): {_so(s.nho_nhat, 2)} ({d(s.ngay_nho_nhat)})",
                 f"  Lớn nhất (ngày): {_so(s.lon_nhat, 2)} ({d(s.ngay_lon_nhat)})",
                 f"  Skewness: {_so(s.skewness, 2)}",
                 f"  Excess kurtosis: {_so(s.excess_kurtosis, 2)}",
                 f"  Tự tương quan bậc 1 của r: {_so(s.tu_tuong_quan_r, 3)}",
                 f"  Tự tương quan bậc 1 của r²: {_so(s.tu_tuong_quan_r2, 3)}",
                 f"  VN-Index phiên đầu → phiên cuối: {_so(s.vnindex_dau, 2)} → {_so(s.vnindex_cuoi, 2)}",
                 f"  Mức sụt giảm tối đa (%): {_so(s.mdd_pct, 1)} ({d(s.mdd_dinh)} → {d(s.mdd_day)})", ""]
    return dong


def main(proc: Path = PROC):
    r, close = load_returns(proc)
    b = bang(r, close)
    b.to_csv(proc / "bang_4_1_thong_ke_mo_ta.csv", encoding="utf-8")
    dong = ["Bảng 4.1 - Thống kê mô tả lợi suất log vượt lãi suất phi rủi ro của VN-Index (%/phiên)", ""] + dinh_dang(b)
    (proc / "bang_4_1_kiem_dinh.txt").write_text("\n".join(dong), encoding="utf-8")
    print("\n".join(dong))


if __name__ == "__main__":
    main()
