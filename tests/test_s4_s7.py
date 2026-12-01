"""Kiểm tra S4–S7 (scripts/s4_s7_phan_tich.py) trên bảng metric giả. Chạy: python -m pytest tests/test_s4_s7.py -q

1. Hàm chọn từ chối bộ kiểm định (chống leakage).
2. 1-SE chọn λ lớn nhất trong vùng BAC_best - SE; mở rộng mép đúng một lần.
3. Heuristic chọn theo flicker thấp nhất trong vùng 1-SE (Q008 mục 1).
4. Độ trễ gộp bỏ qua đợt bỏ lỡ (Q008 mục 3); trung vị theo chuỗi coi bỏ lỡ là +∞ (Q008 mục 2).
5. Sign test một phía khớp phân phối nhị thức và loại hòa.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import s4_s7_phan_tich as a  # noqa: E402


def _bang(bo, mo_hinh, bac_theo_tham_so, flicker=None, n=50, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for p, mu in bac_theo_tham_so.items():
        for dgp in a.REGIME:
            e = rng.normal(0, 0.02, n)
            e -= e.mean()                                  # trung bình đúng bằng mu; SE gộp khoảng 0,0016
            for i in range(n):
                rows.append({"bo": bo, "dgp": dgp, "chuoi": i, "mo_hinh": mo_hinh, "tham_so": p,
                             "bac": mu + e[i], "flicker_nam": (flicker or {}).get(p, 1.0)})
    df = pd.DataFrame(rows)
    df["k"] = df["tham_so"].map(a.key)
    return df


def test_chon_tu_choi_kd():
    df = _bang("kd", "jump", {5.0: 0.8})
    with pytest.raises(ValueError):
        a.bang_bac(df, "jump", [5.0])


def test_1se_lon_nhat_va_mep():
    df = _bang("hc", "jump", {5/3: 0.70, 5.0: 0.80, 15.0: 0.802, 50.0: 0.8012, 150.0: 0.70, 500.0: 0.60, 1500.0: 0.5})
    c, _ = a.chon_1se(df, "jump", a.LAM_CHON, a.LAM_MEP, "lon_nhat")
    assert c["best"] == 15.0 and c["mo_rong_mep"] is None and c["chon"] == 50.0
    df2 = _bang("hc", "jump", {5/3: 0.81, 5.0: 0.82, 15.0: 0.70, 50.0: 0.6, 150.0: 0.5, 500.0: 0.5, 1500.0: 0.5})
    c2, _ = a.chon_1se(df2, "jump", a.LAM_CHON, a.LAM_MEP, "lon_nhat")
    assert c2["mo_rong_mep"] == a.key(5/3) and c2["chon"] == 5.0


def test_heuristic_flicker():
    df = _bang("hc", "ma", {10: 0.5, 20: 0.5, 50: 0.80, 100: 0.801, 150: 0.70, 200: 0.6, 300: 0.5},
               flicker={50: 3.0, 100: 5.0})
    c, _ = a.chon_1se(df, "ma", a.MA_CHON, a.MA_MEP, "flicker")
    assert c["best"] == 100 and c["chon"] == 50


def test_do_tre():
    sub = pd.DataFrame({"do_tre_cac_dot": ["0;3;-1", "5;-1"]})
    D, M = a.gop_toc_do(sub)
    assert D == 3.0 and M == pytest.approx(2 / 5)
    assert a.chuoi_trung_vi_tre("0;3;-1") == 3.0
    assert a.chuoi_trung_vi_tre("2;-1") == np.inf
    assert a.chuoi_trung_vi_tre("-1;-1;4") == np.inf
    d = a._diff(np.array([np.inf, np.inf, 3.0, 1.0]), np.array([np.inf, 2.0, np.inf, 1.0]))
    assert d.tolist() == [0.0, 1.0, -1.0, 0.0]


def test_sign_test():
    x = np.array([1.0, 2.0, 0.0, -1.0, 3.0, 0.5, np.nan, 0.0])
    p, pos, neg, hoa = a.sign_test(x)
    assert (pos, neg, hoa) == (4, 1, 2)
    assert p == pytest.approx(stats.binom.sf(3, 5, 0.5))
