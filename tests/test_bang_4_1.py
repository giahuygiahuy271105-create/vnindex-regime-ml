"""Kiểm tra Bảng 4.1 (scripts/bang_4_1_thong_ke_mo_ta.py) trên dữ liệu giả lập. Chạy: python -m pytest tests/test_bang_4_1.py -q"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import bang_4_1_thong_ke_mo_ta as b41  # noqa: E402


def test_mdd_tinh_tay():
    idx = pd.bdate_range("2020-01-01", periods=6)
    gia = pd.Series([100.0, 120.0, 90.0, 110.0, 60.0, 80.0], index=idx)
    m, dinh, day = b41.mdd(gia)
    assert np.isclose(m, 60.0 / 120.0 - 1.0)
    assert dinh == idx[1] and day == idx[4]


def test_dinh_dang_so_kieu_viet_nam():
    assert b41._so(-1234.5, 1) == "−1.234,5"
    assert b41._so(0.0351, 3) == "0,035"
    assert b41._so(2490, 0) == "2.490"


def _gia_lap(tmp_path, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2005-01-03", "2025-12-31")
    close = 300.0 * np.exp(np.cumsum(rng.normal(0, 0.015, len(idx))))
    pd.DataFrame({"date": idx, "close": close}).to_csv(tmp_path / "d1_vnindex.csv", index=False)
    pd.DataFrame({"date": idx, "rf": np.full(len(idx), 0.0002)}).to_csv(tmp_path / "d2_rf.csv", index=False)
    return idx, pd.Series(close, index=idx)


def test_hai_mau_va_nam_hoa(tmp_path):
    idx, close = _gia_lap(tmp_path)
    b41.main(tmp_path)
    bang = pd.read_csv(tmp_path / "bang_4_1_thong_ke_mo_ta.csv", index_col=0)
    assert list(bang.columns) == list(b41.MAU)
    r = 100.0 * (np.log(close).diff() - 0.0002)
    for ten, (a, c) in b41.MAU.items():
        x = r.loc[a:c]
        s = bang[ten]
        assert int(s["so_phien"]) == len(x)                           # 2005 chỉ khởi động, không vào mẫu nào
        assert np.isclose(float(s["trung_binh"]), x.mean())
        n_nam = len(x) / 10.0                                          # như b1_b3_backtest: số phiên / 10 năm
        assert np.isclose(float(s["do_lech_chuan_nam_pct"]), x.std(ddof=1) * np.sqrt(n_nam))
        assert np.isclose(float(s["skewness"]), x.skew()) and np.isclose(float(s["excess_kurtosis"]), x.kurt())
        assert np.isclose(float(s["vnindex_dau"]), close.loc[a:c].iloc[0])
    assert (tmp_path / "bang_4_1_kiem_dinh.txt").read_text(encoding="utf-8").startswith("Bảng 4.1")
