"""Kiểm tra T1 (scripts/t1_walk_forward.py). Chạy: python -m pytest tests/test_t1.py -q

1. LT online: trạng thái tại t bằng loại điểm đổi chiều cuối cùng đã xác nhận khi chỉ dùng giá <= t.
2. Quy tắc giữ tham số mốc trước khi không hội tụ (Q009 mục 1).
3. Mốc refit: mốc đầu là phiên cuối <= first_tau, cách đều step phiên.
4. Test cắt chuỗi: chạy toàn bộ walk-forward trên dữ liệu cắt tại t cho cùng tín hiệu tại t với chạy trên cả chuỗi
   (HMM, Jump Model, MA, volatility, LT online).
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import l1_nhan_lt as l1  # noqa: E402
import t1_walk_forward as t1  # noqa: E402


def test_lt_online_khop_diem_xac_nhan():
    for seed in range(4):
        p = 100 * np.exp(np.cumsum(np.random.default_rng(seed).standard_normal(700) * 0.02))
        on = t1.lt_online(p)
        for t in range(1, len(p)):
            tps = l1.turning_points(p[:t + 1], 0.15, 0.15)
            exp = 0 if not tps else (1 if tps[-1][1] == "P" else 0)
            assert on[t] == exp, (seed, t)


def test_fallback():
    used, src = t1.apply_fallback(["a", "b", "c", "d", "e"], [False, True, False, False, True])
    assert used == ["a", "b", "b", "b", "e"] and src == [0, 1, 1, 1, 4]


def test_refit_points():
    d = pd.bdate_range("2015-12-01", periods=120)
    taus = t1.refit_points(d, "2015-12-31", 21)
    assert d[taus[0]] == pd.Timestamp("2015-12-31") and np.all(np.diff(taus) == 21) and taus[-1] < len(d) - 1


def _data(n=620, seed=3):
    rng = np.random.default_rng(seed)
    s = np.zeros(n, int)
    for t in range(1, n):
        s[t] = s[t - 1] if rng.random() < 0.97 else 1 - s[t - 1]
    r = np.where(s == 1, -0.05 + 2.0 * rng.standard_normal(n), 0.05 + 0.8 * rng.standard_normal(n))
    dates = pd.bdate_range("2013-01-01", periods=n + 1)
    close = pd.Series(100 * np.exp(np.cumsum(np.r_[0, r / 100])), index=dates)
    return pd.Series(r, index=dates[1:]), close


def test_cat_chuoi():
    r, close = _data()
    kw = dict(lam=5 / 3, ma_L=10, vol_p=50, jobs=1, first_tau=str(r.index[360].date()),
              train_start=str(r.index[0].date()), step=60)
    full, par, _, _ = t1.run(r, close, **kw)
    for cut in (400, 471, 600):
        rc, cc = r.iloc[:cut + 1], close.loc[:r.index[cut]]
        part, _, _, _ = t1.run(rc, cc, **kw)
        d = r.index[cut]
        for c in ("gauss_hmm_prob", "t_hmm_prob", "jump", "ma", "vol", "lt_online"):
            a, b = part.loc[d, c], full.loc[d, c]
            assert (abs(a - b) < 1e-10) if c.endswith("prob") else (a == b), (cut, c, a, b)


def test_load_returns_cat_khi_doc(tmp_path):
    """R0: dữ liệu sau `den` bị bỏ ngay khi đọc; một giá trị hỏng sau `den` không ảnh hưởng."""
    d = pd.bdate_range("2015-12-01", "2016-01-29")
    close = 100 * np.exp(np.cumsum(np.full(len(d), 0.001)))
    close[-3] = np.nan
    pd.DataFrame({"date": d, "close": close}).to_csv(tmp_path / "d1_vnindex.csv", index=False)
    pd.DataFrame({"date": d, "rf": 0.0001}).to_csv(tmp_path / "d2_rf.csv", index=False)
    r, c = t1.load_returns(tmp_path, den="2015-12-31")
    assert r.index.max() <= pd.Timestamp("2015-12-31") and c.index.max() <= pd.Timestamp("2015-12-31")
    try:
        t1.load_returns(tmp_path)
        raise AssertionError("phải báo thiếu lợi suất khi đọc cả chuỗi")
    except ValueError:
        pass
