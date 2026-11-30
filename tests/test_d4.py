"""Test cho D4: trọng số chỉ dùng quá khứ, quan hệ giữa các trạng thái breadth."""
import os, sys
import numpy as np
import pandas as pd

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(GOC, 'scripts'))
import d4_breadth  # noqa: E402


def panel_gia(n_ngay=40, ma=('AAA', 'BBB', 'CCC'), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in ma:
        for d in pd.bdate_range('2020-01-01', periods=n_ngay):
            ref = 10.0
            close = ref * (1 + rng.choice([-0.07, 0.0, 0.07, 0.02]))
            rows.append({'date': d, 'symbol': s, 'ref': ref, 'prior_close': ref, 'ceiling': 10.7, 'floor': 9.3,
                         'open': close, 'high': max(close, 10.1), 'low': min(close, 9.3 if rng.random() < .3 else 9.9),
                         'close': close, 'traded': 1, 'value_bn': float(rng.uniform(1, 100)), 'band_source': 'hose'})
    return pd.DataFrame(rows)


def test_trong_so_khong_dung_ngay_t_va_tuong_lai():
    p = panel_gia()
    w1 = d4_breadth.trong_so(p)
    p2 = p.copy()
    t = pd.Timestamp('2020-02-03')
    p2.loc[p2.date >= t, 'value_bn'] = 1e9          # đổi giá trị từ ngày t trở đi
    w2 = d4_breadth.trong_so(p2)
    m = p.date <= t                                  # trọng số đến hết ngày t không đổi
    np.testing.assert_allclose(w1[m].values, w2[m].values)


def test_quan_he_trang_thai():
    b, p = d4_breadth.tinh_breadth(panel_gia(seed=1))
    b = b.dropna()
    assert (b.F6 <= b.F1 + 1e-12).all()
    assert (b.F7 <= b.F1 + 1e-12).all()
    assert int((p.s1 & p.s5).sum()) == 0
    np.testing.assert_allclose(b.F3, b.F2 - b.F1)


def test_trang_ben_mua_tinh_la_nam_san():
    d = pd.bdate_range('2020-01-01', periods=3)
    p = pd.DataFrame({'date': d, 'symbol': 'AAA', 'ref': 10.0, 'prior_close': 10.0, 'ceiling': 10.7, 'floor': 9.3,
                      'open': [9.3, np.nan, np.nan], 'high': [9.3, np.nan, np.nan], 'low': [9.3, np.nan, np.nan],
                      'close': [9.3, np.nan, np.nan], 'traded': [1, 0, 0], 'value_bn': [5.0, 0.0, 0.0],
                      'band_source': 'hose'})
    q = d4_breadth.trang_thai(p)
    assert q.s1.tolist() == [1, 1, 1]           # hai phiên không khớp sau phiên nằm sàn = trắng bên mua
    assert q.s7.tolist() == [1, 1, 1]
    assert q.s6.tolist() == [0, 1, 1]
    p2 = p.assign(close=[9.9, np.nan, np.nan], low=[9.9, np.nan, np.nan], high=[9.9, np.nan, np.nan], open=[9.9, np.nan, np.nan])
    assert d4_breadth.trang_thai(p2).s1.tolist() == [0, 0, 0]   # không khớp sau phiên bình thường: không tính
