"""Test cho bước F1: feature tại t không đổi khi thêm dữ liệu sau t; kiểm tra đơn vị."""
import os, sys
import numpy as np
import pandas as pd
import pytest

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(GOC, 'scripts'))
import f1_feature  # noqa: E402


def test_ewm_khop_pandas():
    x = np.random.default_rng(0).normal(size=300)
    for h in (10, 21, 63):
        np.testing.assert_allclose(f1_feature.ewm(x, h),
                                   pd.Series(x).ewm(halflife=h, adjust=False).mean().values, rtol=1e-10)


def test_feature_gia_cat_chuoi():
    r = np.random.default_rng(1).normal(0, 0.015, 500)
    a = f1_feature.feature_gia(r)
    b = f1_feature.feature_gia(r[:300])
    pd.testing.assert_frame_equal(a.iloc[:300].reset_index(drop=True), b)


def test_tu_choi_don_vi_phan_tram():
    with pytest.raises(ValueError):
        f1_feature.feature_gia(np.array([1.5, -2.0, 0.3]))


def test_feature_vi_mo_cat_chuoi():
    rng = np.random.default_rng(2)
    n = 400
    m = pd.DataFrame({'date': pd.bdate_range('2010-01-01', periods=n), 'dgs2': rng.normal(2, .1, n),
                      't10y2y': rng.normal(1, .1, n), 'vix': np.exp(rng.normal(3, .1, n)), 'vn1y': rng.normal(5, .1, n),
                      'usdvnd': np.exp(rng.normal(10, .01, n)), 'hsi': np.exp(rng.normal(10, .02, n))})
    a = f1_feature.feature_vi_mo(m)
    b = f1_feature.feature_vi_mo(m.iloc[:250])
    pd.testing.assert_frame_equal(a.iloc[:250].reset_index(drop=True), b.reset_index(drop=True))
