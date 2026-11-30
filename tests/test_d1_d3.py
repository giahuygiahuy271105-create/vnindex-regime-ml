"""Test chống leakage và kiểm tra dữ liệu cho D1–D3."""
import os, sys
import numpy as np
import pandas as pd
import pytest

GOC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(GOC, 'scripts'))
import d2_rf, d3_vi_mo  # noqa: E402

PROC = os.path.join(GOC, 'data', 'processed')
CO_DU_LIEU = os.path.exists(os.path.join(PROC, 'd3_vi_mo.csv'))


def test_tre_1_khong_dung_gia_tri_cung_ngay():
    cal = pd.to_datetime(['2020-01-02', '2020-01-03', '2020-01-06'])
    obs = pd.DataFrame({'ngay': pd.to_datetime(['2020-01-01', '2020-01-02', '2020-01-03', '2020-01-06']),
                        'gia_tri': [1.0, 2.0, 3.0, 99.0]})
    m = d3_vi_mo.ghep_tre_1(cal, obs, 'x')
    assert m['x'].tolist() == [1.0, 2.0, 3.0]          # phiên 06/01 không thấy giá trị 99 của chính ngày 06/01
    assert (m['tuoi_x'] >= 1).all()


def test_tre_1_them_tuong_lai_khong_doi_qua_khu():
    cal = pd.bdate_range('2020-01-01', '2020-03-31')
    obs = pd.DataFrame({'ngay': pd.bdate_range('2019-12-01', '2020-02-15'), 'gia_tri': np.arange(55.0)})
    a = d3_vi_mo.ghep_tre_1(cal, obs, 'x')
    tl = pd.DataFrame({'ngay': pd.bdate_range('2020-02-17', '2020-03-31'), 'gia_tri': 1e6})
    b = d3_vi_mo.ghep_tre_1(cal, pd.concat([obs, tl]), 'x')
    truoc = a['date'] <= '2020-02-17'
    pd.testing.assert_series_equal(a.loc[truoc, 'x'], b.loc[truoc, 'x'])


def test_rf_khong_look_ahead():
    cal = pd.bdate_range('2008-01-01', '2008-03-31')
    lscb = pd.DataFrame({'ngay': pd.to_datetime(['2005-01-01']), 'y': [8.25]})
    vn = pd.DataFrame({'ngay': cal, 'y': np.linspace(5, 6, len(cal))})
    m1 = d2_rf.tinh_rf(d2_rf.lai_suat_theo_phien(cal, lscb, vn))
    vn2 = vn.copy(); vn2.loc[30, 'y'] = 50.0                     # đổi y tại phiên 30
    m2 = d2_rf.tinh_rf(d2_rf.lai_suat_theo_phien(cal, lscb, vn2))
    assert m1['rf'].iloc[30] == m2['rf'].iloc[30]               # rf(t) không phụ thuộc y(t)
    assert m1['rf'].iloc[31] != m2['rf'].iloc[31]               # rf(t+1) dùng y(t)


@pytest.mark.skipif(not CO_DU_LIEU, reason='chưa chạy d1–d3')
def test_dau_ra_khong_co_2026_va_khop_lich():
    d1 = pd.read_csv(os.path.join(PROC, 'd1_vnindex.csv'), parse_dates=['date'])
    d2 = pd.read_csv(os.path.join(PROC, 'd2_rf.csv'), parse_dates=['date'])
    d3 = pd.read_csv(os.path.join(PROC, 'd3_vi_mo.csv'), parse_dates=['date'])
    for d in (d1, d2, d3):
        assert d['date'].max() <= pd.Timestamp('2025-12-31')
        assert d['date'].min() >= pd.Timestamp('2005-01-01')
        assert d['date'].is_unique
    assert d1['date'].tolist() == d2['date'].tolist() == d3['date'].tolist()
    assert (d1['date'].dt.weekday < 5).all()
