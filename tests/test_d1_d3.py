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


RAW = os.path.join(GOC, 'data', 'raw')
CO_RAW = os.path.exists(os.path.join(RAW, 'yahoo_HSI.json')) and os.path.exists(os.path.join(RAW, 'tradingview_USDVND.csv'))


def _yahoo_json(tmp_path, ts, close, tz='Asia/Hong_Kong'):
    import json
    r = {'chart': {'result': [{'meta': {'exchangeTimezoneName': tz}, 'timestamp': ts,
                               'indicators': {'quote': [{'close': close}]}}]}}
    (tmp_path / 'hsi.json').write_text(json.dumps(r), encoding='utf-8')


def _utc(s):
    return int(pd.Timestamp(s, tz='UTC').timestamp())


def test_hsi_lay_ngay_theo_mui_gio_san(tmp_path, monkeypatch):
    # 17:00 UTC 02/01 = 01:00 HKT 03/01: ngày theo sàn là 03/01, ngày UTC là 02/01
    _yahoo_json(tmp_path, [_utc('2020-01-02 01:30'), _utc('2020-01-02 17:00')], [100.0, 200.0])
    monkeypatch.setattr(d3_vi_mo, 'RAW', str(tmp_path))
    d = d3_vi_mo.doc_yahoo('hsi.json')
    assert d['ngay'].tolist() == list(pd.to_datetime(['2020-01-02', '2020-01-03']))


def test_usdvnd_cong_7_gio(tmp_path):
    # nhãn gốc 22:00 UTC ngày d-1 là nến của ngày giao dịch d (05:00 giờ VN)
    p = tmp_path / 'usdvnd.csv'
    pd.DataFrame({'thoi_gian_goc': ['2020-01-01 22:00:00', '2020-01-02 22:00:00'], 'close': [23170.0, 23175.0]}).to_csv(p, index=False)
    d = d3_vi_mo.doc_tradingview_usdvnd(str(p))
    assert d['ngay'].tolist() == list(pd.to_datetime(['2020-01-02', '2020-01-03']))


def test_hsi_usdvnd_ngay_d_chi_dung_cho_phien_vn_sau_d(tmp_path, monkeypatch):
    # HSI đóng cửa 16:00 HKT (15:00 giờ VN) sau HOSE; nến USD/VND ngày d đóng 22:00 UTC ngày d (05:00 VN ngày d+1)
    _yahoo_json(tmp_path, [_utc('2020-01-02 01:30'), _utc('2020-01-03 01:30')], [100.0, 200.0])
    monkeypatch.setattr(d3_vi_mo, 'RAW', str(tmp_path))
    hsi = d3_vi_mo.doc_yahoo('hsi.json')
    p = tmp_path / 'usdvnd.csv'
    pd.DataFrame({'thoi_gian_goc': ['2020-01-01 22:00:00', '2020-01-02 22:00:00'], 'close': [1.0, 2.0]}).to_csv(p, index=False)
    fx = d3_vi_mo.doc_tradingview_usdvnd(str(p))
    cal = pd.to_datetime(['2020-01-02', '2020-01-03', '2020-01-06'])
    for obs in (hsi, fx):
        m = d3_vi_mo.ghep_tre_1(cal, obs, 'x')
        assert np.isnan(m['x'].iloc[0])                  # phiên 02/01 chưa thấy giá trị ngày 02/01
        assert m['x'].tolist()[1:] == [obs['gia_tri'].iloc[0], obs['gia_tri'].iloc[1]]
        assert (m['tuoi_x'].dropna() >= 1).all()


@pytest.mark.skipif(not CO_RAW, reason='chưa có file gốc HSI, USD/VND')
def test_file_goc_mui_gio_hsi_usdvnd():
    import json
    r = json.load(open(os.path.join(RAW, 'yahoo_HSI.json'), encoding='utf-8'))['chart']['result'][0]
    assert r['meta']['exchangeTimezoneName'] == 'Asia/Hong_Kong'
    q = r['indicators']['quote'][0]['close']
    loc = pd.to_datetime([t for t, c in zip(r['timestamp'], q) if c is not None], unit='s', utc=True).tz_convert('Asia/Hong_Kong')
    assert (loc.day_of_week < 5).all()                       # nến có giá chỉ rơi vào thứ Hai–thứ Sáu theo giờ sàn
    assert (loc.hour < 16).all()                         # mốc nến nằm trong ngày giao dịch, trước giờ đóng cửa
    hsi = d3_vi_mo.doc_yahoo('yahoo_HSI.json')
    assert hsi['ngay'].is_unique
    g = pd.read_csv(os.path.join(RAW, 'tradingview_USDVND.csv'))
    assert (pd.to_datetime(g['thoi_gian_goc']).dt.strftime('%H:%M') == '22:00').all()
    fx = d3_vi_mo.doc_tradingview_usdvnd()
    assert (fx['ngay'].dt.day_of_week < 5).all()             # sau khi cộng 7 giờ, ngày rơi vào thứ Hai–thứ Sáu
    assert fx['ngay'].is_unique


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
    assert (d1['date'].dt.day_of_week < 5).all()
